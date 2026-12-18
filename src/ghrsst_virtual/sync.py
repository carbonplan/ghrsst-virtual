"""Virtualize COGs and write their references into the store."""

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from itertools import batched
from typing import cast

import icechunk
import numpy as np
import xarray as xr
import zarr
from obspec_utils.registry import ObjectStoreRegistry
from virtual_tiff import VirtualTIFF
from virtualizarr import open_virtual_dataset

from .catalog import Day, Source
from .store import (
    VARIABLES,
    Grid,
    array,
    create_template,
    grow_time,
    transform_from_tags,
)

log = logging.getLogger(__name__)

DAYS_PER_COMMIT = 365
THREADS = 32


def _open_cog(url: str, registry: ObjectStoreRegistry) -> xr.DataArray:
    # ifd=0 is full resolution; the others are overviews
    return open_virtual_dataset(url, registry=registry, parser=VirtualTIFF(ifd=0))["0"]


def read_grid(source: Source, day: date) -> Grid:
    cog = _open_cog(source.cog_url(day, "analysed_sst"), source.registry())
    return Grid(
        height=cog.sizes["y"],
        width=cog.sizes["x"],
        transform=transform_from_tags(cog.attrs),
        epsg=cog.attrs["geographic_type"],
    )


def virtualize_cog(
    url: str, variable: str, registry: ObjectStoreRegistry, transform: Sequence[float]
) -> xr.Dataset:
    """One COG as a virtual (time=1, lat, lon) dataset on the store's grid."""
    cog = _open_cog(url, registry)
    found = transform_from_tags(cog.attrs)
    if not np.allclose(found, transform, rtol=0, atol=1e-9):
        raise ValueError(f"{url}: transform {found} does not match the store's")
    # the store decodes every day with one scale and offset
    attrs = VARIABLES[variable].attrs
    packing = float(cog.attrs.get("SCALE", 1)), float(cog.attrs.get("OFFSET", 0))
    expected = attrs.get("scale_factor", 1), attrs.get("add_offset", 0)
    if not np.allclose(packing, expected, rtol=0, atol=1e-9):
        raise ValueError(f"{url}: scale, offset {packing} do not match the store's")
    return (
        cog.rename({"y": "lat", "x": "lon"})
        .expand_dims("time")
        .drop_attrs()
        .to_dataset(name=variable)
    )


def stale_days(catalog: Sequence[Day], cog_updated: np.ndarray) -> list[Day]:
    """Days never indexed, or whose COGs were rewritten since."""
    return [day for day in catalog if cog_updated[day.index] != day.updated]


def init(repo: icechunk.Repository, source: Source, catalog: Sequence[Day]) -> None:
    """Commit the empty template, sized to the catalog."""
    last = catalog[-1]
    session = repo.writable_session("main")
    group = zarr.create_group(session.store)
    create_template(group, read_grid(source, last.date), n_days=last.index + 1)
    session.commit(f"Create template through {last.date}")


def sync(
    repo: icechunk.Repository,
    source: Source,
    catalog: Sequence[Day],
    limit: int | None = None,
) -> int:
    """Index every new or rewritten day, oldest first. Returns the day count.

    Commits once per batch, so an interrupted backfill resumes where it stopped.
    """
    session = repo.writable_session("main")
    group = zarr.open_group(session.store, mode="r+")
    grow_time(group, catalog[-1].index + 1)
    stamps = np.asarray(array(group, "cog_updated")[:])
    stale = stale_days(catalog, stamps)[:limit]

    for batch in batched(stale, DAYS_PER_COMMIT):
        _write_days(session, source, batch)
        message = f"Index {len(batch)} days, {batch[0].date} to {batch[-1].date}"
        session.commit(message)
        log.info(message)
        session = repo.writable_session("main")
    return len(stale)


def _write_days(session: icechunk.Session, source: Source, days: Sequence[Day]) -> None:
    group = zarr.open_group(session.store, mode="r+")
    transform = cast(list[float], group.attrs["spatial:transform"])
    registry = source.registry()

    def read(task: tuple[Day, str]) -> tuple[Day, xr.Dataset, datetime]:
        day, variable = task
        # taken before the read: a later overwrite then raises instead of
        # returning wrong pixels
        read_at = datetime.now(UTC)
        url = source.cog_url(day.date, variable)
        return day, virtualize_cog(url, variable, registry, transform), read_at

    tasks = [
        (day, variable)
        for day in days
        for variable in VARIABLES
        if variable != "sst_anomaly" or day.has_anomaly
    ]
    with ThreadPoolExecutor(THREADS) as pool:
        for day, vds, read_at in pool.map(read, tasks):
            vds.vz.to_icechunk(
                session.store,
                region={"time": slice(day.index, day.index + 1)},
                last_updated_at=read_at,
            )

    cog_updated = array(group, "cog_updated")
    stamps = np.asarray(cog_updated[:])
    stamps[[day.index for day in days]] = [day.updated for day in days]
    cog_updated[:] = stamps
