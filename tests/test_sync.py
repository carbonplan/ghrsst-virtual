"""End to end on small synthetic COGs with the published files' layout."""

import io
import os
import time
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

import icechunk
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterix
import rioxarray  # noqa: F401 - registers .rio
import xarray as xr
from rasterio.transform import from_origin

from ghrsst_virtual import sync as pipeline
from ghrsst_virtual.catalog import Day, Source, parse_catalog
from ghrsst_virtual.store import VARIABLES, open_repo

SHAPE = (1023, 1300)  # partial edge tiles on both axes, like the real grid
TRANSFORM = from_origin(-179.995, 89.995, 0.01, 0.01)
DAY0 = Day(date(2002, 6, 1), updated=0, has_anomaly=False)
DAY1 = Day(date(2002, 6, 2), updated=100, has_anomaly=True)
DAY2 = Day(date(2002, 6, 3), updated=200, has_anomaly=True)


@dataclass(frozen=True)
class Archive:
    source: Source
    repo: icechunk.Repository

    def write_cog(
        self, day: Day, variable: str, seed: int, transform=TRANSFORM, scale=None
    ):
        path = Path(self.source.cog_url(day.date, variable).removeprefix("file://"))
        path.parent.mkdir(parents=True, exist_ok=True)
        var = VARIABLES[variable]
        info = np.iinfo(var.dtype)
        data = np.random.default_rng(seed).integers(
            info.min, info.max, SHAPE, dtype=var.dtype, endpoint=True
        )
        with rasterio.open(
            path,
            "w",
            driver="COG",
            height=SHAPE[0],
            width=SHAPE[1],
            count=1,
            dtype=var.dtype,
            nodata=var.fill_value,
            crs="EPSG:4326",
            transform=transform,
            compress="ZSTD",
            predictor=2,
            blocksize=512,
        ) as dst:
            dst.write(data, 1)
            if "scale_factor" in var.attrs:
                dst.scales = (scale or var.attrs["scale_factor"],)
                dst.offsets = (var.attrs["add_offset"],)
        # icechunk compares modification times in whole seconds
        past = time.time() - 10
        os.utime(path, (past, past))

    def write_day(self, day: Day, seed: int = 0) -> None:
        for i, variable in enumerate(VARIABLES):
            if variable != "sst_anomaly" or day.has_anomaly:
                self.write_cog(day, variable, seed + i)

    def read_cog(self, day: Day, variable: str) -> np.ndarray:
        with rasterio.open(self.source.cog_url(day.date, variable)) as src:
            return src.read(1)

    def open(self, **kwargs) -> xr.Dataset:
        store = self.repo.readonly_session("main").store
        return xr.open_zarr(store, consolidated=False, chunks=None, **kwargs)

    def snapshots(self) -> int:
        return len(list(self.repo.ancestry(branch="main")))


@pytest.fixture
def archive(tmp_path: Path) -> Archive:
    source = Source(bucket=f"file://{tmp_path}", prefix="cogs")
    repo = open_repo(str(tmp_path / "store"), source, create=True)
    archive = Archive(source, repo)
    archive.write_day(DAY0, seed=0)
    archive.write_day(DAY1, seed=10)
    pipeline.init(repo, source, [DAY0, DAY1])
    return archive


def test_values_match_rasterio(archive: Archive) -> None:
    assert pipeline.sync(archive.repo, archive.source, [DAY0, DAY1]) == 2
    ds = archive.open(decode_cf=False)
    for day in (DAY0, DAY1):
        for variable in VARIABLES:
            if variable == "sst_anomaly" and not day.has_anomaly:
                assert (ds[variable][day.index] == -32768).all()
                continue
            np.testing.assert_array_equal(
                ds[variable][day.index].values, archive.read_cog(day, variable)
            )


def test_decoded_dataset(archive: Archive) -> None:
    pipeline.sync(archive.repo, archive.source, [DAY0, DAY1])
    ds = archive.open()
    assert set(ds.data_vars) == set(VARIABLES)
    assert list(ds.time.values) == [
        np.datetime64("2002-06-01"),
        np.datetime64("2002-06-02"),
    ]
    assert (ds.lat[0], ds.lon[0]) == (89.99, -179.99)
    assert ds["mask"].dtype == "int8"

    raw = archive.read_cog(DAY1, "analysed_sst")
    expected = np.where(raw == -32768, np.nan, raw * 0.001 + 25)
    sst = ds["analysed_sst"].sel(time="2002-06-02").values
    np.testing.assert_allclose(sst, expected, atol=1e-4)


def test_georeferencing_is_read_from_the_store(archive: Archive) -> None:
    ds = archive.open()
    assert ds.rio.crs.to_epsg() == 4326
    assert ds.rio.transform().almost_equals(TRANSFORM)

    # without coordinates the transform can only come from the metadata
    indexed = rasterix.assign_index(
        ds.drop_vars(["lat", "lon"]), x_dim="lon", y_dim="lat"
    )
    index = indexed.xindexes["lon"]
    assert isinstance(index, rasterix.RasterIndex)
    assert index.transform().almost_equals(TRANSFORM)
    np.testing.assert_allclose(indexed.lat, ds.lat)


def test_unchanged_catalog_makes_no_commit(archive: Archive) -> None:
    pipeline.sync(archive.repo, archive.source, [DAY0, DAY1])
    before = archive.snapshots()
    assert pipeline.sync(archive.repo, archive.source, [DAY0, DAY1]) == 0
    assert archive.snapshots() == before


def test_rewritten_day_is_reindexed(archive: Archive) -> None:
    pipeline.sync(archive.repo, archive.source, [DAY0, DAY1])
    archive.write_day(DAY0, seed=99)
    rewritten = replace(DAY0, updated=500)
    assert pipeline.sync(archive.repo, archive.source, [rewritten, DAY1]) == 1
    np.testing.assert_array_equal(
        archive.open(decode_cf=False)["analysed_sst"][0].values,
        archive.read_cog(DAY0, "analysed_sst"),
    )


def test_overwritten_cog_raises_until_resynced(archive: Archive) -> None:
    pipeline.sync(archive.repo, archive.source, [DAY0, DAY1])
    url = archive.source.cog_url(DAY0.date, "analysed_sst")
    later = time.time() + 10
    os.utime(url.removeprefix("file://"), (later, later))
    with pytest.raises(Exception, match="(?i)modified|checksum|changed"):
        archive.open(decode_cf=False)["analysed_sst"][0].load()


def test_time_axis_grows_and_limit_resumes(archive: Archive) -> None:
    catalog = [DAY0, DAY1, DAY2]
    archive.write_day(DAY2, seed=20)
    assert pipeline.sync(archive.repo, archive.source, catalog, limit=1) == 1
    ds = archive.open(decode_cf=False)
    assert ds.sizes["time"] == 3
    assert ds["cog_updated"].values.tolist() == [0, -1, -1]

    assert pipeline.sync(archive.repo, archive.source, catalog) == 2
    ds = archive.open(decode_cf=False)
    assert ds["cog_updated"].values.tolist() == [0, 100, 200]
    np.testing.assert_array_equal(ds["mask"][2], archive.read_cog(DAY2, "mask"))


def test_failed_day_commits_nothing(archive: Archive) -> None:
    before = archive.snapshots()
    with pytest.raises(Exception, match="(?i)not found|no such file"):
        pipeline.sync(archive.repo, archive.source, [DAY0, DAY1, DAY2])
    assert archive.snapshots() == before


def test_shifted_grid_is_rejected(archive: Archive) -> None:
    shifted = from_origin(-180, 89.995, 0.01, 0.01)
    archive.write_cog(DAY0, "mask", seed=0, transform=shifted)
    with pytest.raises(ValueError, match="does not match"):
        pipeline.sync(archive.repo, archive.source, [DAY0])


def test_changed_scale_is_rejected(archive: Archive) -> None:
    archive.write_cog(DAY0, "analysed_sst", seed=0, scale=0.01)
    with pytest.raises(ValueError, match="scale, offset .* do not match"):
        pipeline.sync(archive.repo, archive.source, [DAY0])


def test_default_s3_source_is_accepted(tmp_path: Path) -> None:
    open_repo(str(tmp_path), Source(), create=True)
    open_repo(str(tmp_path), Source())


def test_stale_days() -> None:
    stored = np.array([0, 100, -1])
    assert pipeline.stale_days([DAY0, DAY1, DAY2], stored) == [DAY2]
    rewritten = replace(DAY0, updated=1)
    assert pipeline.stale_days([rewritten, DAY1], stored) == [rewritten]


def test_parse_catalog_skips_preliminary() -> None:
    def row(day: int, status: str, updated: int | None, anomaly: str | None) -> dict:
        return {
            "datetime": datetime(2002, 6, day, tzinfo=UTC),
            "ghrsst:status": status,
            "updated": updated and datetime.fromtimestamp(updated, UTC),
            "assets": {"sst_anomaly": {"href": anomaly}},
        }

    buffer = io.BytesIO()
    rows = [
        row(3, "preliminary", 300, "x"),
        row(2, "nrt_only", 100, "x"),
        row(1, "final", None, None),
    ]
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    assert parse_catalog(buffer.getvalue()) == [DAY0, DAY1]
