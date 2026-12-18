"""The Icechunk repository and its empty (time, lat, lon) template."""

from dataclasses import dataclass
from typing import Any

import icechunk
import numpy as np
import zarr
from pyproj import CRS
from virtual_tiff.codecs import HorizontalDeltaCodec
from virtual_tiff.imagecodecs import ZstdCodec
from zarr.codecs import BytesCodec

from .catalog import REGION, START, Source

DEFAULT_STORE = "s3://carbonplan/virtual-datasets/ghrsst-mur-v2/store.icechunk"
DEFAULT_ENDPOINT = "https://data.source.coop"
DAYS_PER_MANIFEST = 30
NEVER_INDEXED = -1
TILE = 512


@dataclass(frozen=True, slots=True)
class Variable:
    dtype: str
    fill_value: int
    attrs: dict[str, Any]


def _scaled(scale: float, offset: float, fill_value: int, **attrs: str) -> dict:
    return {
        "scale_factor": scale,
        "add_offset": offset,
        "_FillValue": fill_value,
        **attrs,
    }


VARIABLES: dict[str, Variable] = {
    "analysed_sst": Variable(
        "int16",
        -32768,
        _scaled(
            0.001,
            25.0,
            -32768,
            long_name="analysed sea surface temperature",
            standard_name="sea_surface_foundation_temperature",
            units="degree_Celsius",
        ),
    ),
    "analysis_error": Variable(
        "int16",
        -32768,
        _scaled(
            0.01,
            0.0,
            -32768,
            long_name="estimated error standard deviation of analysed_sst",
            units="degree_Celsius",
        ),
    ),
    # no _FillValue: xarray would turn the flags into floats
    "mask": Variable("int8", -128, {"long_name": "surface type flags"}),
    "sea_ice_fraction": Variable(
        "int8",
        -128,
        _scaled(
            0.01,
            0.0,
            -128,
            long_name="sea ice area fraction",
            standard_name="sea_ice_area_fraction",
            units="1",
        ),
    ),
    "sst_anomaly": Variable(
        "int16",
        -32768,
        _scaled(
            0.001,
            0.0,
            -32768,
            long_name="SST anomaly from a reference climatology",
            units="degree_Celsius",
        ),
    ),
}

# Registration entries as written by topozarr (src/topozarr/metadata.py)
ZARR_CONVENTIONS = [
    {
        "schema_url": f"https://raw.githubusercontent.com/zarr-conventions/{name}/refs/tags/v0.1/schema.json",
        "spec_url": f"https://github.com/zarr-conventions/{name}/blob/v0.1/README.md",
        "uuid": uuid,
        "name": name,
        "description": description,
    }
    for name, uuid, description in (
        (
            "proj",
            "f17cb550-5864-4468-aeb7-f3180cfb622f",
            "Coordinate reference system information for geospatial data",
        ),
        (
            "spatial",
            "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
            "Spatial coordinate information",
        ),
    )
]


@dataclass(frozen=True, slots=True)
class Grid:
    height: int
    width: int
    transform: tuple[float, ...]  # affine order: a, b, c, d, e, f
    epsg: int


def transform_from_tags(tags: dict[str, Any]) -> tuple[float, ...]:
    """North-up affine from GeoTIFF tags (virtual-tiff issue #55)."""
    x_size, y_size, _ = tags["model_pixel_scale"]
    _, _, _, x_origin, y_origin, _ = tags["model_tiepoint"]
    return (x_size, 0.0, x_origin, 0.0, -y_size, y_origin)


def open_repo(
    url: str,
    source: Source,
    *,
    create: bool = False,
    anonymous: bool = False,
    endpoint_url: str = DEFAULT_ENDPOINT,
) -> icechunk.Repository:
    """Open (or create) the repository at an s3:// URL or a local path."""
    if url.startswith("s3://"):
        bucket, _, prefix = url.removeprefix("s3://").partition("/")
        storage = icechunk.s3_storage(
            bucket=bucket,
            prefix=prefix,
            region=REGION,
            from_env=not anonymous,
            anonymous=anonymous,
            endpoint_url=endpoint_url,
            force_path_style=True,
        )
    else:
        storage = icechunk.local_filesystem_storage(url)

    container = source.chunk_container()
    authorize = icechunk.containers_credentials(
        {container.url_prefix: source.credentials()}
    )
    if not create:
        return icechunk.Repository.open(
            storage, authorize_virtual_chunk_access=authorize
        )

    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(container)
    # a daily commit rewrites only the manifests holding the last few days
    config.manifest = icechunk.ManifestConfig(
        splitting=icechunk.ManifestSplittingConfig.from_dict(
            {
                icechunk.ManifestSplitCondition.AnyArray(): {
                    icechunk.ManifestSplitDimCondition.DimensionName(
                        "time"
                    ): DAYS_PER_MANIFEST
                }
            }
        )
    )
    return icechunk.Repository.create(
        storage, config, authorize_virtual_chunk_access=authorize
    )


def create_template(group: zarr.Group, grid: Grid, n_days: int) -> None:
    """Write every array, empty, plus coordinates and georeferencing."""
    for name, var in VARIABLES.items():
        little_endian = BytesCodec(endian="little")
        group.create_array(
            name,
            shape=(0, grid.height, grid.width),
            chunks=(1, TILE, TILE),
            dtype=var.dtype,
            fill_value=var.fill_value,
            filters=[HorizontalDeltaCodec()],
            serializer=BytesCodec() if var.dtype == "int8" else little_endian,
            compressors=[ZstdCodec(level=9)],
            dimension_names=("time", "lat", "lon"),
            attributes={**var.attrs, "grid_mapping": "spatial_ref"},
        )

    x_size, _, x_origin, _, y_size, y_origin = grid.transform
    _create_axis(
        group, "lat", y_origin + (np.arange(grid.height) + 0.5) * y_size, "north"
    )
    _create_axis(
        group, "lon", x_origin + (np.arange(grid.width) + 0.5) * x_size, "east"
    )
    group.create_array(
        "time",
        shape=(0,),
        chunks=(10_000,),
        dtype="int64",
        dimension_names=("time",),
        attributes={
            "standard_name": "time",
            "units": "days since 1970-01-01",
            "calendar": "proleptic_gregorian",
        },
    )
    group.create_array(
        "cog_updated",
        shape=(0,),
        chunks=(10_000,),
        dtype="int64",
        fill_value=NEVER_INDEXED,
        dimension_names=("time",),
        attributes={
            "long_name": "catalog `updated` stamp of the indexed COGs, epoch seconds",
            "comment": "-1: day not indexed. 0: indexed, the catalog has no stamp.",
        },
    )

    # rasterix and rioxarray read the exact transform from GeoTransform (GDAL order)
    a, b, c, d, e, f = grid.transform
    group.create_array(
        "spatial_ref",
        shape=(),
        dtype="int64",
        attributes={
            **CRS.from_epsg(grid.epsg).to_cf(),
            "GeoTransform": " ".join(str(v) for v in (c, a, b, f, d, e)),
        },
    )
    group.attrs.update(
        {
            "title": "GHRSST MUR v4.1 daily sea surface temperature (virtual)",
            "source": "https://source.coop/ausantarctic/ghrsst-mur-v2",
            "references": "https://doi.org/10.5067/GHGMR-4FJ04",
            "Conventions": "CF-1.11",
            "coordinates": "spatial_ref cog_updated",
            "zarr_conventions": ZARR_CONVENTIONS,
            "proj:code": f"EPSG:{grid.epsg}",
            "spatial:dimensions": ["lat", "lon"],
            "spatial:shape": [grid.height, grid.width],
            "spatial:transform": list(grid.transform),
        }
    )
    grow_time(group, n_days)


def _create_axis(
    group: zarr.Group, name: str, centres: np.ndarray, direction: str
) -> None:
    group.create_array(
        name,
        data=np.round(centres, 2),
        chunks=centres.shape,
        dimension_names=(name,),
        attributes={
            "standard_name": {"lat": "latitude", "lon": "longitude"}[name],
            "units": f"degrees_{direction}",
        },
    )


def array(group: zarr.Group, name: str) -> zarr.Array:
    node = group[name]
    assert isinstance(node, zarr.Array)
    return node


def grow_time(group: zarr.Group, n_days: int) -> None:
    """Extend the daily time axis to `n_days`. Never shrinks it."""
    current = array(group, "time").shape[0]
    if n_days <= current:
        return
    for name in VARIABLES:
        arr = array(group, name)
        arr.resize((n_days, *arr.shape[1:]))
    array(group, "cog_updated").resize((n_days,))
    time = array(group, "time")
    time.resize((n_days,))
    first = np.datetime64(START, "D").astype("int64")
    time[current:] = first + np.arange(current, n_days)
