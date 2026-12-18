# ghrsst-virtual

A virtual [Icechunk](https://icechunk.io) datacube of [GHRSST MUR v4.1](https://podaac.jpl.nasa.gov/dataset/MUR-JPL-L4-GLOB-v4.1) daily sea surface temperature. It references the [COGs on Source Cooperative](https://source.coop/ausantarctic/ghrsst-mur-v2); no pixels are copied.

## Read

Reading needs `icechunk`, `xarray` and `virtual-tiff`. The `virtual_tiff` import registers the TIFF codecs; without it zarr raises `UnknownCodecError`.

```python
import icechunk
import virtual_tiff  # noqa: F401
import xarray as xr

cogs = "s3://us-west-2.opendata.source.coop/"
repo = icechunk.Repository.open(
    icechunk.s3_storage(
        bucket="carbonplan-share",
        prefix="ghrsst-virtual/ghrsst-mur-v2.icechunk",
        region="us-west-2",
        anonymous=True,
    ),
    authorize_virtual_chunk_access=icechunk.containers_credentials(
        {cogs: icechunk.s3_anonymous_credentials()}
    ),
)
ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
```

- Dimensions are `(time, lat, lon)` on a 0.01 degree grid, one 512 x 512 COG tile per chunk.
- Preliminary days are skipped, so the store runs a few days behind. About 50 days between 2015 and 2023 only have a near-real-time (`nrt_only`) file; those are included.
- `sst_anomaly` starts in mid-2019, apart from 11 days in 2014. Other days are missing.
- Missing data reads as NaN, except in `mask`, which is an integer flag and reads as `-128`. `cog_updated` is `-1` for days that are not indexed.
- `rasterix.assign_index(ds, x_dim="lon", y_dim="lat")` and `ds.rio` read the exact transform.

If a COG was overwritten since it was indexed, reading it raises an error until the next sync.

## Build and update

The store is `s3://carbonplan-share/ghrsst-virtual/ghrsst-mur-v2.icechunk`. Reading is public; `init` and `sync` need AWS credentials that can write there.

```bash
uv run ghrsst init   # once, for a new store
uv run ghrsst sync
```

`sync` compares the COG catalog with the `cog_updated` array in the store and indexes new and rewritten days. It is both the backfill and the daily update (`.github/workflows/sync.yml`). An interrupted run resumes at the last commit.

Run the backfill on one VM next to the data:

```bash
uv run --group backfill coiled run --region us-west-2 --vm-type c8g.2xlarge -- ghrsst sync
```

Compare real pixels with rasterio:

```bash
uv run python scripts/check_pixels.py 2002-06-01 2014-01-01 2025-06-01
```

## Planned: move to source.coop

`carbonplan-share` is a temporary home. The plan is to publish the store on [Source Cooperative](https://source.coop), next to the COGs it references.

- The store can be copied as is: references hold the full address of each COG, and nothing records the store's own location. Copy the `repo` file last.
- `open_repo` needs an endpoint option, because writes to source.coop go through `https://data.source.coop`.
- The daily job needs source.coop credentials in place of the AWS role.
- `DEFAULT_STORE` in `store.py`, the read example above and any web maps need the new location.

## Develop

```bash
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check && uv run ty check src/
```

## License

The code is MIT licensed, see [LICENSE](LICENSE). The license does not cover the GHRSST MUR data.
