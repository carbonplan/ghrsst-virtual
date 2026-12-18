"""Compare one 512 x 512 window per variable with rasterio. Reads real pixels."""

import click
import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import Window

from ghrsst_virtual.catalog import Source
from ghrsst_virtual.store import DEFAULT_STORE, VARIABLES, open_repo

ROW, COL = 13_000, 32_000  # Southern Ocean, crosses tile edges


@click.command()
@click.option("--store", default=DEFAULT_STORE)
@click.argument("dates", nargs=-1, required=True)
def main(store: str, dates: tuple[str, ...]) -> None:
    source = Source()
    session = open_repo(store, source, anonymous=True).readonly_session("main")
    ds = xr.open_zarr(session.store, consolidated=False, chunks=None)
    raw = xr.open_zarr(
        session.store, consolidated=False, chunks=None, mask_and_scale=False
    )
    for day in dates:
        stamp = ds.time.sel(time=day)
        for variable in VARIABLES:
            url = source.cog_url(stamp.dt.date.item(), variable)
            got = raw[variable].sel(time=day)[ROW : ROW + 512, COL : COL + 512].values
            try:
                with (
                    rasterio.Env(AWS_NO_SIGN_REQUEST="YES", AWS_REGION="us-west-2"),
                    rasterio.open(url) as src,
                ):
                    want = src.read(1, window=Window(COL, ROW, 512, 512))
            except rasterio.RasterioIOError as err:
                # only the anomaly may be absent, and then it must read as fill
                if variable != "sst_anomaly":
                    raise
                click.echo(f"{day} {variable}: no COG ({err})")
                want = np.full_like(got, VARIABLES[variable].fill_value)
            np.testing.assert_array_equal(got, want)
            click.echo(f"{day} {variable}: equal")


if __name__ == "__main__":
    main()
