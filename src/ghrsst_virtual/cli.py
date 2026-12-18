"""Command line interface."""

import logging

import click

from . import sync as pipeline
from .catalog import Source, load_catalog
from .store import DEFAULT_STORE, open_repo

store_option = click.option(
    "--store",
    default=DEFAULT_STORE,
    show_default=True,
    help="Icechunk repository: s3:// URL or local path.",
)
endpoint_option = click.option(
    "--endpoint-url", help="S3-compatible endpoint of the store, if not AWS."
)


@click.group()
def main() -> None:
    """Virtual Icechunk datacube of the GHRSST MUR COGs."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("ghrsst_virtual").setLevel(logging.INFO)


@main.command()
@store_option
@endpoint_option
def init(store: str, endpoint_url: str | None) -> None:
    """Create the empty store, sized to the catalog."""
    source = Source()
    repo = open_repo(store, source, create=True, endpoint_url=endpoint_url)
    pipeline.init(repo, source, load_catalog())
    click.echo(f"Created {store}")


@main.command()
@store_option
@endpoint_option
@click.option("--limit", type=click.IntRange(min=1), help="Index at most N days.")
def sync(store: str, endpoint_url: str | None, limit: int | None) -> None:
    """Index new and rewritten days. On an empty store, this is the backfill."""
    source = Source()
    repo = open_repo(store, source, endpoint_url=endpoint_url)
    count = pipeline.sync(repo, source, load_catalog(), limit)
    click.echo(f"Indexed {count} days")
