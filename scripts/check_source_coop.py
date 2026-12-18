"""Temporary: check that a scratch store's endpoint rejects competing writes."""

import os
from concurrent.futures import ThreadPoolExecutor

import click
import icechunk
import obstore
import zarr
from obstore.exceptions import AlreadyExistsError, PreconditionError
from obstore.store import S3Store

from ghrsst_virtual.catalog import Source
from ghrsst_virtual.store import open_repo

WRITERS = 4


def check_conditional_writes(store: S3Store) -> None:
    """Icechunk's commits rely on these two refusals."""
    key = "conditional-write-probe"
    first = obstore.put(store, key, b"one", mode="create")
    try:
        obstore.put(store, key, b"two", mode="create")
    except AlreadyExistsError:
        click.echo("create over an existing object: refused")
    else:
        raise SystemExit("FAILED: an existing object was overwritten")

    obstore.put(store, key, b"three", mode={"e_tag": first["e_tag"]})
    try:
        obstore.put(store, key, b"four", mode={"e_tag": first["e_tag"]})
    except PreconditionError:
        click.echo("update with a stale ETag: refused")
    else:
        raise SystemExit("FAILED: a stale update was accepted")


def check_competing_commits(repo: icechunk.Repository) -> None:
    sessions = [repo.writable_session("main") for _ in range(WRITERS)]
    for i, session in enumerate(sessions):
        zarr.open_group(session.store, mode="r+").attrs["writer"] = i

    def commit(session: icechunk.Session) -> bool:
        try:
            session.commit("competing commit")
        except icechunk.ConflictError:
            return False
        return True

    with ThreadPoolExecutor(WRITERS) as pool:
        wins = sum(pool.map(commit, sessions))
    if wins != 1:
        raise SystemExit(f"FAILED: {wins} of {WRITERS} competing commits succeeded")
    click.echo(f"{WRITERS} competing commits: 1 succeeded, the rest conflicted")


@click.command()
@click.option("--store", required=True)
@click.option("--endpoint-url", required=True)
def main(store: str, endpoint_url: str) -> None:
    bucket, _, prefix = store.removeprefix("s3://").partition("/")
    probe = S3Store(
        bucket,
        prefix=f"{prefix}-probe",
        endpoint=endpoint_url,
        region="us-west-2",
        access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        session_token=os.environ["AWS_SESSION_TOKEN"],
        virtual_hosted_style_request=False,
        client_options={"allow_http": endpoint_url.startswith("http://")},
    )
    check_conditional_writes(probe)
    check_competing_commits(open_repo(store, Source(), endpoint_url=endpoint_url))


if __name__ == "__main__":
    main()
