"""The published COGs: where they are, and which days exist."""

import io
from dataclasses import dataclass
from datetime import date
from typing import Any

import icechunk
import obstore
import pyarrow.parquet as pq
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore, S3Store

START = date(2002, 6, 1)
REGION = "us-west-2"


@dataclass(frozen=True, slots=True)
class Day:
    date: date
    updated: int  # epoch seconds of the catalog's `updated`; 0 if it has none
    has_anomaly: bool

    @property
    def index(self) -> int:
        """Position on the store's daily time axis."""
        return (self.date - START).days


@dataclass(frozen=True, slots=True)
class Source:
    """A COG tree: `bucket` is an s3:// bucket or file:// directory."""

    bucket: str = "s3://us-west-2.opendata.source.coop"
    prefix: str = "ausantarctic/ghrsst-mur-v2"

    @property
    def is_s3(self) -> bool:
        return self.bucket.startswith("s3://")

    def cog_url(self, day: date, variable: str) -> str:
        name = f"{day:%Y%m%d}090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1"
        return f"{self.bucket}/{self.prefix}/{day:%Y/%m/%d}/{name}_{variable}.tif"

    def object_store(self) -> S3Store | LocalStore:
        if self.is_s3:
            bucket = self.bucket.removeprefix("s3://")
            return S3Store(bucket, region=REGION, skip_signature=True)
        return LocalStore()

    def registry(self) -> ObjectStoreRegistry:
        key = self.bucket if self.is_s3 else "file://"
        return ObjectStoreRegistry({key: self.object_store()})

    def chunk_container(self) -> icechunk.VirtualChunkContainer:
        if self.is_s3:
            store = icechunk.s3_store(region=REGION, anonymous=True)
        else:
            store = icechunk.local_filesystem_store(self.bucket.removeprefix("file://"))
        return icechunk.VirtualChunkContainer(f"{self.bucket}/", store=store)

    def credentials(self) -> Any:
        if self.is_s3:
            return icechunk.s3_anonymous_credentials()
        return icechunk.credentials.LocalFileSystemAccess


def parse_catalog(parquet: bytes) -> list[Day]:
    """Days safe to reference. Preliminary COGs are overwritten within days.

    `nrt_only` days are past dates that only have a near-real-time file.
    """
    rows = pq.read_table(
        io.BytesIO(parquet), columns=["datetime", "ghrsst:status", "updated", "assets"]
    ).to_pylist()
    return sorted(
        (
            Day(
                date=row["datetime"].date(),
                updated=int(row["updated"].timestamp()) if row["updated"] else 0,
                has_anomaly=row["assets"]["sst_anomaly"] is not None
                and row["assets"]["sst_anomaly"]["href"] is not None,
            )
            for row in rows
            if row["ghrsst:status"] in ("final", "nrt_only")
        ),
        key=lambda day: day.date,
    )


def load_catalog() -> list[Day]:
    source = Source()
    key = f"{source.prefix}/ghrsst-mur-v2.parquet"
    return parse_catalog(bytes(obstore.get(source.object_store(), key).bytes()))
