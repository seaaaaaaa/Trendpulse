"""DuckDB database of *views* over the Parquet files (no copies of the data).
Rebuilding takes seconds: `uv run trendpulse db`."""

from __future__ import annotations

from pathlib import Path

import duckdb

from trendpulse import paths

VIEWS = {
    "dump_archive": (paths.DUMP_ARCHIVE, "*/*/*.parquet"),
    "pageviews": (paths.PAGEVIEWS, "*/*/*.parquet"),
    "pageviews_access": (paths.DATA / "silver" / "pageviews_access", "*/*/*.parquet"),
    "entities": (paths.ENTITIES, "entities.parquet"),
    "wikidata_meta": (paths.WIKIDATA, "metadata.parquet"),
    "daily": (paths.GOLD / "daily", "*/*.parquet"),
    "episodes": (paths.GOLD, "episodes.parquet"),
    "snapshots": (paths.GOLD, "snapshots.parquet"),
}


def create_views(db_path: Path = paths.DUCKDB_PATH) -> list[str]:
    """Create one view per dataset that exists on disk. Returns the names created."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    made = []
    for name, (root, pattern) in VIEWS.items():
        if not any(root.glob(pattern)):
            continue
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS "
            f"SELECT * FROM read_parquet('{root}/{pattern}', hive_partitioning = true, union_by_name = true)"
        )
        made.append(name)
    con.close()
    return made


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(paths.DUCKDB_PATH), read_only=read_only)
