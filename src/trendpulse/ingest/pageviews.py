"""Build the daily pageviews table for Wikidata-labelled articles from the dump archive.

    bronze/dump_archive (all en/th/ko rows, per-day encoded)
      + silver/entities (lang, page_id, qid, domain)
      -> silver/pageviews/lang=xx/month=YYYY-MM  (lang, page_id, date, views)  human views, access summed
      -> silver/pageviews_access/...             same, split by access (for bot cleaning)

Entities come from Wikidata + page_props (page_id -> QID), so page ids follow each article
through renames; titles are only used for display.
"""

from __future__ import annotations

import logging
import shutil

import duckdb
import polars as pl

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.ingest.dumps import SUCCESS, is_done

log = logging.getLogger(__name__)

# 'A'..'_' encode days 1..31 in monthly dumps.
_DECODE_SQL = """
    WITH pieces AS (
        SELECT a.lang, a.page_id, a.access,
               unnest(regexp_extract_all(a.daily_counts, '[A-_][0-9]+')) AS piece
        FROM read_parquet('{archive}/**/*.parquet', hive_partitioning = true) a
        JOIN entities e ON e.lang = a.lang AND e.page_id = a.page_id
    )
    SELECT lang, page_id, access,
           make_date({year}, {month}, ascii(piece[1]) - 64) AS date,
           CAST(piece[2:] AS INTEGER) AS views
    FROM pieces
"""


def titles(lang: str, year: int, month: int) -> pl.DataFrame:
    """(page_id, title) as seen in one archived month, for display only: the most viewed real title
    (not the dump's "-" placeholder, D18)."""
    archive = paths.archive_partition(year, month)
    con = duckdb.connect()
    df = con.sql(f"""
        SELECT page_id, arg_max(title, monthly_total) AS title
        FROM read_parquet('{archive}/lang={lang}/*.parquet')
        WHERE title <> '-' GROUP BY 1
    """).pl()
    con.close()
    return df


def build_month(year: int, month: int, entities: pl.DataFrame) -> int:
    """Decode one archived month for entity page ids. Returns rows written."""
    archive = paths.archive_partition(year, month)
    if not (archive / SUCCESS).exists():
        raise RuntimeError(f"month {year}-{month:02d} not archived")
    con = duckdb.connect()
    con.register("entities", entities.select("lang", "page_id").to_arrow())
    con.execute(f"CREATE TEMP TABLE m AS {_DECODE_SQL.format(archive=archive, year=year, month=month)}")
    n = 0
    for table, select in [
        ("pageviews_access", "SELECT lang, page_id, date, access, views FROM m"),
        ("pageviews", "SELECT lang, page_id, date, sum(views)::INTEGER AS views FROM m GROUP BY ALL"),
    ]:
        root = paths.DATA / "silver" / table
        for lang in entities["lang"].unique().to_list():
            out = root / f"lang={lang}" / f"month={year:04d}-{month:02d}"
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            sql = f"SELECT * EXCLUDE (lang) FROM ({select}) WHERE lang = '{lang}' ORDER BY page_id, date"
            con.execute(f"COPY ({sql}) TO '{out}/data.parquet' (FORMAT parquet, COMPRESSION zstd)")
        if table == "pageviews":
            n = con.execute("SELECT count(*) FROM (" + select + ")").fetchall()[0][0]  # type: ignore[index]
    con.close()
    return int(n)


def build_all(cfg: Scope | None = None, rebuild: bool = False) -> None:
    """Decode every archived month not built yet (all months if rebuild=True)."""
    cfg = cfg or scope()
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet")
    for y, m in cfg.period.months():
        if not is_done(y, m):
            continue
        marker = paths.PAGEVIEWS / f"_built_{y:04d}-{m:02d}"
        if marker.exists() and not rebuild:
            continue
        n = build_month(y, m, ent)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(n))
        log.info("pageviews %d-%02d: %d rows", y, m, n)
