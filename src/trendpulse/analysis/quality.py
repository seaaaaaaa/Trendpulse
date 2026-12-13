"""Data-quality checks for Checkpoint 1.

1. Dumps vs API: our daily human views (summed over access types) for a random sample of
   articles should equal Wikimedia's Pageviews API (agent=user, all-access) exactly.
2. Coverage: entities per language/domain, how many ever have views, how many are candidates.
"""

from __future__ import annotations

import datetime as dt
import logging
import urllib.parse

import duckdb
import polars as pl

from trendpulse import paths
from trendpulse.http import PoliteSession

log = logging.getLogger(__name__)
API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{lang}.wikipedia/all-access/user/{title}/daily/{a}/{b}"


def sample_articles(lang: str, year: int, month: int, n: int, seed: int = 7) -> pl.DataFrame:
    """Random film/TV pages with >= 100 views that month AND exactly one title (no renames,
    redirect titles or '-' placeholder rows), so the API's per-title count and our per-page
    count measure the same thing."""
    archive = paths.archive_partition(year, month)
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(
        (pl.col("lang") == lang) & pl.col("domain").is_in(["film", "tv"])
    )
    con = duckdb.connect()
    con.register("ent", ent.to_arrow())
    df = con.sql(f"""
        WITH a AS (SELECT * FROM read_parquet('{archive}/lang={lang}/*.parquet')),
             one AS (
                SELECT page_id, any_value(title) AS title, sum(monthly_total) AS total
                FROM a WHERE page_id IN (SELECT page_id FROM ent)
                GROUP BY page_id HAVING count(DISTINCT title) = 1 AND total >= 100
             )
        SELECT * FROM one
        WHERE title <> '-' AND title NOT IN (SELECT title FROM a WHERE a.page_id NOT IN (SELECT page_id FROM one))
    """).pl()
    con.close()
    return df.sample(min(n, df.height), seed=seed)


def multi_title_share(lang: str, year: int, month: int) -> dict[str, float]:
    """How much of our film/TV views arrive under a page's non-main titles ('-' placeholder,
    redirects, old titles). These count toward the page by design (attention to the work,
    whatever title was used), so per-title API figures would undercount them."""
    archive = paths.archive_partition(year, month)
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(
        (pl.col("lang") == lang) & pl.col("domain").is_in(["film", "tv"])
    )
    con = duckdb.connect()
    con.register("ent", ent.to_arrow())
    row = con.execute(f"""
        WITH t AS (
            SELECT page_id, title, sum(monthly_total) AS v
            FROM read_parquet('{archive}/lang={lang}/*.parquet')
            WHERE page_id IN (SELECT page_id FROM ent) GROUP BY ALL
        ), main AS (SELECT page_id, arg_max(title, v) AS main_title FROM t WHERE title <> '-' GROUP BY 1)
        SELECT sum(v) AS total,
               sum(v) FILTER (WHERE title = '-') AS dash,
               sum(v) FILTER (WHERE title <> '-' AND title <> main_title) AS other_titles
        FROM t JOIN main USING (page_id)
    """).fetchall()[0]
    con.close()
    total, dash, other = (x or 0 for x in row)
    return {"lang": lang, "dash_share": dash / total, "other_title_share": other / total}


def dumps_vs_api(lang: str, year: int, month: int, n: int = 10, session: PoliteSession | None = None) -> pl.DataFrame:
    session = session or PoliteSession()
    first = dt.date(year, month, 1)
    last = (first + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
    ours = pl.read_parquet(paths.pageviews_partition(lang, year, month) / "data.parquet")
    rows = []
    for page_id, title, _ in sample_articles(lang, year, month, n).iter_rows():
        url = API.format(
            lang=lang,
            title=urllib.parse.quote(title, safe=""),
            a=first.strftime("%Y%m%d00"),
            b=last.strftime("%Y%m%d00"),
        )
        try:
            items = session.get(url).json().get("items", [])
        except Exception as e:  # a renamed title can 404 on the API; report, don't fail
            log.warning("API failed for %s: %s", title, e)
            continue
        api = {dt.datetime.strptime(i["timestamp"][:8], "%Y%m%d").date(): i["views"] for i in items}
        mine = dict(ours.filter(pl.col("page_id") == page_id).select("date", "views").iter_rows())
        days = sorted(set(api) | set(mine))
        diff = sum(abs(api.get(d, 0) - mine.get(d, 0)) for d in days)
        total = sum(api.values())
        rows.append(
            {"lang": lang, "title": title, "api_views": total, "our_views": sum(mine.values()), "abs_diff": diff}
        )
    return pl.DataFrame(rows)


def coverage() -> pl.DataFrame:
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet")
    con = duckdb.connect()
    con.register("ent", ent.to_arrow())
    seen = con.sql(f"""
        SELECT DISTINCT lang, page_id
        FROM read_parquet('{paths.PAGEVIEWS}/*/*/*.parquet', hive_partitioning = true)
    """).pl()
    con.close()
    return (
        ent.join(seen.with_columns(pl.lit(True).alias("has_views")), on=["lang", "page_id"], how="left")
        .group_by("lang", "domain")
        .agg(pl.len().alias("articles"), pl.col("has_views").fill_null(False).sum().alias("with_views"))
        .sort("lang", "domain")
    )
