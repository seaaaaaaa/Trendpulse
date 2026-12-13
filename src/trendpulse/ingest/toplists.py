"""Daily top-1,000 articles per language, computed from the dump archive (no API calls).

"Articles" = pages that have a Wikidata item (page_props), which excludes the Main Page's
special/maintenance neighbours in practice and works the same way in every language.

Exact shortcut: decoding every row of a month is expensive, so we first keep only pages with
monthly_total >= T and compute the daily cutoff c(d) = views of rank 1000 on day d. If
min_d c(d) >= T, every page that could reach the top 1,000 on any day had at least T views
that month and was included, so the result is exact. Otherwise T is lowered and we retry.
Ranks use raw (not bot-cleaned) human views, like Wikimedia's own top lists.
"""

from __future__ import annotations

import logging

import duckdb

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.ingest.dumps import is_done
from trendpulse.ingest.pageviews import _DECODE_SQL

log = logging.getLogger(__name__)
TOP_N = 1000
START_T = {"en": 5000, "ko": 500, "th": 200}


def build_month(year: int, month: int, lang: str) -> int:
    out = paths.TOPLISTS / f"lang={lang}" / f"month={year:04d}-{month:02d}.parquet"
    archive = paths.archive_partition(year, month)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW pp AS SELECT page_id FROM '{paths.PAGE_PROPS}/{lang}.parquet'")
    t = START_T.get(lang, 100)
    while True:
        # reuse the tested per-day decoder, restricted to big pages of this language
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW entities AS
            SELECT '{lang}' AS lang, a.page_id
            FROM read_parquet('{archive}/lang={lang}/*.parquet') a
            WHERE a.page_id IN (SELECT page_id FROM pp)
            GROUP BY a.page_id HAVING sum(a.monthly_total) >= {t}
        """)
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE ranked AS
            WITH d AS ({_DECODE_SQL.format(archive=archive, year=year, month=month)}),
                 s AS (SELECT page_id, date, sum(views) AS views FROM d WHERE lang = '{lang}' GROUP BY ALL)
            SELECT date, page_id, views, row_number() OVER (PARTITION BY date ORDER BY views DESC, page_id) AS rank
            FROM s QUALIFY rank <= {TOP_N}
        """)
        row = con.execute(f"""
            SELECT min(cut), count(*) FROM (
                SELECT date, CASE WHEN count(*) < {TOP_N} THEN 0 ELSE min(views) END AS cut
                FROM ranked GROUP BY date)
        """).fetchall()[0]
        assert row is not None
        min_cut = row[0] or 0
        if min_cut >= t or t <= 1:
            break
        log.info("%s %d-%02d: cutoff %s < T=%d, retrying with lower T", lang, year, month, min_cut, t)
        t = max(1, int(min_cut) // 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT * FROM ranked ORDER BY date, rank) TO '{out}' (FORMAT parquet)")
    n = con.execute("SELECT count(*) FROM ranked").fetchall()[0][0]  # type: ignore[index]
    con.close()
    return int(n)


def build_all(cfg: Scope | None = None, rebuild: bool = False) -> None:
    cfg = cfg or scope()
    for y, m in cfg.period.months():
        if not is_done(y, m):
            continue
        for lang in cfg.languages:
            out = paths.TOPLISTS / f"lang={lang}" / f"month={y:04d}-{m:02d}.parquet"
            if out.exists() and not rebuild:
                continue
            n = build_month(y, m, lang)
            log.info("toplist %s %d-%02d: %d rows", lang, y, m, n)
