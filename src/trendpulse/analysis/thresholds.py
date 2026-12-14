"""Propose per-language thresholds from training-period data only (2020-2021), for the user to
freeze in DEFINITIONS.md.

Anchor: the English start values (eligibility median 20, trending average 1,000). Two ways to
carry them over to ko/th, so "eligible" and "big enough to trend" mean comparable things in
languages of very different size:
  - traffic scale: multiply by the language's overall traffic level relative to English
    (views of the daily 1,000th most-viewed article; all articles, not just film/TV)
  - quantile matching (trending minimum only): the same share of eligible article-days above
    the line as in English
Sensitivity tables show what each candidate value does.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import polars as pl

from trendpulse import paths

TRAIN_START = dt.date(2020, 4, 10)  # first day with a full baseline window
TRAIN_END = dt.date(2021, 12, 31)  # first backtest test year is 2022: keep it untouched
EN_ANCHOR = {"elig": 20.0, "trend": 1000.0}
# Includes values well below the starting ones: traffic scaling (ko ~1.4%, th ~1.1% of English
# at rank 1,000) points to much lower ko/th minimums than en's 20 / 1,000.
CANDIDATES = {
    "elig": {"en": [10, 20, 50], "ko": [1, 2, 5, 10], "th": [1, 2, 5, 10]},
    "trend": {"en": [500, 1000, 2000], "ko": [15, 30, 50, 100, 150, 200], "th": [10, 25, 50, 100, 175, 200]},
}


def _con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"""
        CREATE VIEW d AS SELECT * FROM read_parquet('{paths.GOLD}/daily/*/*.parquet', hive_partitioning = true)
        WHERE date BETWEEN DATE '{TRAIN_START}' AND DATE '{TRAIN_END}'
    """)
    return con


def traffic_scale() -> pl.DataFrame:
    """Each language's overall traffic level relative to English: the median over training days
    of (views of the day's 1,000th most-viewed article in lang) / (same in en). Uses all
    articles, so it is independent of our film/TV pre-filters."""
    con = duckdb.connect()
    df = con.sql(f"""
        WITH c AS (
            SELECT lang, date, views FROM read_parquet('{paths.TOPLISTS}/*/*.parquet', hive_partitioning = true)
            WHERE rank = 1000 AND date BETWEEN DATE '{TRAIN_START}' AND DATE '{TRAIN_END}'
        )
        SELECT c.lang, median(c.views / en.views) AS scale, median(c.views) AS rank1000_views
        FROM c JOIN c en ON en.date = c.date AND en.lang = 'en'
        GROUP BY c.lang ORDER BY c.lang
    """).pl()
    con.close()
    return df.with_columns(
        (pl.col("scale") * EN_ANCHOR["elig"]).alias("elig_scaled"),
        (pl.col("scale") * EN_ANCHOR["trend"]).alias("trend_scaled"),
    )


def quantile_matched_trend() -> pl.DataFrame:
    """Share of eligible English article-days with avg7 >= 1,000, and the ko/th avg7 at the same
    share of their eligible article-days. Eligible days are fully present in gold/daily for
    every language (the pre-filter is provably safe for them), so the populations compare."""
    con = _con()
    share = con.execute(
        f"SELECT avg((avg7 >= {EN_ANCHOR['trend']})::DOUBLE) FROM d WHERE lang = 'en' AND eligible"
    ).fetchall()[0][0]  # type: ignore[index]
    out = []
    for lang in ("en", "ko", "th"):
        q = con.execute(
            f"SELECT quantile_cont(avg7, {1 - share}) FROM d WHERE lang = '{lang}' AND eligible"
        ).fetchall()[0][0]  # type: ignore[index]
        out.append({"lang": lang, "en_share_above": share, "trend_matched": q})
    con.close()
    return pl.DataFrame(out)


def sensitivity() -> pl.DataFrame:
    """For each candidate value: mean eligible articles per day, or trend onsets per year
    (an onset = a day meeting the trending rule after >= 3 days that didn't; unfrozen baseline,
    so slightly approximate: the exact count comes from the frozen-baseline rerun)."""
    con = _con()
    rows = []
    years = (TRAIN_END - TRAIN_START).days / 365.25
    for lang, values in CANDIDATES["elig"].items():
        for v in values:
            n = con.execute(f"""
                SELECT avg(n) FROM (SELECT date, count(*) AS n FROM d
                WHERE lang = '{lang}' AND med28 >= {v} GROUP BY date)
            """).fetchall()[0][0]  # type: ignore[index]
            rows.append({"threshold": "elig", "lang": lang, "value": v, "result": n, "unit": "eligible articles/day"})
    for lang, values in CANDIDATES["trend"].items():
        for v in values:
            n = con.execute(f"""
                WITH h AS (
                    SELECT page_id, date, (avg7 >= 3 * base AND avg7 >= {v}) AS hot FROM d WHERE lang = '{lang}'
                ), q AS (
                    SELECT hot, sum((NOT hot)::INT) OVER (PARTITION BY page_id ORDER BY date
                        ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS quiet
                    FROM h
                )
                SELECT count(*) FROM q WHERE hot AND quiet = 3
            """).fetchall()[0][0]  # type: ignore[index]
            rows.append(
                {"threshold": "trend", "lang": lang, "value": v, "result": n / years, "unit": "trend onsets/year"}
            )
    con.close()
    return pl.DataFrame(rows)
