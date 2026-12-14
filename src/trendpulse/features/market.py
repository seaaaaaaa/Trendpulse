"""Language-wide ("market") traffic features: how all film & TV articles of a language are moving.

Why: Korean film/TV views jumped ~1.9x in August 2023 across most articles at once (a traffic-
source change, not bots; reports/checkpoint1). Without a language-wide signal a model can't
tell "everything rose" from "this title rose". All windows end at day t.

  mkt_log_avg7     log of the language's mean daily film/TV views over t-6..t
  mkt_growth_7     log(avg7(t) / avg7(t-7))
  mkt_ratio_base   log(avg7(t) / median daily total over t-96..t-7), same window as article baselines
  rel_growth_7     the article's growth_7 minus mkt_growth_7
  rel_ratio_base   the article's ratio_avg7_base minus mkt_ratio_base
"""

from __future__ import annotations

import duckdb
import polars as pl

from trendpulse import paths

MARKET = ["mkt_log_avg7", "mkt_growth_7", "mkt_ratio_base", "rel_growth_7", "rel_ratio_base"]


def daily_totals(domains: list[str]) -> pl.DataFrame:
    """lang, date, views: total human views of all film/TV articles per language and day."""
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("domain").is_in(domains))
    con = duckdb.connect()
    con.register("ent", ent.select("lang", "page_id").to_arrow())
    df = con.sql(f"""
        SELECT p.lang, p.date, sum(p.views)::DOUBLE AS views
        FROM read_parquet('{paths.PAGEVIEWS}/*/*/*.parquet', hive_partitioning = true) p
        JOIN ent ON ent.lang = p.lang AND ent.page_id = p.page_id
        GROUP BY ALL
    """).pl()
    con.close()
    return df


def market_features(totals: pl.DataFrame) -> pl.DataFrame:
    """totals: lang, date, views (one row per language-day; missing days count as 0)."""
    grid = (
        totals.select("lang")
        .unique()
        .join(
            pl.DataFrame({"date": pl.date_range(totals["date"].min(), totals["date"].max(), "1d", eager=True)}),
            how="cross",
        )
    )
    d = (
        grid.join(totals, on=["lang", "date"], how="left")
        .with_columns(pl.col("views").fill_null(0.0))
        .sort("lang", "date")
    )
    d = d.with_columns(pl.col("views").rolling_mean(7).over("lang").alias("_avg7")).with_columns(
        pl.col("views").rolling_median(90).shift(7).over("lang").alias("_base"),
        pl.col("_avg7").shift(7).over("lang").alias("_prev7"),
    )
    return d.select(
        "lang",
        "date",
        pl.col("_avg7").log1p().alias("mkt_log_avg7"),
        ((pl.col("_avg7") + 1) / (pl.col("_prev7") + 1)).log().alias("mkt_growth_7"),
        ((pl.col("_avg7") + 1) / (pl.col("_base") + 1)).log().alias("mkt_ratio_base"),
    )


def add_market(rows: pl.DataFrame, market: pl.DataFrame) -> pl.DataFrame:
    """Join market features on (lang, date) and add the article-vs-market differences."""
    return rows.join(market, on=["lang", "date"], how="left").with_columns(
        (pl.col("growth_7") - pl.col("mkt_growth_7")).alias("rel_growth_7"),
        (pl.col("ratio_avg7_base") - pl.col("mkt_ratio_base")).alias("rel_ratio_base"),
    )
