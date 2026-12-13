"""Leak-free features, computed per article from the dense daily table (gold/daily).

THE RULE: a feature for day t may only use rows with date <= t. Every expression below is a
backward-looking rolling window, a lag (shift with a positive offset), or a cumulative
statistic. Never use shift(-k) here. `tests/test_features.py::test_no_future_leakage` checks
this by recomputing features on data cut off at t and comparing.

Groups:
- attention: levels, growth, acceleration, ratios to baseline / past peak, volatility
- history:   current/past trends, days since the last trend, article age
- calendar:  weekday, month, public holidays (known in advance, so not a leak)
- metadata:  joined separately (static Wikidata facts; see features/build.py)
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import holidays
import polars as pl

ATTENTION = [
    "log_v1",
    "log_avg7",
    "log_avg28",
    "log_med28",
    "log_base",
    "ratio_avg7_base",
    "ratio_avg7_avg28",
    "growth_1",
    "growth_7",
    "growth_28",
    "accel_7",
    "ratio_avg7_peak",
    "days_since_peak",
    "volatility_28",
    "share_nonzero_28",
]
HISTORY = [
    "hot",
    "trending",
    "trending_days_30",
    "n_past_trends",
    "days_since_trend",
    "age_days",
]
CALENDAR = ["dow", "month", "holiday_today", "holiday_next_7"]
TOPLIST = ["top_rank", "top_days_7"]


def add_toplist(df: pl.DataFrame) -> pl.DataFrame:
    """Needs `top_rank` (rank among all articles that day, null outside the top 1,000)."""
    if "top_rank" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Int32).alias("top_rank"))
    return df.with_columns(
        pl.col("top_rank")
        .is_not_null()
        .cast(pl.Int32)
        .rolling_sum(7, min_samples=1)
        .over("page_id")
        .alias("top_days_7")
    )


def _lag(e: pl.Expr, k: int) -> pl.Expr:
    assert k > 0, "lags must look backwards"
    return e.shift(k).over("page_id")


def add_attention(df: pl.DataFrame) -> pl.DataFrame:
    """Input: page_id, date, views, avg7, med28, base (sorted by page_id, date)."""
    v = pl.col("views").cast(pl.Float64)
    out = df.with_columns(
        v.rolling_mean(28).over("page_id").alias("avg28"),
        v.log1p().rolling_std(28).over("page_id").alias("volatility_28"),
        (v > 0).cast(pl.Float64).rolling_mean(28).over("page_id").alias("share_nonzero_28"),
        pl.col("avg7").cum_max().over("page_id").alias("_peak"),
    )
    out = out.with_columns(
        v.log1p().alias("log_v1"),
        pl.col("avg7").log1p().alias("log_avg7"),
        pl.col("avg28").log1p().alias("log_avg28"),
        pl.col("med28").log1p().alias("log_med28"),
        pl.col("base").log1p().alias("log_base"),
        ((pl.col("avg7") + 1) / (pl.col("base") + 1)).log().alias("ratio_avg7_base"),
        ((pl.col("avg7") + 1) / (pl.col("avg28") + 1)).log().alias("ratio_avg7_avg28"),
        ((v + 1) / (_lag(v, 1) + 1)).log().alias("growth_1"),
        ((pl.col("avg7") + 1) / (_lag(pl.col("avg7"), 7) + 1)).log().alias("growth_7"),
        ((pl.col("avg7") + 1) / (_lag(pl.col("avg7"), 28) + 1)).log().alias("growth_28"),
        ((pl.col("avg7") + 1) / (pl.col("_peak") + 1)).log().alias("ratio_avg7_peak"),
    )
    # days since the running peak was set (resets whenever a new peak is reached)
    out = out.with_columns((pl.col("avg7") >= pl.col("_peak")).fill_null(False).alias("_at_peak"))
    out = out.with_columns(
        pl.when(pl.col("_at_peak")).then(pl.col("date")).otherwise(None).forward_fill().over("page_id").alias("_pd")
    ).with_columns((pl.col("date") - pl.col("_pd")).dt.total_days().alias("days_since_peak"))
    out = out.with_columns((pl.col("growth_7") - _lag(pl.col("growth_7"), 7)).alias("accel_7"))
    return out.drop("_peak", "_at_peak", "_pd")


def add_history(df: pl.DataFrame) -> pl.DataFrame:
    """Input also needs: hot, trending (trend *open* at t, see labels.core.open_flags). Trend flags at t are known at t
    (they only use avg7/base up to t; the frozen-baseline episode flag uses the onset's
    baseline, which is also in the past)."""
    t = pl.col("trending").cast(pl.Int32)
    starts = (pl.col("trending") & ~_lag(pl.col("trending"), 1).fill_null(False)).cast(pl.Int32)
    out = df.with_columns(
        t.rolling_sum(30, min_samples=1).over("page_id").alias("trending_days_30"),
        starts.cum_sum().over("page_id").alias("n_past_trends"),
        pl.when(pl.col("trending")).then(pl.col("date")).otherwise(None).forward_fill().over("page_id").alias("_lt"),
        # first day with views, carried forward: only ever uses days <= t
        pl.when((pl.col("views") > 0) & ((pl.col("views") > 0).cast(pl.Int32).cum_sum().over("page_id") == 1))
        .then(pl.col("date"))
        .otherwise(None)
        .forward_fill()
        .over("page_id")
        .alias("_fs"),
    )
    return out.with_columns(
        (pl.col("date") - pl.col("_lt")).dt.total_days().alias("days_since_trend"),
        (pl.col("date") - pl.col("_fs")).dt.total_days().alias("age_days"),
    ).drop("_lt", "_fs")


@lru_cache(maxsize=8)
def _holiday_dates(country: str, years: tuple[int, ...]) -> frozenset[dt.date]:
    return frozenset(holidays.country_holidays(country, years=list(years)).keys())


HOLIDAY_COUNTRY = {"en": "US", "th": "TH", "ko": "KR"}


def add_calendar(df: pl.DataFrame, lang: str) -> pl.DataFrame:
    years = tuple(range(df["date"].min().year, df["date"].max().year + 2))  # type: ignore[union-attr]
    hol = sorted(_holiday_dates(HOLIDAY_COUNTRY[lang], years))
    hol_s = pl.Series("h", hol, dtype=pl.Date)
    upcoming = sorted({h - dt.timedelta(days=k) for h in hol for k in range(1, 8)})
    return df.with_columns(
        pl.col("date").dt.weekday().alias("dow"),
        pl.col("date").dt.month().alias("month"),
        pl.col("date").is_in(hol_s.implode()).alias("holiday_today"),
        pl.col("date").is_in(pl.Series(upcoming, dtype=pl.Date).implode()).alias("holiday_next_7"),
    )


def per_article_features(df: pl.DataFrame, lang: str) -> pl.DataFrame:
    """All per-article feature groups. Input sorted by page_id, date."""
    return add_calendar(add_toplist(add_history(add_attention(df))), lang)


# ---------------------------------------------------------------- fad vs lasting extras

FAD = [
    "ep_day",
    "ep_hot_days",
    "ep_log_peak",
    "ep_peak_vs_base",
    "ep_now_vs_peak",
    "ep_growth_since_onset",
    "ep_days_since_peak",
]


def episode_features(daily: pl.DataFrame, episodes: pl.DataFrame, observe_days: int) -> pl.DataFrame:
    """Features over the first `observe_days` of each episode, measured at
    t = onset + observe_days - 1. Uses only days onset..t (all <= t)."""
    ep = episodes.select("page_id", "onset", "base_at_onset").with_columns(
        (pl.col("onset") + pl.duration(days=observe_days - 1)).alias("t")
    )
    win = daily.select("page_id", "date", "avg7", "hot").join(ep, on="page_id")
    win = win.filter((pl.col("date") >= pl.col("onset")) & (pl.col("date") <= pl.col("t")))
    agg = win.group_by("page_id", "onset").agg(
        pl.col("hot").sum().alias("ep_hot_days"),
        pl.col("avg7").max().alias("_peak"),
        pl.col("avg7").sort_by("date").first().alias("_first"),
        pl.col("avg7").sort_by("date").last().alias("_last"),
        (pl.col("t").first() - pl.col("date").sort_by("avg7").last()).dt.total_days().alias("ep_days_since_peak"),
        pl.col("base_at_onset").first().alias("_base"),
        pl.col("t").first().alias("t"),
    )
    return agg.with_columns(
        pl.lit(observe_days).alias("ep_day"),
        pl.col("_peak").log1p().alias("ep_log_peak"),
        ((pl.col("_peak") + 1) / (pl.col("_base") + 1)).log().alias("ep_peak_vs_base"),
        ((pl.col("_last") + 1) / (pl.col("_peak") + 1)).log().alias("ep_now_vs_peak"),
        ((pl.col("_last") + 1) / (pl.col("_first") + 1)).log().alias("ep_growth_since_onset"),
    ).drop("_peak", "_first", "_last", "_base")
