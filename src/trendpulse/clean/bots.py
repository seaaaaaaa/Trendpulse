"""Flag and neutralise likely automated spikes that slipped past Wikimedia's agent=user filter.

Causal by design: the rule for day t uses only day t and the days before it, so the
backtest sees exactly what a live system would. (A "spike that vanishes the next day" rule
would need day t+1 and is therefore not used.)

Day t is flagged when ALL hold:
  1. total views(t) >= SPIKE_RATIO x median views(t-28 .. t-1) and >= min_views
  2. desktop share(t) >= DESKTOP_SHARE
  3. the article's usual desktop share (t-28 .. t-1) < USUAL_DESKTOP_MAX
     (genuinely desktop-heavy articles are left alone)
Flagged days get views := median views(t-28 .. t-1).
"""

from __future__ import annotations

import polars as pl

SPIKE_RATIO = 10.0
DESKTOP_SHARE = 0.9
USUAL_DESKTOP_MAX = 0.6


def flag_bot_days(df: pl.DataFrame, min_views: float) -> pl.DataFrame:
    """Input: page_id, date, views (total), desktop (sorted by page_id, date, dense days).
    Adds: bot_flag, views_clean."""
    v = pl.col("views").cast(pl.Float64)
    past_med = v.shift(1).rolling_median(28, min_samples=7).over("page_id")
    past_desk = pl.col("desktop").cast(pl.Float64).shift(1).rolling_sum(28, min_samples=7).over("page_id") / (
        v.shift(1).rolling_sum(28, min_samples=7).over("page_id") + 1
    )
    share_today = pl.col("desktop").cast(pl.Float64) / (v + 1e-9)
    flag = (
        (v >= SPIKE_RATIO * past_med.clip(lower_bound=1))
        & (v >= min_views)
        & (share_today >= DESKTOP_SHARE)
        & (past_desk < USUAL_DESKTOP_MAX)
    ).fill_null(False)
    return (
        df.with_columns(flag.alias("bot_flag"), past_med.alias("_pm"))
        .with_columns(
            pl.when(pl.col("bot_flag"))
            .then(pl.col("_pm").round().cast(pl.Int32))
            .otherwise(pl.col("views"))
            .alias("views_clean")
        )
        .drop("_pm")
    )
