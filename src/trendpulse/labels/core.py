"""Daily state, trend episodes and rise/fall labels, exactly as written in DEFINITIONS.md.

Pure functions on Polars frames / numpy arrays so they are easy to unit-test; the
`build` module applies them to the full data in chunks of articles.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from trendpulse.config import Trending

RISE_FALL_THRESHOLD = math.log(1.5)


def dense_daily(views: pl.DataFrame, start: dt.date, end: dt.date) -> pl.DataFrame:
    """(page_id, date, views) with missing days filled with 0 for every article, start..end.
    Adds `first_seen` (first date with views >= 1)."""
    dates = pl.date_range(start, end, "1d", eager=True).alias("date")
    ids = views.select("page_id").unique()
    grid = ids.join(pl.DataFrame(dates), how="cross")
    out = (
        grid.join(views.select("page_id", "date", "views"), on=["page_id", "date"], how="left")
        .with_columns(pl.col("views").fill_null(0).cast(pl.Int32))
        .sort("page_id", "date")
    )
    first = views.filter(pl.col("views") > 0).group_by("page_id").agg(pl.col("date").min().alias("first_seen"))
    return out.join(first, on="page_id", how="left")


def add_daily_state(df: pl.DataFrame, min_median: float, cfg: Trending, min_avg: float) -> pl.DataFrame:
    """Rolling stats and the unfrozen trending condition. Input sorted by page_id, date.

    avg7(t)  = mean v(t-6..t)
    med28(t) = median v(t-27..t)                    -> eligibility
    base(t)  = median v(t-96..t-7), floored at 1    -> trending baseline (window excludes avg7 days)
    """
    w, b = cfg.rolling_days, cfg.baseline_days
    return df.with_columns(
        pl.col("views").rolling_mean(w).over("page_id").alias("avg7"),
        pl.col("views").rolling_median(28).over("page_id").alias("med28"),
        pl.col("views").rolling_median(b).shift(w).over("page_id").clip(lower_bound=1).alias("base"),
    ).with_columns(
        ((pl.col("date") >= pl.col("first_seen")) & (pl.col("med28") >= min_median)).fill_null(False).alias("eligible"),
        ((pl.col("avg7") >= cfg.ratio * pl.col("base")) & (pl.col("avg7") >= min_avg)).fill_null(False).alias("hot"),
    )


def episodes_for_article(
    avg7: np.ndarray, base: np.ndarray, hot: np.ndarray, cfg: Trending, min_avg: float
) -> list[tuple[int, int, bool, float]]:
    """Sequential episode detection for one article (arrays aligned by day).

    Returns (onset_idx, last_trending_idx, censored, frozen_base) per episode.
    - onset: first hot day after >= max_gap_days + 1 non-trending days
    - inside an episode the baseline is frozen at base[onset]
    - gaps of <= max_gap_days non-trending days are bridged
    - the episode ends at the last trending day before a gap longer than max_gap_days
    - an episode still open on the final day is censored
    """
    n = len(avg7)
    out: list[tuple[int, int, bool, float]] = []
    quiet = cfg.max_gap_days + 1  # days since last trending day; start "quiet enough"
    i = 0
    while i < n:
        if hot[i] and quiet > cfg.max_gap_days:
            onset, frozen, last, gap = i, float(base[i]), i, 0
            j = i + 1
            while j < n:
                if avg7[j] >= cfg.ratio * frozen and avg7[j] >= min_avg:
                    last, gap = j, 0
                else:
                    gap += 1
                    if gap > cfg.max_gap_days:
                        break
                j += 1
            censored = j >= n and gap <= cfg.max_gap_days
            out.append((onset, last, censored, frozen))
            quiet = j - last if not censored else 0
            i = j + 1
            continue
        quiet = 0 if hot[i] else quiet + 1
        i += 1
    return out


def open_flags(n: int, episodes: list[tuple[int, int, bool, float]], max_gap_days: int) -> np.ndarray:
    """Is a trend *open* on each day, as known on that day? Open from onset until
    last_trending_day + max_gap_days: within that window at most max_gap_days quiet days have
    passed, so nobody can know yet that it ended. (Marking only onset..last would leak: a
    bridged gap day is only known to be inside the trend once the trend resumes.)"""
    flags = np.zeros(n, dtype=bool)
    for onset, last, _censored, _base in episodes:
        flags[onset : min(n, last + max_gap_days + 1)] = True
    return flags


def label_lasting(duration: int, censored: bool, cfg: Trending) -> bool | None:
    """True = lasting, False = fad, None = unknown (censored before reaching lasting_days)."""
    if duration >= cfg.lasting_days:
        return True
    return None if censored else False


def rise_fall(change: float | None) -> str | None:
    if change is None or (isinstance(change, float) and math.isnan(change)):
        return None
    if change >= RISE_FALL_THRESHOLD:
        return "RISE"
    if change <= -RISE_FALL_THRESHOLD:
        return "FALL"
    return "STABLE"


def add_rise_fall_targets(df: pl.DataFrame, horizons: tuple[int, ...] = (7, 30)) -> pl.DataFrame:
    """change_h(t) = log((mean v(t+1..t+h) + 1) / (mean v(t-6..t) + 1)). Sorted by page_id, date.
    Null where the future window runs past the data."""
    out = df
    for h in horizons:
        fut = pl.col("views").shift(-h).rolling_mean(h).over("page_id")  # mean v(t+1..t+h) ... see test
        out = out.with_columns(((fut + 1) / (pl.col("avg7") + 1)).log().alias(f"change_{h}"))
    return out
