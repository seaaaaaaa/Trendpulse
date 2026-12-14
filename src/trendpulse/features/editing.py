"""Editing-activity features from silver/edits (one row per edit), all backward-looking.

For day t (edits timestamped on day t count, like views on day t):
  edits_7, edits_28     non-bot edits in t-6..t / t-27..t
  editors_7, editors_28 unique non-bot editors in the same windows
  anon_share_28         share of those edits by anonymous/temporary accounts
  reverts_7             reverts made in t-6..t (edit wars / vandalism clean-up)
  bytes_abs_7           sum of |size change| in t-6..t
  edit_growth           log((edits_7 + 1) / (edits_28 / 4 + 1))
  days_since_edit       days since the last non-bot edit on or before t
  page_age_days         days since the page was created (creation is a past fact at t)
"""

from __future__ import annotations

import datetime as dt

import polars as pl

EDITING = [
    "edits_7",
    "edits_28",
    "editors_7",
    "editors_28",
    "anon_share_28",
    "reverts_7",
    "bytes_abs_7",
    "edit_growth",
    "days_since_edit",
    "page_age_days",
]


def _window_unique_editors(pairs: pl.DataFrame, days: int, start: dt.date, end: dt.date) -> pl.DataFrame:
    """Unique editors per (page_id, date) over the trailing `days` window: each editor-day
    covers dates d .. d+days-1, so expanding and counting distinct editors is exact."""
    expanded = pairs.with_columns(
        pl.date_ranges(pl.col("date"), pl.col("date") + pl.duration(days=days - 1), "1d").alias("cover")
    ).explode("cover")
    return (
        expanded.filter(pl.col("cover").is_between(start, end))
        .group_by("page_id", pl.col("cover").alias("date"))
        .agg(pl.col("editor").n_unique().alias(f"editors_{days}"))
    )


def page_created(edits: pl.DataFrame) -> pl.DataFrame:
    """Static per-page fact: creation date. Not leakage when used for dates after creation:
    on day t the creation date of an existing page can be looked up from the live page; edit
    rows dated after t are just where we happen to read it from."""
    return edits.group_by("page_id").agg(pl.col("page_created").min().dt.date().alias("_created"))


def editing_features(edits: pl.DataFrame, grid: pl.DataFrame, created: pl.DataFrame) -> pl.DataFrame:
    """edits: page_id, ts, editor, is_bot, is_anon, is_revert, bytes_diff.
    grid: page_id, date (dense, sorted). created: page_created(all edits).
    Returns grid + EDITING columns."""
    start, end = grid["date"].min(), grid["date"].max()
    human = edits.filter(~pl.col("is_bot")).with_columns(pl.col("ts").dt.date().alias("date"))
    daily = human.group_by("page_id", "date").agg(
        pl.len().alias("_e"),
        pl.col("is_anon").sum().alias("_anon"),
        pl.col("is_revert").sum().alias("_rev"),
        pl.col("bytes_diff").abs().sum().alias("_bytes"),
    )
    pairs = human.select("page_id", "date", "editor").unique()
    out = (
        grid.select("page_id", "date")
        .join(daily, on=["page_id", "date"], how="left")
        .with_columns(pl.col("_e", "_anon", "_rev", "_bytes").fill_null(0))
        .sort("page_id", "date")
    )
    roll = lambda c, n: pl.col(c).rolling_sum(n, min_samples=1).over("page_id")  # noqa: E731
    out = out.with_columns(
        roll("_e", 7).alias("edits_7"),
        roll("_e", 28).alias("edits_28"),
        roll("_rev", 7).alias("reverts_7"),
        roll("_bytes", 7).alias("bytes_abs_7"),
        pl.when(roll("_e", 28) > 0)  # undefined (null, not NaN) without edits in the window
        .then(roll("_anon", 28) / roll("_e", 28))
        .otherwise(None)
        .alias("anon_share_28"),
        pl.when(pl.col("_e") > 0).then(pl.col("date")).otherwise(None).forward_fill().over("page_id").alias("_last"),
    )
    for days in (7, 28):
        out = out.join(_window_unique_editors(pairs, days, start, end), on=["page_id", "date"], how="left")
    out = out.join(created, on="page_id", how="left").with_columns(
        pl.col("editors_7", "editors_28").fill_null(0),
        ((pl.col("edits_7") + 1) / (pl.col("edits_28") / 4 + 1)).log().alias("edit_growth"),
        (pl.col("date") - pl.col("_last")).dt.total_days().alias("days_since_edit"),
        pl.when(pl.col("_created") <= pl.col("date"))
        .then((pl.col("date") - pl.col("_created")).dt.total_days())
        .otherwise(None)
        .alias("page_age_days"),
    )
    return out.select("page_id", "date", *EDITING)
