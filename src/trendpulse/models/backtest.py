"""Yearly rolling-origin backtest with a purge gap (DEFINITIONS.md §6, D15, D16).

Fold for test year Y:
  train  rows with  first_valid <= t <= Dec 31 (Y-1) - PURGE_DAYS   (expanding window)
  test   rows with  Jan 1 Y <= t <= Dec 31 Y  and a known label
Every label looks at most 30 days past t (rise/fall: t+1..t+30; fad vs lasting: up to onset+31
= t+25), so with a 30-day purge no training label reads a view from the test year.
Test years start in 2022: 2020-2021 are training-only and were used for the frozen thresholds.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl

TEST_YEARS = (2022, 2023, 2024, 2025, 2026)
PURGE_DAYS = 30


@dataclass(frozen=True)
class Fold:
    test_year: int

    @property
    def train_end(self) -> dt.date:
        return dt.date(self.test_year - 1, 12, 31) - dt.timedelta(days=PURGE_DAYS)

    @property
    def test_start(self) -> dt.date:
        return dt.date(self.test_year, 1, 1)

    @property
    def test_end(self) -> dt.date:
        return dt.date(self.test_year, 12, 31)


def folds(years: tuple[int, ...] = TEST_YEARS) -> list[Fold]:
    return [Fold(y) for y in years]


def split(df: pl.DataFrame, fold: Fold, target: str, t_col: str = "date") -> tuple[pl.DataFrame, pl.DataFrame]:
    """Train/test rows for one fold; rows without a known target are dropped from both."""
    known = df.filter(pl.col(target).is_not_null())
    train = known.filter(pl.col(t_col) <= fold.train_end)
    test = known.filter(pl.col(t_col).is_between(fold.test_start, fold.test_end))
    return train, test


def iter_folds(df: pl.DataFrame, target: str, t_col: str = "date") -> Iterator[tuple[Fold, pl.DataFrame, pl.DataFrame]]:
    for fold in folds():
        train, test = split(df, fold, target, t_col)
        if test.height:
            yield fold, train, test
