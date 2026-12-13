"""Leakage tests: features (and the trend-open flag) for day t must not change when every
row after t is deleted."""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from trendpulse.config import Trending
from trendpulse.features.core import ATTENTION, CALENDAR, HISTORY, TOPLIST, episode_features, per_article_features
from trendpulse.labels.core import add_daily_state, dense_daily, episodes_for_article, open_flags

TR = Trending(
    rolling_days=7,
    baseline_days=90,
    ratio=3.0,
    min_avg_views={"en": 200},
    lasting_days=30,
    max_gap_days=2,
    observe_days=7,
)
START = dt.date(2023, 1, 1)
N_DAYS = 400


def synthetic_views(seed: int = 0, n_articles: int = 6) -> pl.DataFrame:
    """Noisy baselines with a few spikes and gaps, so trends, gaps and peaks all occur."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, n_articles + 1):
        base = rng.uniform(20, 120)
        v = rng.poisson(base, N_DAYS).astype(float)
        for _ in range(3):
            s = int(rng.integers(100, N_DAYS - 40))
            length = int(rng.integers(3, 40))
            v[s : s + length] *= rng.uniform(4, 15)
            if rng.random() < 0.5:  # a short dip inside the spike -> bridged gap
                v[s + length // 2 : s + length // 2 + 2] = base
        created = int(rng.integers(0, 60)) if pid % 3 == 0 else 0  # some articles start later
        v[:created] = 0
        for d in range(N_DAYS):
            if v[d] > 0:
                rows.append((pid, START + dt.timedelta(days=d), int(v[d])))
    return pl.DataFrame(rows, schema={"page_id": pl.Int64, "date": pl.Date, "views": pl.Int32}, orient="row")


def pipeline(views: pl.DataFrame, end: dt.date) -> pl.DataFrame:
    df = add_daily_state(dense_daily(views, START, end), 5, TR, 200)
    flags = []
    for (_pid,), g in df.group_by(["page_id"], maintain_order=True):
        a = g["avg7"].fill_null(0).to_numpy()
        b = g["base"].fill_null(np.inf).to_numpy()
        eps = episodes_for_article(a, b, g["hot"].to_numpy(), TR, 200)
        flags.append(open_flags(g.height, eps, TR.max_gap_days))
    df = df.with_columns(pl.Series("trending", np.concatenate(flags)))
    return per_article_features(df, "en")


FEATURES = ATTENTION + HISTORY + TOPLIST + CALENDAR


@pytest.mark.parametrize("cut_day", [120, 151, 200, 263, 330])
def test_no_future_leakage(cut_day):
    views = synthetic_views()
    end = START + dt.timedelta(days=N_DAYS - 1)
    cut = START + dt.timedelta(days=cut_day)
    full = pipeline(views, end).filter(pl.col("date") <= cut)
    truncated = pipeline(views.filter(pl.col("date") <= cut), cut)
    cols = ["page_id", "date", *FEATURES]
    assert_frame_equal(full.select(cols), truncated.select(cols), check_exact=False, rel_tol=1e-9)


def test_synthetic_data_actually_has_trends_and_gaps():
    """Guard: the leakage test is only meaningful if trends (incl. bridged gaps) occur."""
    df = pipeline(synthetic_views(), START + dt.timedelta(days=N_DAYS - 1))
    assert df["trending"].sum() > 20
    assert df.filter(pl.col("trending") & ~pl.col("hot")).height > 0  # open but quiet days exist


def test_open_flag_never_uses_future():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = 60
        hot = rng.random(n) < 0.35
        avg7 = np.where(hot, 5000.0, 50.0)
        base = np.full(n, 100.0)
        full = open_flags(n, episodes_for_article(avg7, base, hot, TR, 200), TR.max_gap_days)
        for t in range(n):
            part = open_flags(t + 1, episodes_for_article(avg7[: t + 1], base[: t + 1], hot[: t + 1], TR, 200), 2)
            assert part[t] == full[t], f"open flag at t={t} depends on the future"


def test_episode_features_only_use_first_week():
    views = synthetic_views(seed=3)
    end = START + dt.timedelta(days=N_DAYS - 1)
    daily = pipeline(views, end)
    episodes = pl.DataFrame(
        {"page_id": [1], "onset": [START + dt.timedelta(days=150)], "base_at_onset": [50.0]},
        schema={"page_id": pl.Int64, "onset": pl.Date, "base_at_onset": pl.Float64},
    )
    t = START + dt.timedelta(days=156)
    a = episode_features(daily, episodes, 7)
    b = episode_features(daily.filter(pl.col("date") <= t), episodes, 7)
    assert_frame_equal(a, b)
    assert a["t"][0] == t
