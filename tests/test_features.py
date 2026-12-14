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


def synthetic_edits(seed: int = 5) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, 5):
        for _ in range(300):
            d = START + dt.timedelta(days=int(rng.integers(0, N_DAYS)), hours=int(rng.integers(0, 24)))
            rows.append(
                (
                    pid,
                    d,
                    int(rng.integers(0, 15)),
                    bool(rng.random() < 0.1),
                    bool(rng.random() < 0.3),
                    bool(rng.random() < 0.05),
                    int(rng.integers(-500, 500)),
                    dt.datetime(2015, 1, pid),
                )
            )
    cols = ["page_id", "ts", "editor", "is_bot", "is_anon", "is_revert", "bytes_diff", "page_created"]
    return pl.DataFrame(rows, schema=cols, orient="row").with_columns(pl.col("ts").cast(pl.Datetime))


@pytest.mark.parametrize("cut_day", [30, 177, 350])
def test_editing_features_no_future_leakage(cut_day):
    from trendpulse.features.editing import EDITING, editing_features, page_created

    edits = synthetic_edits()
    created = page_created(edits)  # static fact, see page_created docstring
    end = START + dt.timedelta(days=N_DAYS - 1)
    cut = START + dt.timedelta(days=cut_day)
    grid = lambda last: pl.DataFrame({"page_id": [1, 2, 3, 4]}).join(  # noqa: E731
        pl.DataFrame({"date": pl.date_range(START, last, "1d", eager=True)}), how="cross"
    )
    full = editing_features(edits, grid(end), created).filter(pl.col("date") <= cut)
    trunc = editing_features(edits.filter(pl.col("ts").dt.date() <= cut), grid(cut), created)
    assert_frame_equal(full.sort("page_id", "date"), trunc.sort("page_id", "date"), check_exact=False, rel_tol=1e-9)
    assert full["editors_7"].max() > 1 and set(EDITING) <= set(full.columns)


def test_unique_editors_window_is_exact():
    from trendpulse.features.editing import editing_features, page_created

    ts = [dt.datetime(2023, 1, d, 12) for d in (1, 1, 3, 9)]
    edits = pl.DataFrame(
        {
            "page_id": [1] * 4,
            "ts": ts,
            "editor": [7, 7, 8, 7],
            "is_bot": [False] * 4,
            "is_anon": [False] * 4,
            "is_revert": [False] * 4,
            "bytes_diff": [10] * 4,
            "page_created": [dt.datetime(2022, 12, 1)] * 4,
        }
    )
    grid = pl.DataFrame(
        {"page_id": [1] * 10, "date": pl.date_range(dt.date(2023, 1, 1), dt.date(2023, 1, 10), "1d", eager=True)}
    )
    f = editing_features(edits, grid, page_created(edits))
    # window on day 8 = days 2..8 -> {8}; day 9 = days 3..9 -> {8, 7}; day 10 = days 4..10 -> {7}
    assert f["editors_7"].to_list() == [1, 1, 2, 2, 2, 2, 2, 1, 2, 1]
    assert f["edits_7"].to_list() == [2, 2, 3, 3, 3, 3, 3, 1, 2, 1]
    assert f["page_age_days"][0] == 31 and f["days_since_edit"][1] == 1
    late = editing_features(edits, grid.with_columns(pl.col("date") + pl.duration(days=60)), page_created(edits))
    assert late["anon_share_28"].null_count() == late.height and not late["anon_share_28"].is_nan().any()


@pytest.mark.parametrize("cut_day", [100, 200, 333])
def test_market_features_no_future_leakage(cut_day):
    from trendpulse.features.market import market_features

    rng = np.random.default_rng(11)
    days = pl.date_range(START, START + dt.timedelta(days=N_DAYS - 1), "1d", eager=True)
    totals = pl.concat(
        pl.DataFrame({"lang": lang, "date": days, "views": rng.gamma(5.0, scale, N_DAYS)})
        for lang, scale in [("en", 1000.0), ("ko", 10.0)]
    ).filter(pl.col("date") != START + dt.timedelta(days=50))  # a missing day counts as 0
    cut = START + dt.timedelta(days=cut_day)
    full = market_features(totals).filter(pl.col("date") <= cut).sort("lang", "date")
    trunc = market_features(totals.filter(pl.col("date") <= cut)).sort("lang", "date")
    assert_frame_equal(full, trunc)
    assert full["mkt_ratio_base"].drop_nulls().len() > 0
