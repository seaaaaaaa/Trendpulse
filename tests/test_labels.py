import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from trendpulse.config import Trending
from trendpulse.labels.core import (
    add_daily_state,
    add_rise_fall_targets,
    dense_daily,
    episodes_for_article,
    label_lasting,
    rise_fall,
)

TR = Trending(
    rolling_days=7,
    baseline_days=90,
    ratio=3.0,
    min_avg_views={"en": 1000},
    lasting_days=30,
    max_gap_days=2,
    observe_days=7,
)


def run(hot_pattern: str, frozen_base: float = 100.0):
    """'.'= not trending, 'H' = trending (avg7 well above 3x base)."""
    hot = np.array([c == "H" for c in hot_pattern])
    avg7 = np.where(hot, 5000.0, 50.0)
    base = np.full(len(hot), frozen_base)
    return episodes_for_article(avg7, base, hot, TR, 1000)


def test_single_episode():
    assert run("....HHHH....") == [(4, 7, False, 100.0)]


def test_gap_of_two_is_bridged_three_ends():
    assert run("..HH..HH....") == [(2, 7, False, 100.0)]
    assert run("..HH...HH...") == [(2, 3, False, 100.0), (7, 8, False, 100.0)]


def test_episode_open_at_end_is_censored():
    assert run("....HHHH") == [(4, 7, True, 100.0)]
    assert run("....HHH.") == [(4, 6, True, 100.0)]  # gap of 1 at the end: still running
    assert run("....HH...") == [(4, 5, False, 100.0)]  # gap of 3: ended


def test_baseline_frozen_at_onset():
    # unfrozen baseline rises during the trend; with freezing the trend keeps going
    n = 20
    avg7 = np.full(n, 50.0)
    avg7[5:15] = 2000.0
    base = np.full(n, 100.0)
    base[8:] = 1000.0  # a rising (unfrozen) baseline would end the trend at day 8
    hot = (avg7 >= 3 * base) & (avg7 >= 1000)
    assert episodes_for_article(avg7, base, hot, TR, 1000) == [(5, 14, False, 100.0)]


def test_lasting_label():
    assert label_lasting(30, False, TR) is True
    assert label_lasting(29, False, TR) is False
    assert label_lasting(12, True, TR) is None  # censored before 30 days: unknown
    assert label_lasting(40, True, TR) is True


def test_rise_fall_classes():
    t = math.log(1.5)
    assert rise_fall(t) == "RISE"
    assert rise_fall(-t) == "FALL"
    assert rise_fall(0.1) == "STABLE"
    assert rise_fall(None) is None


def _series(views: list[int]) -> pl.DataFrame:
    start = dt.date(2024, 1, 1)
    days = [start + dt.timedelta(days=i) for i in range(len(views))]
    return pl.DataFrame({"page_id": [1] * len(views), "date": days, "views": views})


def test_dense_fills_zeros_and_first_seen():
    v = pl.DataFrame({"page_id": [1, 1], "date": [dt.date(2024, 1, 3), dt.date(2024, 1, 5)], "views": [4, 6]})
    d = dense_daily(v, dt.date(2024, 1, 1), dt.date(2024, 1, 6))
    assert d["views"].to_list() == [0, 0, 4, 0, 6, 0]
    assert d["first_seen"].unique().to_list() == [dt.date(2024, 1, 3)]


def test_rise_fall_target_uses_next_h_days_and_last_7():
    views = [10] * 20 + [100] * 7 + [10] * 10
    df = add_daily_state(dense_daily(_series(views), dt.date(2024, 1, 1), dt.date(2024, 2, 6)), 1, TR, 1000)
    df = add_rise_fall_targets(df, horizons=(7,))
    t = 19  # last day of the flat stretch; the next 7 days are all 100
    assert df["change_7"][t] == pytest.approx(math.log((100 + 1) / (10 + 1)))
    assert df["change_7"][len(views) - 1] is None  # future runs past the data


def test_eligibility_needs_existence_and_median():
    views = [0] * 40 + [30] * 40
    end = dt.date(2024, 1, 1) + dt.timedelta(days=len(views) - 1)
    df = add_daily_state(dense_daily(_series(views), dt.date(2024, 1, 1), end), 20, TR, 1000)
    elig = df["eligible"].to_list()
    assert not any(elig[:40])  # did not exist yet
    # 14 of 28 days at 30 -> median (0+30)/2 = 15 < 20; 15 of 28 -> median 30
    assert elig[40 + 13] is False and elig[40 + 14] is True
    assert not any(elig[:27])  # no full 28-day window yet: never eligible


def test_bot_flag_is_causal_and_targets_desktop_spikes():
    from trendpulse.clean.bots import flag_bot_days

    n = 60
    views = [100] * n
    desktop = [30] * n  # usually mobile-heavy
    views[40], desktop[40] = 5000, 4900  # desktop-only spike -> flagged
    views[50], desktop[50] = 5000, 1500  # genuine (mobile-heavy) spike -> kept
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    df = pl.DataFrame({"page_id": [1] * n, "date": days, "views": views, "desktop": desktop})
    out = flag_bot_days(df, min_views=1000)
    assert out["bot_flag"].to_list().count(True) == 1 and out["bot_flag"][40]
    assert out["views_clean"][40] == 100 and out["views_clean"][50] == 5000
    cut = flag_bot_days(df.head(41), min_views=1000)  # same answer without the future
    assert cut["bot_flag"][40] and cut["views_clean"][40] == 100
