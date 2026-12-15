"""Extra features (D31): known at t, and the seasonal feature mirrors last year's label."""

import datetime as dt

import numpy as np
import polars as pl

from trendpulse.features.extra import LAG, chunk_features


def _daily(views: np.ndarray, start=dt.date(2020, 1, 1), page_id: int = 1) -> tuple[pl.DataFrame, pl.DataFrame]:
    n = len(views)
    dates = [start + dt.timedelta(days=i) for i in range(n)]
    v = pl.Series(views.astype(np.int32))
    d = pl.DataFrame({"page_id": page_id, "date": dates, "views": v}).with_columns(
        pl.col("views").rolling_mean(7, min_samples=1).alias("avg7"),
        pl.col("views").rolling_median(28, min_samples=1).alias("base"),
        pl.lit(False).alias("trending"),
    )
    acc = pl.DataFrame({"page_id": page_id, "date": dates, "mobile": (v * 0.7).cast(pl.Int32), "total": v})
    return d, acc


def test_extra_features_use_no_data_after_t():
    rng = np.random.default_rng(0)
    views = rng.poisson(100, 900)
    t_idx = 800
    a = chunk_features(*_daily(views))
    changed = views.copy()
    changed[t_idx + 1 :] *= 20  # a huge future spike
    b = chunk_features(*_daily(changed))
    cols = [c for c in a.columns if c not in ("page_id", "date")]
    ra, rb = a.row(t_idx, named=True), b.row(t_idx, named=True)
    for c in cols:
        assert ra[c] == rb[c], c


def test_seasonal_feature_is_last_years_change():
    rng = np.random.default_rng(1)
    views = rng.poisson(50, 900).astype(float)
    d, acc = _daily(views)
    f = chunk_features(d, acc)
    t = 820
    s = t - LAG
    fut = views[s + 1 : s + 8].mean()
    avg7 = views[s - 6 : s + 1].mean()
    assert np.isclose(f["ly_change_7"][t], np.log((fut + 1) / (avg7 + 1)))
    assert np.isclose(f["mobile_share_7"][t], 0.7, atol=0.02)


def test_weekly_rhythm_finds_a_planted_cycle():
    rng = np.random.default_rng(2)
    n = 400
    day = np.arange(n)
    views = rng.poisson(100 + 300 * (day % 7 == 3), n)  # a weekly "episode" peak on days 3, 10, 17, ...
    f = chunk_features(*_daily(views))
    t = 380  # 380 % 7 == 2: the next peak is tomorrow
    assert f["wk_days_to_peak"][t] == 1
    assert f["wk_amp"][t] > 1.0
    assert f["wk_autocorr"][t] > 0.8
    flat = chunk_features(*_daily(rng.poisson(100, n)))
    assert flat["wk_amp"][t] < 0.3
