"""Backtest harness: purge gap, no train/test overlap, fits never see test labels, metrics."""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score

from trendpulse.models.backtest import PURGE_DAYS, folds, split
from trendpulse.models.baselines import fad, risefall
from trendpulse.models.metrics import evaluate


def weekly_rows(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    mondays = pl.date_range(dt.date(2020, 4, 13), dt.date(2026, 11, 2), "1w", eager=True)
    n = len(mondays) * 40
    g7 = rng.normal(0, 0.3, n)
    change = 1.2 * g7 + rng.normal(0, 0.25, n)
    cls = np.where(change >= np.log(1.5), "RISE", np.where(change <= -np.log(1.5), "FALL", "STABLE"))
    return pl.DataFrame({
        "lang": rng.choice(["en", "ko"], n), "page_id": np.arange(n), "domain": rng.choice(["film", "tv"], n),
        "date": np.repeat(mondays.to_numpy(), 40), "growth_7": g7, "growth_28": g7 + rng.normal(0, 0.1, n),
        "ratio_avg7_avg28": g7 / 2, "ratio_avg7_base": rng.normal(0, 0.5, n), "change_7": change, "class_7": cls,
    })  # fmt: skip


@pytest.mark.parametrize("fold", folds(), ids=lambda f: str(f.test_year))
def test_purge_gap_keeps_labels_out_of_test_year(fold):
    train, test = split(weekly_rows(), fold, "class_7")
    assert train["date"].max() <= fold.test_start - dt.timedelta(days=PURGE_DAYS + 1)
    # the latest training label window (t+1 .. t+30) ends before the test year starts
    assert train["date"].max() + dt.timedelta(days=30) < fold.test_start
    assert test["date"].min() >= fold.test_start and test["date"].max() <= fold.test_end


def test_fitted_baselines_never_see_test_labels():
    df = weekly_rows()
    fold = folds()[2]
    train, test = split(df, fold, "class_7")
    rng = np.random.default_rng(1)
    shuffled = test.with_columns(
        pl.Series("class_7", rng.permutation(test["class_7"].to_numpy())),
        pl.Series("change_7", rng.permutation(test["change_7"].to_numpy())),
    )
    a = risefall(train.filter(lang="en"), test.filter(lang="en"), 7, "momentum_fitted")
    b = risefall(train.filter(lang="en"), shuffled.filter(lang="en"), 7, "momentum_fitted")
    assert np.allclose(a["score"].to_numpy(), b["score"].to_numpy())
    assert np.allclose(a["pred_change"].to_numpy(), b["pred_change"].to_numpy())


def test_momentum_fitted_beats_no_change_on_learnable_data():
    df = weekly_rows()
    train, test = split(df, folds()[1], "class_7")
    tr, te = train.filter(lang="en"), test.filter(lang="en")
    for model, expect in [("no_change", "low"), ("momentum_fitted", "high")]:
        p = risefall(tr, te, 7, model).with_columns((pl.col("class_7") == "RISE").alias("is_rise"))
        m = evaluate(p, "date", "score", "is_rise", ["lang"], prob="prob", n_boot=50)
        if expect == "low":
            assert m["pr_auc"] == pytest.approx(m["prevalence"], abs=1e-9)
        else:
            assert m["pr_auc"] > 2 * m["prevalence"] and m["pr_auc_lo"] <= m["pr_auc"] <= m["pr_auc_hi"]


def test_binned_pr_auc_matches_exact():
    rng = np.random.default_rng(3)
    n = 50_000
    y = rng.random(n) < 0.1
    score = y * 1.0 + rng.normal(0, 1, n)
    df = pl.DataFrame({"b": rng.integers(0, 50, n), "score": score, "y": y, "g": ["x"] * n})
    m = evaluate(df, "b", "score", "y", ["g"], n_boot=20)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, score), abs=0.005)


def test_precision_at_k_and_macro_f1():
    df = pl.DataFrame({
        "b": [1] * 12, "g": ["x"] * 12, "score": list(range(12)), "y": [False] * 2 + [True] * 10,
        "t": ["RISE", "FALL", "STABLE"] * 4, "p": ["RISE", "FALL", "STABLE"] * 4,
    })  # fmt: skip
    m = evaluate(df, "b", "score", "y", ["g"], k=10, y_class="t", pred_class="p", n_boot=5)
    assert m["precision_at_k"] == 1.0 and m["macro_f1"] == 1.0


def test_fad_base_rate_uses_training_rates_only():
    train = pl.DataFrame(
        {"lang": ["en"] * 4, "domain": ["tv", "tv", "film", "film"], "lasting": [True, False, False, False]}
    )
    test = pl.DataFrame({"lang": ["en", "en"], "domain": ["tv", "film"], "lasting": [True, True]})
    p = fad(train, test, "base_rate")
    assert p["prob"].to_list() == [0.5, 0.0]


def test_lgbm_fold_internals_respect_time():
    """Validation rows come after fit rows with a purge gap; encoder vocab comes from fit rows only."""
    from trendpulse.models.lgbm import VALID_DAYS, Encoder, split_fit_valid

    df = weekly_rows().with_columns(pl.Series("genre", ["g_old"] * 1000 + ["g_new"] * (len(weekly_rows()) - 1000)))
    fold = folds()[0]
    train, _ = split(df, fold, "class_7")
    fit, valid = split_fit_valid(train, fold)
    assert valid["date"].min() > fit["date"].max() + dt.timedelta(days=PURGE_DAYS)
    assert valid["date"].min() > fold.train_end - dt.timedelta(days=VALID_DAYS)
    enc = Encoder(["genre"]).fit(fit.head(500))
    coded = enc.transform(pl.DataFrame({"genre": ["g_old", "never_seen", None]}))
    assert coded["genre"].to_list() == [0, 1, -1]  # unseen -> "other" code, null -> -1


def test_lgbm_risefall_learns_and_ignores_test_labels():
    from trendpulse.models.lgbm import fit_risefall

    df = weekly_rows().with_columns(pl.lit("en").alias("lang"), pl.lit(None, pl.String).alias("genre"))
    fold = folds()[2]
    train, test = split(df, fold, "class_7")
    feats = ["growth_7", "growth_28", "ratio_avg7_avg28", "ratio_avg7_base", "genre"]
    model = fit_risefall(train, fold, 7, feats, ["genre"])
    a = model.predict(test, 7)
    shuffled = test.with_columns(pl.Series("class_7", np.random.default_rng(0).permutation(test["class_7"].to_numpy())))
    assert np.allclose(a["score"].to_numpy(), model.predict(shuffled, 7)["score"].to_numpy())
    m = evaluate(
        a.with_columns((pl.col("class_7") == "RISE").alias("is_rise")), "date", "score", "is_rise", ["lang"], n_boot=20
    )
    assert m["pr_auc"] > 2 * m["prevalence"]


def test_encoder_breaks_ties_by_value():
    import polars as pl

    from trendpulse.models.lgbm import TOP_K, Encoder

    vals = [f"Q{i}" for i in range(TOP_K + 10)]
    df = pl.DataFrame({"genre": vals[::-1] * 3})  # every value appears 3 times: all tied
    a = Encoder(["genre"]).fit(df).vocab["genre"]
    b = Encoder(["genre"]).fit(df.sample(fraction=1.0, shuffle=True, seed=1)).vocab["genre"]
    assert a == b == sorted(vals)[:TOP_K]
