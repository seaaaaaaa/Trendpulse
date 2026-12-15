"""LightGBM models for Checkpoint 3, trained per backtest fold.

Inside each fold (nothing below ever sees a test-year row):
  fit / valid split   valid = the last VALID_DAYS of the training window; fit rows end PURGE_DAYS
                      before valid starts, so no fit label reads a validation-period view
  category encoding   top-K values per categorical column, counted on fit rows only
  early stopping      on the valid rows
  calibration         isotonic regression of P(RISE) / P(lasting), fitted on the valid rows
  class weights       rise/fall class = argmax of p * w, w chosen on valid rows for macro-F1
Hyperparameters: PARAMS by default; the improvement experiment (D31) passes others chosen on the
fold-2022 validation window only, never on a test year (D16).
binary_score: rank by a separate RISE-vs-rest binary model instead of the multiclass P(RISE).
ranker: rank by a LambdaRank model trained on each Monday x language's top 10 (D32).
seeds: average this many score models with different random seeds (D32).
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score

from trendpulse.models.backtest import PURGE_DAYS, Fold

log = logging.getLogger(__name__)

PARAMS = {
    "learning_rate": 0.08,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 14,
    "seed": 0,
}
MAX_ROUNDS = 1500
EARLY_STOP = 50
VALID_DAYS = 182
TOP_K = 30
CLASS_ORDER = ("FALL", "STABLE", "RISE")


@dataclass
class Encoder:
    """Categorical columns -> integer codes; values outside the fit rows' top K -> K; null -> -1."""

    columns: list[str]
    vocab: dict[str, list[str]] = field(default_factory=dict)

    def fit(self, df: pl.DataFrame) -> Encoder:
        for c in self.columns:
            counts = df[c].drop_nulls().value_counts()
            # ties broken by value, so the vocabulary is the same on every run
            top = counts.sort(["count", c], descending=[True, False]).head(TOP_K)[c].to_list()
            self.vocab[c] = top
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        for c in self.columns:
            mapping = {v: i for i, v in enumerate(self.vocab[c])}
            exprs.append(
                pl.when(pl.col(c).is_null())
                .then(-1)
                .otherwise(pl.col(c).replace_strict(mapping, default=len(mapping), return_dtype=pl.Int32))
                .alias(c)
            )
        return df.with_columns(exprs)


def matrix(df: pl.DataFrame, features: list[str]) -> np.ndarray:
    return df.select([pl.col(c).cast(pl.Float32) for c in features]).to_numpy()


def split_fit_valid(train: pl.DataFrame, fold: Fold, t_col: str = "date") -> tuple[pl.DataFrame, pl.DataFrame]:
    import datetime as dt

    valid_start = fold.train_end - dt.timedelta(days=VALID_DAYS)
    fit = train.filter(pl.col(t_col) <= valid_start - dt.timedelta(days=PURGE_DAYS))
    valid = train.filter(pl.col(t_col) > valid_start)
    return fit, valid


def _train(params: dict, x_fit, y_fit, x_val, y_val, cat_idx: list[int], g_fit=None, g_val=None) -> lgb.Booster:
    dfit = lgb.Dataset(x_fit, y_fit, group=g_fit, categorical_feature=cat_idx, free_raw_data=True)
    dval = lgb.Dataset(x_val, y_val, group=g_val, categorical_feature=cat_idx, reference=dfit)
    return lgb.train(
        {**PARAMS, **params},
        dfit,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )


MAX_QUERY_ROWS = 5000


def query_groups(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row order and group sizes for a ranking objective. One query = one prediction date x
    language, split at random (by page hash) into pieces of at most MAX_QUERY_ROWS rows, because
    LightGBM's ranking objectives need small queries."""
    q = (
        df.select("date", "lang", "page_id")
        .with_row_index("_i")
        .with_columns(((pl.len().over("date", "lang") + MAX_QUERY_ROWS - 1) // MAX_QUERY_ROWS).alias("_k"))
        .with_columns((pl.col("page_id").hash(7) % pl.col("_k").cast(pl.UInt64)).alias("_sub"))
        .sort("date", "lang", "_sub", "_i")
    )
    sizes = q.group_by("date", "lang", "_sub", maintain_order=True).len()["len"].to_numpy()
    return q["_i"].to_numpy(), sizes


def score_models(fit, valid, x_fit, x_val, y_fit, y_val, cat_idx, params, kind: str, seeds: int) -> list[lgb.Booster]:
    """RISE-vs-rest score models (binary or LambdaRank), one per seed."""
    out = []
    for s in range(seeds):
        p = {**params, "seed": s, "bagging_seed": s + 1, "feature_fraction_seed": s + 2}
        yf, yv = np.asarray(y_fit).astype(int), np.asarray(y_val).astype(int)
        if kind == "binary":
            out.append(
                _train({**p, "objective": "binary", "metric": "average_precision"}, x_fit, yf, x_val, yv, cat_idx)
            )
            continue
        of, gf = query_groups(fit)
        ov, gv = query_groups(valid)
        rank = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "lambdarank_truncation_level": 30}
        out.append(_train({**p, **rank}, x_fit[of], yf[of], x_val[ov], yv[ov], cat_idx, gf, gv))
    return out


def raw_score(rise: list[lgb.Booster] | None, x: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """The ranking score: multiclass P(RISE), or the mean of the separate score models."""
    if not rise:
        return proba[:, 2]
    return np.mean([b.predict(x, num_iteration=b.best_iteration) for b in rise], axis=0)


@dataclass
class RiseFallModel:
    features: list[str]
    encoder: Encoder
    clf: lgb.Booster
    reg: lgb.Booster
    calib: IsotonicRegression
    weights: np.ndarray
    rise: list[lgb.Booster] | None = None  # separate score models (binary or ranker), averaged

    def raw_score(self, x: np.ndarray, proba: np.ndarray) -> np.ndarray:
        return raw_score(self.rise, x, proba)

    def predict(self, df: pl.DataFrame, h: int) -> pl.DataFrame:
        x = matrix(self.encoder.transform(df), self.features)
        proba = self.clf.predict(x, num_iteration=self.clf.best_iteration)
        raw = self.raw_score(x, proba)
        pred = np.array(CLASS_ORDER)[(proba * self.weights).argmax(axis=1)]
        return df.with_columns(
            pl.Series("score", raw),  # rank by the raw score (isotonic steps create ties)
            pl.Series("prob", self.calib.predict(raw)),  # calibrated probability for Brier / ECE
            pl.Series("prob_raw", raw),
            pl.Series("pred_class", pred),
            pl.Series("pred_change", self.reg.predict(x, num_iteration=self.reg.best_iteration)),
        )


def _class_weights(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    grid = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
    best, best_w = -1.0, np.ones(3)
    for wf, wr in itertools.product(grid, grid):
        w = np.array([wf, 1.0, wr])
        f1 = f1_score(y, (proba * w).argmax(axis=1), average="macro")
        if f1 > best:
            best, best_w = f1, w
    return best_w


def fit_risefall(
    train: pl.DataFrame,
    fold: Fold,
    h: int,
    features: list[str],
    categorical: list[str],
    params: dict | None = None,
    binary_score: bool = False,
    ranker: bool = False,
    seeds: int = 1,
) -> RiseFallModel:
    fit, valid = split_fit_valid(train, fold)
    enc = Encoder(categorical).fit(fit)
    fit_e, val_e = enc.transform(fit), enc.transform(valid)
    x_fit, x_val = matrix(fit_e, features), matrix(val_e, features)
    cls = {c: i for i, c in enumerate(CLASS_ORDER)}
    y_fit = fit[f"class_{h}"].replace_strict(cls, return_dtype=pl.Int32).to_numpy()
    y_val = valid[f"class_{h}"].replace_strict(cls, return_dtype=pl.Int32).to_numpy()
    cat_idx = [features.index(c) for c in categorical]
    params = params or {}
    clf = _train(
        {**params, "objective": "multiclass", "num_class": 3, "metric": "multi_logloss"},
        x_fit,
        y_fit,
        x_val,
        y_val,
        cat_idx,
    )
    rise = None
    if binary_score or ranker:
        kind = "lambdarank" if ranker else "binary"
        rise = score_models(fit, valid, x_fit, x_val, y_fit == 2, y_val == 2, cat_idx, params, kind, seeds)
    reg = _train(
        {**params, "objective": "regression_l1", "metric": "l1"},
        x_fit,
        fit[f"change_{h}"].to_numpy(),
        x_val,
        valid[f"change_{h}"].to_numpy(),
        cat_idx,
    )
    p_val = clf.predict(x_val, num_iteration=clf.best_iteration)
    raw_val = raw_score(rise, x_val, p_val)
    calib = IsotonicRegression(out_of_bounds="clip").fit(raw_val, (y_val == 2).astype(float))
    weights = _class_weights(p_val, y_val)
    log.info(
        "fold %d h=%d: fit %d / valid %d rows; trees clf %d, reg %d; class weights %s",
        fold.test_year,
        h,
        len(fit),
        len(valid),
        clf.best_iteration,
        reg.best_iteration,
        weights,
    )
    return RiseFallModel(features, enc, clf, reg, calib, weights, rise)


@dataclass
class FadModel:
    features: list[str]
    encoder: Encoder
    clf: lgb.Booster
    calib: IsotonicRegression

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        x = matrix(self.encoder.transform(df), self.features)
        raw = self.clf.predict(x, num_iteration=self.clf.best_iteration)
        p = self.calib.predict(raw)
        # rank by the raw score (isotonic steps create ties); calibrated probability for Brier / ECE
        return df.with_columns(pl.Series("score", raw), pl.Series("prob", p), pl.Series("prob_raw", raw))


FAD_PARAMS = {"num_leaves": 31, "min_data_in_leaf": 50, "learning_rate": 0.03}


def fit_fad(
    train: pl.DataFrame, fold: Fold, features: list[str], categorical: list[str], params: dict | None = None
) -> FadModel:
    fit, valid = split_fit_valid(train, fold)
    enc = Encoder(categorical).fit(fit)
    x_fit, x_val = matrix(enc.transform(fit), features), matrix(enc.transform(valid), features)
    y_fit, y_val = fit["lasting"].cast(pl.Int32).to_numpy(), valid["lasting"].cast(pl.Int32).to_numpy()
    cat_idx = [features.index(c) for c in categorical]
    clf = _train(
        {**FAD_PARAMS, **(params or {}), "objective": "binary", "metric": "average_precision"},
        x_fit,
        y_fit,
        x_val,
        y_val,
        cat_idx,
    )
    raw_val = clf.predict(x_val, num_iteration=clf.best_iteration)
    calib = IsotonicRegression(out_of_bounds="clip").fit(raw_val, y_val.astype(float))
    log.info(
        "fad fold %d: fit %d / valid %d trends; %d trees", fold.test_year, len(fit), len(valid), clf.best_iteration
    )
    return FadModel(features, enc, clf, calib)


def shap_values(booster: lgb.Booster, x: np.ndarray, n_class: int = 1, cls: int = 0) -> np.ndarray:
    """TreeSHAP contributions from LightGBM itself (pred_contrib). Returns (n, n_features) for
    class `cls` (multiclass) or the single output (binary); the bias column is dropped."""
    contrib = booster.predict(x, num_iteration=booster.best_iteration, pred_contrib=True)
    width = x.shape[1] + 1
    block = contrib[:, cls * width : (cls + 1) * width] if n_class > 1 else contrib
    return block[:, :-1]
