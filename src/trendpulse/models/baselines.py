"""Baselines for Checkpoint 2. Each returns, for test rows: a score (higher = more likely the
positive class), and where it can, a probability, a predicted class and a predicted value.
Anything fitted is fitted on the fold's training rows only, per language.

Rise/fall (horizon h):
  no_change        change_h = 0, class STABLE; P(RISE) = training base rate (constant score)
  momentum         last week's change continues: change_h = growth_7; RISE score = growth_7
  momentum_fitted  multinomial logistic + linear regression on the article's own momentum
                   (growth_7, growth_28, ratio_avg7_avg28, ratio_avg7_base)

Fad vs lasting (at t = onset + 6):
  base_rate        P(lasting) = training rate for the same language and film/TV
  momentum         still growing at day 7? score = ep_growth_since_onset
  decay_curve      logistic regression on how far the trend has decayed from its peak by day 7
                   (ep_now_vs_peak, ep_days_since_peak, ep_peak_vs_base, ep_hot_days)
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trendpulse.models.metrics import CLASSES

RISE_LOG = math.log(1.5)
MOMENTUM_X = ["growth_7", "growth_28", "ratio_avg7_avg28", "ratio_avg7_base"]
DECAY_X = ["ep_now_vs_peak", "ep_days_since_peak", "ep_peak_vs_base", "ep_hot_days"]
MAX_FIT_ROWS = 500_000


def _classify(change: pl.Expr) -> pl.Expr:
    return (
        pl.when(change >= RISE_LOG)
        .then(pl.lit("RISE"))
        .when(change <= -RISE_LOG)
        .then(pl.lit("FALL"))
        .otherwise(pl.lit("STABLE"))
    )


def _sample(df: pl.DataFrame, n: int, seed: int = 0) -> pl.DataFrame:
    return df.sample(n, seed=seed) if df.height > n else df


def risefall(train: pl.DataFrame, test: pl.DataFrame, h: int, model: str) -> pl.DataFrame:
    """Predictions for one language and fold: columns score, prob, pred_class, pred_change."""
    y_cls, y_val = f"class_{h}", f"change_{h}"
    if model == "no_change":
        rate = float((train[y_cls] == "RISE").mean())  # type: ignore[arg-type]
        return test.with_columns(
            pl.lit(0.0).alias("score"),
            pl.lit(rate).alias("prob"),
            pl.lit("STABLE").alias("pred_class"),
            pl.lit(0.0).alias("pred_change"),
        )
    if model == "momentum":
        g = pl.col("growth_7").fill_null(0.0)
        return test.with_columns(
            g.alias("score"),
            pl.lit(None, pl.Float64).alias("prob"),
            _classify(g).alias("pred_class"),
            g.alias("pred_change"),
        )
    if model == "momentum_fitted":
        fit = _sample(train.drop_nulls(MOMENTUM_X), MAX_FIT_ROWS)
        x_fit = fit.select(MOMENTUM_X).to_numpy()
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        clf.fit(x_fit, fit[y_cls].to_numpy())
        reg = make_pipeline(StandardScaler(), LinearRegression()).fit(x_fit, fit[y_val].to_numpy())
        x = test.select([pl.col(c).fill_null(0.0) for c in MOMENTUM_X]).to_numpy()
        proba = clf.predict_proba(x)
        classes = list(clf.classes_)
        p_rise = proba[:, classes.index("RISE")]
        pred = np.array(classes)[proba.argmax(axis=1)]
        return test.with_columns(
            pl.Series("score", p_rise),
            pl.Series("prob", p_rise),
            pl.Series("pred_class", pred),
            pl.Series("pred_change", reg.predict(x)),
        )
    raise ValueError(model)


def fad(train: pl.DataFrame, test: pl.DataFrame, model: str) -> pl.DataFrame:
    """Predictions for fad vs lasting (all languages at once; fits are per language)."""
    y = pl.col("lasting").cast(pl.Float64)
    if model == "base_rate":
        rates = train.group_by("lang", "domain").agg(y.mean().alias("prob"))
        overall = train.group_by("lang").agg(y.mean().alias("_lang_rate"))
        out = test.join(rates, on=["lang", "domain"], how="left").join(overall, on="lang", how="left")
        out = out.with_columns(pl.col("prob").fill_null(pl.col("_lang_rate"))).drop("_lang_rate")
        return out.with_columns(pl.col("prob").alias("score"))
    if model == "momentum":
        return test.with_columns(
            pl.col("ep_growth_since_onset").fill_null(0.0).alias("score"), pl.lit(None, pl.Float64).alias("prob")
        )
    if model == "decay_curve":
        parts = []
        for lang in test["lang"].unique().to_list():
            tr = train.filter(pl.col("lang") == lang).drop_nulls(DECAY_X)
            te = test.filter(pl.col("lang") == lang)
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            clf.fit(tr.select(DECAY_X).to_numpy(), tr["lasting"].cast(pl.Int64).to_numpy())
            p = clf.predict_proba(te.select([pl.col(c).fill_null(0.0) for c in DECAY_X]).to_numpy())[:, 1]
            parts.append(te.with_columns(pl.Series("score", p), pl.Series("prob", p)))
        return pl.concat(parts)
    raise ValueError(model)


RISEFALL_MODELS = ("no_change", "momentum", "momentum_fitted")
FAD_MODELS = ("base_rate", "momentum", "decay_curve")
__all__ = ["CLASSES", "FAD_MODELS", "RISEFALL_MODELS", "fad", "risefall"]
