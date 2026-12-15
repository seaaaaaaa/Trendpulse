"""Checkpoint 3 (part 1): LightGBM backtest for rise/fall and fad vs lasting, compared with the
best Checkpoint 2 baselines on the same rows (paired block bootstrap), plus SHAP and calibration.
Writes reports/checkpoint3/tables/*.csv.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

import numpy as np
import polars as pl

from trendpulse import paths
from trendpulse.config import REPO_ROOT
from trendpulse.features.build import CATEGORICAL, FEATURES
from trendpulse.features.core import FAD
from trendpulse.features.extra import with_extra
from trendpulse.models.backtest import folds, split
from trendpulse.models.baselines import fad as fad_baseline
from trendpulse.models.baselines import risefall as risefall_baseline
from trendpulse.models.lgbm import fit_fad, fit_risefall, matrix, shap_values
from trendpulse.models.metrics import calibration_table, compare, evaluate
from trendpulse.models.setup import Setup, in_use

log = logging.getLogger(__name__)
OUT = REPO_ROOT / "reports" / "checkpoint3"
RF_FEATURES = [f for f in FEATURES if f != "dow"]  # every rise/fall row is a Monday: dow is constant
FAD_FEATURES = [*FEATURES, *FAD]
IDS = ["lang", "page_id", "domain", "date"]
SHAP_ROWS = 30_000
FINAL_DIR = paths.GOLD / "variants"  # test-year predictions of the model in use
LANGS = ("en", "ko", "th")


def _groups(df: pl.DataFrame):
    for lang in LANGS:
        for g in ("all", "film", "tv"):
            sub = df.filter(pl.col("lang") == lang)
            if g != "all":
                sub = sub.filter(pl.col("domain") == g)
            if sub.height:
                yield lang, g, sub


def errors(df: pl.DataFrame, actual: pl.Expr, predicted: pl.Expr, other: pl.Expr | None = None) -> pl.DataFrame:
    """False alarms vs misses by language x film/TV. other: for rise/fall, whether a false alarm
    actually FELL (rather than stayed stable)."""
    d = df.with_columns(
        actual.alias("_a"), predicted.alias("_p"), (other if other is not None else pl.lit(False)).alias("_o")
    )
    return (
        d.group_by("lang", "domain")
        .agg(
            pl.len().alias("rows"),
            pl.col("_a").sum().alias("actual_pos"),
            pl.col("_p").sum().alias("predicted_pos"),
            (pl.col("_a") & pl.col("_p")).sum().alias("hits"),
            (~pl.col("_a") & pl.col("_p")).sum().alias("false_alarms"),
            (pl.col("_a") & ~pl.col("_p")).sum().alias("misses"),
            (~pl.col("_a") & pl.col("_p") & pl.col("_o")).sum().alias("false_alarms_that_fell"),
        )
        .with_columns(
            (pl.col("false_alarms") / pl.col("predicted_pos")).alias("false_alarm_share"),
            (pl.col("misses") / pl.col("actual_pos")).alias("miss_rate"),
            (pl.col("false_alarms_that_fell") / pl.col("false_alarms")).alias("false_alarms_fell_share"),
        )
        .sort("lang", "domain")
    )


def load_risefall_fold(fold, h: int, setup: Setup | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Training rows (English sampled by article to setup.en_rows) and test rows, with the
    setup's extra feature groups joined on."""
    s = setup or Setup()
    target = f"class_{h}"
    lf = with_extra(
        pl.scan_parquet(paths.GOLD / "features" / "risefall.parquet")
        .select(*dict.fromkeys([*IDS, *RF_FEATURES, f"change_{h}", target]))
        .filter(pl.col(target).is_not_null()),
        s.groups,
    )
    tr = lf.filter(pl.col("date") <= fold.train_end)
    n_en = tr.filter(pl.col("lang") == "en").select(pl.len()).collect().item()
    keep = int(10_000 * min(1.0, s.en_rows / max(n_en, 1)))
    train = tr.filter((pl.col("lang") != "en") | (pl.col("page_id").hash(42) % 10_000 < keep)).collect()
    test = lf.filter(pl.col("date").is_between(fold.test_start, fold.test_end)).collect()
    # a fixed row order: joins don't keep it, and bagging samples rows by position
    return train.sort(IDS), test.sort(IDS)


def load_trends(setup: Setup | None = None) -> pl.DataFrame:
    """Film and TV trend rows (fad vs lasting), with the setup's extra feature groups."""
    lf = pl.scan_parquet(paths.GOLD / "features" / "trends.parquet").filter(pl.col("domain").is_in(["film", "tv"]))
    return with_extra(lf, (setup or Setup()).groups).collect().sort(IDS)


def _shap_table(
    model, test: pl.DataFrame, features: list[str], n_class: int, cls: int, task: str, booster=None
) -> pl.DataFrame:
    """booster: the model whose score is explained (default model.clf)."""
    booster = booster or model.clf
    rows = []
    for lang in LANGS:
        sub = test.filter(pl.col("lang") == lang)
        if sub.height == 0:
            continue
        sub = sub.sample(min(SHAP_ROWS, sub.height), seed=0)
        x = matrix(model.encoder.transform(sub), features)
        sv = shap_values(booster, x, n_class=n_class, cls=cls)
        for j, f in enumerate(features):
            col = x[:, j]
            ok = ~np.isnan(col)
            direction = (
                float(np.corrcoef(col[ok], sv[ok, j])[0, 1]) if ok.sum() > 10 and np.std(col[ok]) > 0 else np.nan
            )
            rows.append(
                {
                    "task": task,
                    "lang": lang,
                    "feature": f,
                    "mean_abs_shap": float(np.abs(sv[:, j]).mean()),
                    "direction": direction,
                }
            )
    return pl.DataFrame(rows)


def run_risefall(h: int, n_boot: int) -> dict[str, pl.DataFrame]:
    setup = in_use(f"rise_{h}")
    feats = setup.features(RF_FEATURES)
    log.info("rise_%d setup: %s", h, setup)
    preds, base, shap = [], [], []
    for fold in folds():
        train, test = load_risefall_fold(fold, h, setup)
        model = fit_risefall(train, fold, h, feats, CATEGORICAL, **setup.fit_kwargs())
        keep = [*IDS, f"class_{h}", f"change_{h}", "log_avg7"]
        preds.append(
            model.predict(test, h)
            .select(*keep, "score", "prob", "prob_raw", "pred_class", "pred_change")
            .with_columns(pl.lit(fold.test_year).alias("test_year"))
        )
        for lang in LANGS:
            tr_l, te_l = train.filter(pl.col("lang") == lang), test.filter(pl.col("lang") == lang)
            b = risefall_baseline(tr_l, te_l, h, "momentum_fitted")
            base.append(
                b.select(*keep, "score", "prob", "pred_class", "pred_change").with_columns(
                    pl.lit(fold.test_year).alias("test_year")
                )
            )
        if fold.test_year == folds()[-1].test_year:
            if model.rise:  # explain the score model that ranks the watch-list
                shap.append(_shap_table(model, test, feats, 1, 0, f"rise_{h}", model.rise[0]))
            else:
                shap.append(_shap_table(model, test, feats, 3, 2, f"rise_{h}"))
        del train, test
    p = pl.concat(preds).with_columns((pl.col(f"class_{h}") == "RISE").alias("is_rise")).sort(IDS)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    p.write_parquet(FINAL_DIR / f"rise_{h}_final.parquet")  # reused by the film/TV variants (domain_split)
    (FINAL_DIR / f"rise_{h}_final.json").write_text(json.dumps(asdict(setup)))  # which setup made them
    b = pl.concat(base).with_columns((pl.col(f"class_{h}") == "RISE").alias("is_rise")).sort(IDS)
    kw = dict(
        block="date",
        score="score",
        positive="is_rise",
        rank_group=["lang"],
        y_class=f"class_{h}",
        pred_class="pred_class",
        y_value=f"change_{h}",
        pred_value="pred_change",
        n_boot=n_boot,
    )
    metrics, diffs, yearly, calib, tiers = [], [], [], [], []
    for lang, g, sub in _groups(p):
        bsub = b.filter((pl.col("lang") == lang) & ((pl.col("domain") == g) if g != "all" else pl.lit(True)))
        metrics.append(
            {"horizon": h, "model": "lightgbm", "lang": lang, "group": g, **evaluate(sub, prob="prob", **kw)}
        )
        raw = evaluate(sub, prob="prob_raw", **{**kw, "n_boot": 0})
        metrics[-1]["ece_uncalibrated"] = raw["ece"]
        diffs.append({"horizon": h, "vs": "momentum_fitted", "lang": lang, "group": g, **compare(sub, bsub, **kw)})
        if g == "all":
            for y in sorted(sub["test_year"].unique().to_list()):
                m = evaluate(sub.filter(pl.col("test_year") == y), prob="prob", **{**kw, "n_boot": 0})
                yearly.append({"horizon": h, "lang": lang, "test_year": y, **m})
            calib.append(
                calibration_table(sub, "prob", "is_rise").with_columns(
                    horizon=pl.lit(h), lang=pl.lit(lang), kind=pl.lit("calibrated")
                )
            )
            calib.append(
                calibration_table(sub, "prob_raw", "is_rise").with_columns(
                    horizon=pl.lit(h), lang=pl.lit(lang), kind=pl.lit("raw")
                )
            )
            q = sub.with_columns(
                pl.col("log_avg7").qcut(4, labels=["Q1 (least viewed)", "Q2", "Q3", "Q4 (most viewed)"]).alias("tier")
            )
            for tier in ["Q1 (least viewed)", "Q2", "Q3", "Q4 (most viewed)"]:
                t = q.filter(pl.col("tier") == tier)
                tiers.append(
                    {"horizon": h, "lang": lang, "tier": tier, **evaluate(t, prob="prob", **{**kw, "n_boot": 200})}
                )
    err = errors(p, pl.col("is_rise"), pl.col("pred_class") == "RISE", pl.col(f"class_{h}") == "FALL")
    log.info("rise/fall h=%d done: %d test rows", h, p.height)
    return {
        "metrics": pl.DataFrame(metrics),
        "vs_baseline": pl.DataFrame(diffs),
        "by_year": pl.DataFrame(yearly),
        "calibration": pl.concat(calib),
        "by_traffic": pl.DataFrame(tiers),
        "shap": pl.concat(shap),
        "errors": err.with_columns(horizon=pl.lit(h)),
    }


def run_fad(n_boot: int) -> dict[str, pl.DataFrame]:
    setup = in_use("lasting")
    feats = setup.features(FAD_FEATURES)
    tr = load_trends(setup)
    preds, bases, shap = [], {"momentum": [], "decay_curve": []}, []
    for fold in folds():
        train, test = split(tr, fold, "lasting")
        model = fit_fad(train, fold, feats, CATEGORICAL, setup.params or None)
        keep = [*IDS, "onset", "lasting", "duration", "censored", "trending"]
        preds.append(
            model.predict(test)
            .select(*keep, "score", "prob", "prob_raw")
            .with_columns(pl.lit(fold.test_year).alias("test_year"))
        )
        for name in bases:
            bases[name].append(
                fad_baseline(train, test, name)
                .select(*keep, "score", "prob")
                .with_columns(pl.lit(fold.test_year).alias("test_year"))
            )
        shap.append(_shap_table(model, test, feats, 1, 0, "lasting").with_columns(test_year=pl.lit(fold.test_year)))
    month = pl.col("date").dt.truncate("1mo").alias("month")
    p = pl.concat(preds).with_columns(month).sort(IDS)
    kw = dict(block="month", score="score", positive="lasting", rank_group=["lang"], n_boot=n_boot)
    metrics, diffs, calib = [], [], []
    for lang, g, sub in _groups(p):
        metrics.append({"model": "lightgbm", "lang": lang, "group": g, **evaluate(sub, prob="prob", **kw)})
        metrics[-1]["ece_uncalibrated"] = evaluate(sub, prob="prob_raw", **{**kw, "n_boot": 0})["ece"]
        for name, parts in bases.items():
            bsub = pl.concat(parts).with_columns(month).sort(IDS).filter(pl.col("lang") == lang)
            if g != "all":
                bsub = bsub.filter(pl.col("domain") == g)
            diffs.append({"vs": name, "lang": lang, "group": g, **compare(sub, bsub, **kw)})
        if g == "all":
            calib.append(
                calibration_table(sub, "prob", "lasting").with_columns(lang=pl.lit(lang), kind=pl.lit("calibrated"))
            )
    # harder subset: trends still open at t (the ones that already ended are easy fads for every model)
    decay = pl.concat(bases["decay_curve"]).select(*IDS, pl.col("score").alias("score_base"))
    both = p.join(decay, on=IDS)
    open_rows = []
    for lang in LANGS:
        for subset, d in (("all", both), ("open at day 7", both.filter(pl.col("trending")))):
            s = d.filter(pl.col("lang") == lang)
            a, c = evaluate(s, **kw), evaluate(s, **{**kw, "score": "score_base"})
            row = {"lang": lang, "subset": subset, "n": s.height, "share_lasting": a["prevalence"]}
            row |= {"lgbm": a["pr_auc"], "lgbm_lo": a["pr_auc_lo"], "lgbm_hi": a["pr_auc_hi"]}
            open_rows.append(row | {"decay": c["pr_auc"], "decay_lo": c["pr_auc_lo"], "decay_hi": c["pr_auc_hi"]})
    shap_all = pl.concat(shap).group_by("task", "lang", "feature").agg(pl.col("mean_abs_shap", "direction").mean())
    log.info("fad done: %d test trends", p.height)
    return {
        "metrics": pl.DataFrame(metrics),
        "vs_baseline": pl.DataFrame(diffs),
        "calibration": pl.concat(calib),
        "shap": shap_all,
        "errors": errors(p, pl.col("lasting"), pl.col("prob") >= 0.5),
        "open_subset": pl.DataFrame(open_rows),
        "predictions": p.select(*IDS, "onset", "test_year", "lasting", "duration", "censored", "score", "prob"),
    }


def run_all(n_boot: int = 1000) -> dict[str, pl.DataFrame]:
    out = OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pl.DataFrame] = {}
    for h in (7, 30):
        for name, df in run_risefall(h, n_boot).items():
            tables[f"risefall_{name}"] = (
                pl.concat([tables[f"risefall_{name}"], df], how="diagonal_relaxed")
                if f"risefall_{name}" in tables
                else df
            )
    for name, df in run_fad(n_boot).items():
        tables[f"fad_{name}"] = df
    for name, df in tables.items():
        if name == "fad_predictions":
            df.write_parquet(paths.GOLD / "fad_predictions.parquet")  # used by the survival consistency check
        else:
            df.write_csv(out / f"{name}.csv")
    return tables
