"""Checkpoint 3 addendum: shared vs separate film / TV models, the blend, and the use cases
they serve (D29, D30).

Step 1 (slow, ~25 min): `predict_all()` trains, per fold, the shared model (film + TV together)
and the separate film-only and TV-only models on exactly the same training rows, and saves both
variants' predictions for the same test rows to data/gold/variants/<task>.parquet.

Step 2 (fast): `evaluate_all()` scores everything from those files:
  shared_vs_separate  per language x film/TV, ranked within film / TV
  use_cases           all_titles / top_films / top_tv (models/variants.py): shared, separate and
                      blend; the blend replaces a use case's model only if its paired PR-AUC gain
                      on the 2022-2023 test years has a 95% CI above zero, then checked on 2024-2026
  agreement           precision of top-10 picks that both models agree on vs picked by one only
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

import numpy as np
import polars as pl

from trendpulse import paths
from trendpulse.analysis.checkpoint3 import (
    CATEGORICAL,
    FAD_FEATURES,
    FINAL_DIR,
    IDS,
    LANGS,
    OUT,
    RF_FEATURES,
    load_risefall_fold,
    load_trends,
)
from trendpulse.models.backtest import folds, split
from trendpulse.models.lgbm import fit_fad, fit_risefall
from trendpulse.models.metrics import N_BOOT, compare, evaluate
from trendpulse.models.setup import in_use
from trendpulse.models.variants import USE_CASES, add_blend, agreement, view

log = logging.getLogger(__name__)
DOMAINS = ("film", "tv")
SELECT_YEARS = (2022, 2023)
CONFIRM_YEARS = (2024, 2025, 2026)
TASKS = ("rise_7", "rise_30", "lasting")
PRED_DIR = paths.GOLD / "variants"


# ---------------------------------------------------------------- step 1: predictions
def _wide(shared: list[pl.DataFrame], sep: list[pl.DataFrame], labels: list[str], outputs: list[str]) -> pl.DataFrame:
    s = pl.concat(shared).rename({c: f"{c}_shared" for c in outputs})
    p = pl.concat(sep).select(*IDS, *outputs).rename({c: f"{c}_separate" for c in outputs})
    out = s.join(p, on=IDS, how="inner").sort(IDS)
    assert out.height == s.height, "every test row needs both variants"
    return out.select(*IDS, "test_year", *labels, *[c for c in out.columns if c.endswith(("_shared", "_separate"))])


def predict_risefall(h: int) -> pl.DataFrame:
    """Both variants with the setup in use (models/setup.py). The shared model's predictions are
    reused from the main backtest (checkpoint3.run_risefall) when it has run with the same setup."""
    setup = in_use(f"rise_{h}")
    feats = setup.features(RF_FEATURES)
    shared, sep = [], []
    outputs = ["score", "prob", "pred_class", "pred_change"]
    labels = [f"class_{h}", f"change_{h}"]
    saved = FINAL_DIR / f"rise_{h}_final.parquet"
    tag = saved.with_suffix(".json")
    reuse = saved.exists() and tag.exists() and json.loads(tag.read_text()) == asdict(setup)
    if reuse:
        shared.append(pl.read_parquet(saved).select(*IDS, *labels, *outputs, "test_year"))
    for fold in folds():
        train, test = load_risefall_fold(fold, h, setup)
        year = pl.lit(fold.test_year).alias("test_year")
        if not reuse:
            model = fit_risefall(train, fold, h, feats, CATEGORICAL, **setup.fit_kwargs())
            shared.append(model.predict(test, h).select(*IDS, *labels, *outputs).with_columns(year))
        for dom in DOMAINS:
            m = fit_risefall(train.filter(pl.col("domain") == dom), fold, h, feats, CATEGORICAL, **setup.fit_kwargs())
            sep.append(m.predict(test.filter(pl.col("domain") == dom), h).select(*IDS, *outputs))
        del train, test
    return _wide(shared, sep, labels, outputs).with_columns((pl.col(f"class_{h}") == "RISE").alias("is_rise"))


def predict_fad() -> pl.DataFrame:
    setup = in_use("lasting")
    feats = setup.features(FAD_FEATURES)
    tr = load_trends(setup)
    shared, sep = [], []
    outputs = ["score", "prob"]
    for fold in folds():
        train, test = split(tr, fold, "lasting")
        year = pl.lit(fold.test_year).alias("test_year")
        model = fit_fad(train, fold, feats, CATEGORICAL, setup.params or None)
        shared.append(model.predict(test).select(*IDS, "lasting", *outputs).with_columns(year))
        for dom in DOMAINS:
            m = fit_fad(train.filter(pl.col("domain") == dom), fold, feats, CATEGORICAL, setup.params or None)
            sep.append(m.predict(test.filter(pl.col("domain") == dom)).select(*IDS, *outputs))
    return _wide(shared, sep, ["lasting"], outputs).with_columns(pl.col("date").dt.truncate("1mo").alias("month"))


def predict_all() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for task, make in (
        ("rise_7", lambda: predict_risefall(7)),
        ("rise_30", lambda: predict_risefall(30)),
        ("lasting", predict_fad),
    ):
        df = make()
        df.write_parquet(PRED_DIR / f"{task}.parquet")
        log.info("variants %s: %d test rows saved", task, df.height)


# ---------------------------------------------------------------- step 2: evaluation
def _kw(task: str, n_boot: int, full: bool) -> dict:
    """full=True adds class and change metrics (shared and separate only; the blend has no class)."""
    if task == "lasting":
        return dict(block="month", score="score", positive="lasting", rank_group=["lang"], prob="prob", n_boot=n_boot)
    h = int(task.split("_")[1])
    kw = dict(block="date", score="score", positive="is_rise", rank_group=["lang"], prob="prob", n_boot=n_boot)
    if full:
        kw |= dict(y_class=f"class_{h}", pred_class="pred_class", y_value=f"change_{h}", pred_value="pred_change")
    return kw


def _years(df: pl.DataFrame, years: tuple[int, ...]) -> pl.DataFrame:
    return df.filter(pl.col("test_year").is_in(years))


def _view_full(df: pl.DataFrame, variant: str) -> pl.DataFrame:
    v = view(df, variant)
    if "pred_class_shared" in df.columns:
        v = v.with_columns(
            pl.col(f"pred_class_{variant}").alias("pred_class"), pl.col(f"pred_change_{variant}").alias("pred_change")
        )
    return v


def _paired(a: pl.DataFrame, b: pl.DataFrame, kw: dict) -> dict[str, dict[str, float]]:
    return {
        "2022-2026": compare(a, b, **kw),
        "2022-2023 (choose)": compare(_years(a, SELECT_YEARS), _years(b, SELECT_YEARS), **kw),
        "2024-2026 (confirm)": compare(_years(a, CONFIRM_YEARS), _years(b, CONFIRM_YEARS), **kw),
    }


def shared_vs_separate(task: str, df: pl.DataFrame, n_boot: int) -> dict[str, pl.DataFrame]:
    kw = _kw(task, n_boot, full=True)
    metrics, diffs, choice = [], [], []
    for lang in LANGS:
        for dom in DOMAINS:
            sub = df.filter((pl.col("lang") == lang) & (pl.col("domain") == dom))
            if sub.height == 0:
                continue
            a, b = _view_full(sub, "separate"), _view_full(sub, "shared")
            key = {"task": task, "lang": lang, "domain": dom}
            metrics.append({**key, "model": "shared", **evaluate(b, **kw)})
            metrics.append({**key, "model": "separate", **evaluate(a, **kw)})
            res = _paired(a, b, kw)
            diffs += [{**key, "years": y, **r} for y, r in res.items()]
            sel, conf = res["2022-2023 (choose)"], res["2024-2026 (confirm)"]
            choice.append(
                {
                    **key,
                    "choice": "separate" if sel["pr_auc_lo"] > 0 else "shared",
                    "gain_2022_2023": sel["pr_auc"],
                    "gain_2022_2023_lo": sel["pr_auc_lo"],
                    "gain_2022_2023_hi": sel["pr_auc_hi"],
                    "gain_2024_2026": conf["pr_auc"],
                    "gain_2024_2026_lo": conf["pr_auc_lo"],
                    "gain_2024_2026_hi": conf["pr_auc_hi"],
                }
            )
    return {
        "domain_metrics": pl.DataFrame(metrics),
        "domain_diff": pl.DataFrame(diffs),
        "domain_choice": pl.DataFrame(choice),
    }


def use_cases(task: str, df: pl.DataFrame, n_boot: int) -> dict[str, pl.DataFrame]:
    kw = _kw(task, n_boot, full=False)
    df = add_blend(df)
    metrics, diffs, choice = [], [], []
    for uc in USE_CASES.values():
        for lang in LANGS:
            sub = uc.rows(df.filter(pl.col("lang") == lang))
            if sub.height == 0:
                continue
            key = {"task": task, "use_case": uc.name, "lang": lang}
            for v in ("shared", "separate", "blend"):
                metrics.append({**key, "variant": v, "default": v == uc.model, **evaluate(view(sub, v), **kw)})
            res = _paired(view(sub, "blend"), view(sub, uc.model), kw)
            diffs += [{**key, "vs": uc.model, "years": y, **r} for y, r in res.items()]
            sel, conf, full = res["2022-2023 (choose)"], res["2024-2026 (confirm)"], res["2022-2026"]
            choice.append(
                {
                    **key,
                    "default": uc.model,
                    "choice": "blend" if sel["pr_auc_lo"] > 0 else uc.model,
                    "blend_gain_2022_2023": sel["pr_auc"],
                    "blend_gain_2022_2023_lo": sel["pr_auc_lo"],
                    "blend_gain_2024_2026": conf["pr_auc"],
                    "blend_gain_2024_2026_lo": conf["pr_auc_lo"],
                    "blend_gain_2024_2026_hi": conf["pr_auc_hi"],
                    "blend_gain_p_at_10": full["precision_at_k"],
                    "blend_gain_p_at_10_lo": full["precision_at_k_lo"],
                    "blend_gain_p_at_10_hi": full["precision_at_k_hi"],
                }
            )
    return {
        "usecase_metrics": pl.DataFrame(metrics),
        "usecase_blend_diff": pl.DataFrame(diffs),
        "usecase_choice": pl.DataFrame(choice),
    }


def agreement_eval(task: str, df: pl.DataFrame, n_boot: int, seed: int = 0) -> pl.DataFrame:
    """Precision of the film / TV top-10 picks by badge, with a block-bootstrap 95% CI."""
    block = "month" if task == "lasting" else "date"
    positive = "lasting" if task == "lasting" else "is_rise"
    flagged = agreement(df, block).filter(pl.col("badge").is_not_null())
    counts = flagged.group_by(block, "lang", "domain", "badge").agg(
        pl.len().alias("n"), pl.col(positive).cast(pl.Int64).sum().alias("hits")
    )
    rng = np.random.default_rng(seed)
    rows = []
    for (lang, dom), g in counts.group_by("lang", "domain"):
        blocks = g[block].unique().sort()
        bidx = {b: i for i, b in enumerate(blocks.to_list())}
        w = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=n_boot).astype(float)
        for badge in ("both agree", "shared only", "separate only"):
            s = g.filter(pl.col("badge") == badge)
            n, hits = np.zeros(len(blocks)), np.zeros(len(blocks))
            for b, nn, hh in s.select(block, "n", "hits").iter_rows():
                n[bidx[b]], hits[bidx[b]] = nn, hh
            point = hits.sum() / n.sum() if n.sum() else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                boots = (w @ hits) / (w @ n)
            lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if n_boot else (np.nan, np.nan)
            rows.append(
                {
                    "task": task,
                    "lang": lang,
                    "domain": dom,
                    "badge": badge,
                    "picks": int(n.sum()),
                    "per_list": float(n.sum() / len(blocks)),
                    "precision": float(point),
                    "precision_lo": float(lo),
                    "precision_hi": float(hi),
                }
            )
    return pl.DataFrame(rows).sort("task", "lang", "domain", "badge")


def evaluate_all(n_boot: int = N_BOOT) -> dict[str, pl.DataFrame]:
    tables: dict[str, list[pl.DataFrame]] = {}
    for task in TASKS:
        df = pl.read_parquet(PRED_DIR / f"{task}.parquet")
        parts = {**shared_vs_separate(task, df, n_boot), **use_cases(task, df, n_boot)}
        parts["agreement"] = agreement_eval(task, df, n_boot)
        for name, t in parts.items():
            tables.setdefault(name, []).append(t)
        log.info("variants %s evaluated", task)
    out = OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    result = {name: pl.concat(ts, how="diagonal_relaxed") for name, ts in tables.items()}
    for name, t in result.items():
        t.write_csv(out / f"{name}.csv")
    return result


def run_all(n_boot: int = N_BOOT, retrain: bool = True) -> dict[str, pl.DataFrame]:
    if retrain or not all((PRED_DIR / f"{t}.parquet").exists() for t in TASKS):
        predict_all()
    return evaluate_all(n_boot)
