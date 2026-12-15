"""Model-improvement experiment (D31): new features, more English rows, a binary rise score,
and hyperparameters.

Rules (fixed before running):
  1. Screening uses only the 2022 fold's validation window (Jun-Nov 2021, before every test
     year). Metric: valid PR-AUC per language, averaged over en / ko / th, and for rise/fall also
     over the 7- and 30-day horizons.
       A  feature groups (features/extra.py): a group is kept if adding it alone raises the metric
       B  rise score: multiclass P(RISE) vs a separate binary RISE-vs-rest model
       C  English training rows: 1.5M vs 4M per fold
       D  hyperparameters: 12 random configurations (seed 0) plus the current one; best metric wins
  2. The resulting model is then backtested once on 2022-2026 against the current model on the
     same rows (paired bootstrap). It replaces the current model for a task if its PR-AUC gain has
     a 95% CI above zero in at least 2 of 3 languages and below zero in none.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict

import numpy as np
import polars as pl

from trendpulse import paths
from trendpulse.analysis.checkpoint3 import CATEGORICAL, FAD_FEATURES, IDS, LANGS, OUT, RF_FEATURES
from trendpulse.features import extra
from trendpulse.models.backtest import folds, split
from trendpulse.models.lgbm import (
    CLASS_ORDER,
    FAD_PARAMS,
    PARAMS,
    Encoder,
    _train,
    fit_fad,
    fit_risefall,
    matrix,
    raw_score,
    score_models,
    split_fit_valid,
)
from trendpulse.models.metrics import N_BOOT, compare, evaluate
from trendpulse.models.setup import Setup

log = logging.getLogger(__name__)
EN_ROWS = (1_500_000, 4_000_000)  # the first is the original setup (D25)
N_CONFIGS = 12
SPACE = {
    "learning_rate": [0.03, 0.05, 0.08],
    "num_leaves": [31, 63, 127, 255],
    "min_data_in_leaf": [50, 200, 800],
    "feature_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
    "max_bin": [255, 511],
}
TABLES = OUT / "tables"
CHOICE = TABLES / "improve_choice.json"
ORIGINAL = paths.GOLD / "variants" / "original"  # the D25 model's predictions (domain_split, before D31)


# ---------------------------------------------------------------- data
def _with_extra(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.join(pl.scan_parquet(extra.OUT), on=extra.KEYS, how="left")


def load_risefall(h: int, train_end, en_rows: int, test=None) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    target = f"class_{h}"
    all_extra = [c for cols in extra.GROUPS.values() for c in cols]
    lf = _with_extra(
        pl.scan_parquet(paths.GOLD / "features" / "risefall.parquet")
        .select(*dict.fromkeys([*IDS, *RF_FEATURES, f"change_{h}", target]))
        .filter(pl.col(target).is_not_null())
    ).select(*dict.fromkeys([*IDS, *RF_FEATURES, *all_extra, f"change_{h}", target]))
    tr = lf.filter(pl.col("date") <= train_end)
    n_en = tr.filter(pl.col("lang") == "en").select(pl.len()).collect().item()
    keep = int(10_000 * min(1.0, en_rows / max(n_en, 1)))
    train = tr.filter((pl.col("lang") != "en") | (pl.col("page_id").hash(42) % 10_000 < keep)).collect()
    te = lf.filter(pl.col("date").is_between(*test)).collect().sort(IDS) if test else None
    return train.sort(IDS), te


def load_trends() -> pl.DataFrame:
    tr = pl.scan_parquet(paths.GOLD / "features" / "trends.parquet").filter(pl.col("domain").is_in(["film", "tv"]))
    return _with_extra(tr).collect().sort(IDS)


# ---------------------------------------------------------------- screening (fold 2022 validation only)
def _valid_metrics(valid: pl.DataFrame, score: np.ndarray, positive: str, block: str) -> dict[str, float]:
    v = valid.with_columns(pl.Series("score", score))
    out = {}
    for lang in LANGS:
        r = evaluate(
            v.filter(pl.col("lang") == lang),
            block=block,
            score="score",
            positive=positive,
            rank_group=["lang"],
            n_boot=0,
        )
        out[f"pr_auc_{lang}"], out[f"p10_{lang}"] = r["pr_auc"], r["precision_at_k"]
    out["pr_auc_mean"] = float(np.mean([out[f"pr_auc_{lg}"] for lg in LANGS]))
    return out


def screen_risefall(train: pl.DataFrame, h: int, s: Setup, fold) -> dict[str, float]:
    fit, valid = split_fit_valid(train, fold)
    feats = s.features(RF_FEATURES)
    enc = Encoder(CATEGORICAL).fit(fit)
    x_fit, x_val = matrix(enc.transform(fit), feats), matrix(enc.transform(valid), feats)
    cls = {c: i for i, c in enumerate(CLASS_ORDER)}
    y_fit = fit[f"class_{h}"].replace_strict(cls, return_dtype=pl.Int32).to_numpy()
    y_val = valid[f"class_{h}"].replace_strict(cls, return_dtype=pl.Int32).to_numpy()
    cat_idx = [feats.index(c) for c in CATEGORICAL]
    if s.binary_score or s.ranker:
        kind = "lambdarank" if s.ranker else "binary"
        ms = score_models(fit, valid, x_fit, x_val, y_fit == 2, y_val == 2, cat_idx, s.params, kind, s.seeds)
        m, score = ms[0], raw_score(ms, x_val, None)
    else:
        m = _train(
            {**s.params, "objective": "multiclass", "num_class": 3, "metric": "multi_logloss"},
            x_fit,
            y_fit,
            x_val,
            y_val,
            cat_idx,
        )
        score = m.predict(x_val, num_iteration=m.best_iteration)[:, 2]
    valid = valid.with_columns((pl.col(f"class_{h}") == "RISE").alias("is_rise"))
    return {**_valid_metrics(valid, score, "is_rise", "date"), "trees": m.best_iteration}


def screen_fad(trends: pl.DataFrame, s: Setup, fold) -> dict[str, float]:
    train, _ = split(trends, fold, "lasting")
    fit, valid = split_fit_valid(train, fold)
    feats = s.features(FAD_FEATURES)
    enc = Encoder(CATEGORICAL).fit(fit)
    x_fit, x_val = matrix(enc.transform(fit), feats), matrix(enc.transform(valid), feats)
    y_fit, y_val = fit["lasting"].cast(pl.Int32).to_numpy(), valid["lasting"].cast(pl.Int32).to_numpy()
    m = _train(
        {**FAD_PARAMS, **s.params, "objective": "binary", "metric": "average_precision"},
        x_fit,
        y_fit,
        x_val,
        y_val,
        [feats.index(c) for c in CATEGORICAL],
    )
    valid = valid.with_columns(pl.col("date").dt.truncate("1mo").alias("month"))
    return {
        **_valid_metrics(valid, m.predict(x_val, num_iteration=m.best_iteration), "lasting", "month"),
        "trees": m.best_iteration,
    }


def _configs(base: dict) -> list[dict]:
    rng = random.Random(0)
    out = [dict(base)]
    while len(out) < N_CONFIGS + 1:
        c = {k: rng.choice(v) for k, v in SPACE.items()}
        if c not in out:
            out.append(c)
    return out


def screen() -> dict[str, Setup]:
    fold = folds()[0]
    rows: list[dict] = []

    def rec(task: str, stage: str, name: str, s: Setup, r: dict) -> float:
        rows.append({"task": task, "stage": stage, "candidate": name, **r, "setup": json.dumps(asdict(s))})
        log.info("screen %-8s %s %-26s mean PR-AUC %.4f", task, stage, name, r["pr_auc_mean"])
        return r["pr_auc_mean"]

    def pick_groups(score) -> tuple[list[str], float]:
        """Stage A: keep each group that helps on its own, then score the kept set together."""
        base = score("current", [])
        alone = {g: score(f"+{g}", [g]) for g in extra.GROUPS}
        kept = [g for g, m in alone.items() if m > base]
        if not kept:
            return [], base
        return kept, (alone[kept[0]] if len(kept) == 1 else score("+" + "+".join(kept), kept))

    # ---- rise / fall: both horizons share one setup; metric = mean over horizons and languages
    data = {h: load_risefall(h, fold.train_end, EN_ROWS[0])[0] for h in (7, 30)}

    def rf(stage: str, name: str, s: Setup, d: dict) -> float:
        return float(np.mean([rec(f"rise_{h}", stage, name, s, screen_risefall(d[h], h, s, fold)) for h in (7, 30)]))

    kept, m = pick_groups(lambda name, g: rf("A", name, Setup(groups=g), data))
    s = Setup(groups=kept)
    if (b := rf("B", "binary rise score", Setup(kept, True), data)) > m:
        s, m = Setup(kept, True), b
    big = {h: load_risefall(h, fold.train_end, EN_ROWS[1])[0] for h in (7, 30)}
    if (b := rf("C", "English 4M rows", Setup(s.groups, s.binary_score, EN_ROWS[1]), big)) > m:
        s, m = Setup(s.groups, s.binary_score, EN_ROWS[1]), b
    chosen = big if s.en_rows == EN_ROWS[1] else data
    big = data = None  # free memory
    best_p: dict = {}
    for i, c in enumerate(_configs({k: PARAMS[k] for k in SPACE if k in PARAMS} | {"max_bin": 255})[1:], 1):
        if (b := rf("D", f"params #{i}", Setup(s.groups, s.binary_score, s.en_rows, c), chosen)) > m:
            m, best_p = b, c
    rise_setup = Setup(s.groups, s.binary_score, s.en_rows, best_p)
    chosen = None

    # ---- fad / lasting
    trends = load_trends()

    def fad(stage: str, name: str, s: Setup) -> float:
        return rec("lasting", stage, name, s, screen_fad(trends, s, fold))

    fkept, fm = pick_groups(lambda name, g: fad("A", name, Setup(groups=g)))
    fbest: dict = {}
    fbase = {**{k: PARAMS[k] for k in SPACE if k in PARAMS}, **FAD_PARAMS, "max_bin": 255}
    for i, c in enumerate(_configs(fbase)[1:], 1):
        if (b := fad("D", f"params #{i}", Setup(fkept, params=c))) > fm:
            fm, fbest = b, c
    fad_setup = Setup(fkept, params=fbest)

    TABLES.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(TABLES / "improve_screen.csv")
    choice = {"risefall": asdict(rise_setup), "lasting": asdict(fad_setup)}
    CHOICE.write_text(json.dumps(choice, indent=2))
    return {"risefall": rise_setup, "lasting": fad_setup}


# ---------------------------------------------------------------- final backtest vs the current model
def _setups() -> dict[str, Setup]:
    c = json.loads(CHOICE.read_text())
    return {k: Setup(**v) for k, v in c.items()}


def backtest(n_boot: int = N_BOOT) -> dict[str, pl.DataFrame]:
    """Improved model on 2022-2026, compared with the current model's saved predictions
    (data/gold/variants/<task>.parquet, column score_shared) on the same rows."""
    setups = _setups()
    preds = {}
    s = setups["risefall"]
    for h in (7, 30):
        parts = []
        for fold in folds():
            train, test = load_risefall(h, fold.train_end, s.en_rows, (fold.test_start, fold.test_end))
            model = fit_risefall(
                train,
                fold,
                h,
                s.features(RF_FEATURES),
                CATEGORICAL,
                s.params or None,
                s.binary_score,
                s.ranker,
                s.seeds,
            )
            parts.append(model.predict(test, h).select(*IDS, "score", "prob", "pred_class", "pred_change"))
            del train, test
        preds[f"rise_{h}"] = pl.concat(parts)
    s = setups["lasting"]
    trends, parts = load_trends(), []
    for fold in folds():
        train, test = split(trends, fold, "lasting")
        model = fit_fad(train, fold, s.features(FAD_FEATURES), CATEGORICAL, s.params or None)
        parts.append(model.predict(test).select(*IDS, "score", "prob"))
    preds["lasting"] = pl.concat(parts)
    for task, p in preds.items():
        p.write_parquet(paths.GOLD / "variants" / f"{task}_improved.parquet")
    return evaluate_all(n_boot)


def evaluate_all(n_boot: int = N_BOOT) -> dict[str, pl.DataFrame]:
    metrics, diffs, choice = [], [], []
    for task in ("rise_7", "rise_30", "lasting"):
        cur = pl.read_parquet(ORIGINAL / f"{task}.parquet")
        new = pl.read_parquet(paths.GOLD / "variants" / f"{task}_improved.parquet").select(
            *IDS, pl.col("score").alias("score_new"), pl.col("prob").alias("prob_new")
        )
        df = cur.join(new, on=IDS, how="inner")
        assert df.height == cur.height, "improved predictions must cover the same rows"
        lasting = task == "lasting"
        kw = dict(
            block="month" if lasting else "date",
            score="score",
            positive="lasting" if lasting else "is_rise",
            rank_group=["lang"],
            prob="prob",
            n_boot=n_boot,
        )
        a_all = df.with_columns(pl.col("score_new").alias("score"), pl.col("prob_new").alias("prob"))
        b_all = df.with_columns(pl.col("score_shared").alias("score"), pl.col("prob_shared").alias("prob"))
        wins = losses = 0
        for lang in LANGS:
            a, b = a_all.filter(pl.col("lang") == lang), b_all.filter(pl.col("lang") == lang)
            metrics += [
                {"task": task, "lang": lang, "model": "current", **evaluate(b, **kw)},
                {"task": task, "lang": lang, "model": "improved", **evaluate(a, **kw)},
            ]
            d = compare(a, b, **kw)
            diffs.append({"task": task, "lang": lang, "years": "2022-2026", **d})
            for y in sorted(df["test_year"].unique()):
                dy = compare(
                    a.filter(pl.col("test_year") == y), b.filter(pl.col("test_year") == y), **{**kw, "n_boot": 0}
                )
                diffs.append({"task": task, "lang": lang, "years": str(y), **dy})
            wins += d["pr_auc_lo"] > 0
            losses += d["pr_auc_hi"] < 0
        choice.append(
            {"task": task, "langs_better": wins, "langs_worse": losses, "adopt": bool(wins >= 2 and losses == 0)}
        )
    out = {
        "improve_metrics": pl.DataFrame(metrics),
        "improve_diff": pl.DataFrame(diffs, infer_schema_length=None),
        "improve_adopt": pl.DataFrame(choice),
    }
    for name, t in out.items():
        t.write_csv(TABLES / f"{name}.csv")
    return out


# ================================================================ round 2 (D32)
# Base: the round-1 rise/fall setup (D31) and the current fad model. Rules fixed before running:
#   screening on the same 2021 window: +rhythm, +local_release (kept if each helps alone; together
#   only if the pair beats the best single), then a LambdaRank score model, then 3 seeds.
#   Final: one more 2022-2026 backtest against round 1 (rise) / the current model (lasting). This is
#   the second look at the test years, so the rule is stricter: a 95% CI above zero in all 3 languages.
CHOICE2 = TABLES / "improve2_choice.json"
SEEDS = 3


def screen2() -> dict[str, Setup]:
    fold = folds()[0]
    rows: list[dict] = []
    r1 = _setups()["risefall"]

    def rec(task: str, stage: str, name: str, s: Setup, r: dict) -> float:
        rows.append({"task": task, "stage": stage, "candidate": name, **r, "setup": json.dumps(asdict(s))})
        log.info("screen2 %-8s %s %-24s mean PR-AUC %.4f", task, stage, name, r["pr_auc_mean"])
        return r["pr_auc_mean"]

    def pick(score, base_groups: list[str]) -> tuple[list[str], float]:
        base = score("round 1" if base_groups else "current", base_groups)
        alone = {g: score(f"+{g}", [*base_groups, g]) for g in ("rhythm", "local_release")}
        kept = [g for g, m in alone.items() if m > base]
        if len(kept) == 2:
            both = score("+rhythm+local_release", base_groups + kept)
            if both > max(alone.values()):
                return base_groups + kept, both
            kept = [max(alone, key=alone.get)]
        return (base_groups + kept, alone[kept[0]]) if kept else (base_groups, base)

    data = {h: load_risefall(h, fold.train_end, r1.en_rows)[0] for h in (7, 30)}

    def rf(stage: str, name: str, s: Setup) -> float:
        return float(np.mean([rec(f"rise_{h}", stage, name, s, screen_risefall(data[h], h, s, fold)) for h in (7, 30)]))

    def with_groups(g: list[str]) -> Setup:
        return Setup(g, r1.binary_score, r1.en_rows, r1.params)

    groups, m = pick(lambda name, g: rf("A", name, with_groups(g)), list(r1.groups))
    s = with_groups(groups)
    rank = Setup(s.groups, False, s.en_rows, s.params, ranker=True)
    if (b := rf("B", "LambdaRank score", rank)) > m:
        s, m = rank, b
    seeded = Setup(s.groups, s.binary_score, s.en_rows, s.params, s.ranker, SEEDS)
    if (b := rf("C", f"{SEEDS} seeds averaged", seeded)) > m:
        s, m = seeded, b
    rise = s
    data = None

    trends = load_trends()
    fgroups, _ = pick(
        lambda name, g: rec("lasting", "A", name, Setup(groups=g), screen_fad(trends, Setup(groups=g), fold)), []
    )
    pl.DataFrame(rows).write_csv(TABLES / "improve2_screen.csv")
    choice = {"risefall": asdict(rise), "lasting": asdict(Setup(groups=fgroups))}
    CHOICE2.write_text(json.dumps(choice, indent=2))
    return {"risefall": rise, "lasting": Setup(groups=fgroups)}


def backtest2(n_boot: int = N_BOOT) -> pl.DataFrame:
    c2 = {k: Setup(**v) for k, v in json.loads(CHOICE2.read_text()).items()}
    r1 = _setups()["risefall"]
    out = {}
    if c2["risefall"] != r1:
        s = c2["risefall"]
        for h in (7, 30):
            parts = []
            for fold in folds():
                train, test = load_risefall(h, fold.train_end, s.en_rows, (fold.test_start, fold.test_end))
                model = fit_risefall(
                    train,
                    fold,
                    h,
                    s.features(RF_FEATURES),
                    CATEGORICAL,
                    s.params or None,
                    s.binary_score,
                    s.ranker,
                    s.seeds,
                )
                parts.append(model.predict(test, h).select(*IDS, "score", "prob", "pred_class", "pred_change"))
                del train, test
            pl.concat(parts).write_parquet(paths.GOLD / "variants" / f"rise_{h}_improved2.parquet")
            out[f"rise_{h}"] = f"rise_{h}_improved"
    if c2["lasting"].groups:
        s, trends, parts = c2["lasting"], load_trends(), []
        for fold in folds():
            train, test = split(trends, fold, "lasting")
            parts.append(
                fit_fad(train, fold, s.features(FAD_FEATURES), CATEGORICAL).predict(test).select(*IDS, "score", "prob")
            )
        pl.concat(parts).write_parquet(paths.GOLD / "variants" / "lasting_improved2.parquet")
        out["lasting"] = None  # compared with the current fad model
    return evaluate2(out, n_boot)


def evaluate2(against: dict[str, str | None], n_boot: int = N_BOOT) -> pl.DataFrame:
    metrics, diffs, choice = [], [], []
    for task, ref in against.items():
        cur = pl.read_parquet(ORIGINAL / f"{task}.parquet")
        new = pl.read_parquet(paths.GOLD / "variants" / f"{task}_improved2.parquet").select(
            *IDS, pl.col("score").alias("score_new"), pl.col("prob").alias("prob_new")
        )
        if ref:
            r = pl.read_parquet(paths.GOLD / "variants" / f"{ref}.parquet").select(
                *IDS, pl.col("score").alias("score_ref"), pl.col("prob").alias("prob_ref")
            )
        else:
            r = cur.select(*IDS, pl.col("score_shared").alias("score_ref"), pl.col("prob_shared").alias("prob_ref"))
        df = (
            cur.select(
                *IDS,
                "test_year",
                "lasting" if task == "lasting" else "is_rise",
                *(["month"] if task == "lasting" else []),
            )
            .join(new, on=IDS)
            .join(r, on=IDS)
        )
        assert df.height == cur.height
        lasting = task == "lasting"
        kw = dict(
            block="month" if lasting else "date",
            score="score",
            positive="lasting" if lasting else "is_rise",
            rank_group=["lang"],
            prob="prob",
            n_boot=n_boot,
        )
        a_all = df.with_columns(pl.col("score_new").alias("score"), pl.col("prob_new").alias("prob"))
        b_all = df.with_columns(pl.col("score_ref").alias("score"), pl.col("prob_ref").alias("prob"))
        wins = 0
        for lang in LANGS:
            a, b = a_all.filter(pl.col("lang") == lang), b_all.filter(pl.col("lang") == lang)
            ref_name = "round 1" if ref else "current"
            metrics += [
                {"task": task, "lang": lang, "model": ref_name, **evaluate(b, **kw)},
                {"task": task, "lang": lang, "model": "round 2", **evaluate(a, **kw)},
            ]
            d = compare(a, b, **kw)
            diffs.append({"task": task, "lang": lang, "years": "2022-2026", **d})
            for y in sorted(df["test_year"].unique()):
                dy = compare(
                    a.filter(pl.col("test_year") == y), b.filter(pl.col("test_year") == y), **{**kw, "n_boot": 0}
                )
                diffs.append({"task": task, "lang": lang, "years": str(y), **dy})
            wins += d["pr_auc_lo"] > 0
        choice.append(
            {"task": task, "vs": "round 1" if ref else "current", "langs_better": wins, "adopt": bool(wins == 3)}
        )
    pl.DataFrame(metrics).write_csv(TABLES / "improve2_metrics.csv")
    pl.DataFrame(diffs, infer_schema_length=None).write_csv(TABLES / "improve2_diff.csv")
    res = pl.DataFrame(choice)
    res.write_csv(TABLES / "improve2_adopt.csv")
    return res
