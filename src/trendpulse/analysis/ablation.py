"""Leave-one-group-out feature ablation (the feature report, reports/TrendPulse-feature-report.pdf).

For each model in use (rise_7, rise_30, lasting) the model is retrained once with all its features and
once without each feature group, and scored on the fold-2022 validation window (Jun-Nov 2021). The
test years are never touched, so this is a diagnostic: it changes no model.

Training quirk handled here: with early stopping on validation PR-AUC, a few runs peak after only a
handful of trees and stop there (seen on rise_30). A run that keeps fewer than MIN_TREES trees is
retried with a longer stopping window (RETRY_PATIENCE); if it still keeps too few, it is trained for
exactly as many trees as the all-features run and scored with all of them ("fixed").
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from dataclasses import asdict, dataclass

import lightgbm as lgb
import polars as pl

from trendpulse.analysis import improve
from trendpulse.features import build as fb
from trendpulse.features import core, editing, extra, market
from trendpulse.models import lgbm
from trendpulse.models.backtest import folds
from trendpulse.models.setup import Setup, in_use

log = logging.getLogger(__name__)

TASKS = ("rise_7", "rise_30", "lasting")
MIN_TREES = 50
RETRY_PATIENCE = 300
ALL = "(all features in use)"
OUT = improve.TABLES / "feature_ablation.csv"
# every model feature except `lang` belongs to exactly one group (tests/test_ablation.py)
GROUPS: dict[str, list[str]] = {
    "attention": core.ATTENTION,
    "history": core.HISTORY,
    "toplist": core.TOPLIST,
    "editing": editing.EDITING,
    "market": market.MARKET,
    "calendar": core.CALENDAR,
    "crosslang": fb.CROSSLANG,
    "metadata": fb.METADATA,
    "episode": core.FAD,
    **{f"extra:{g}": cols for g, cols in extra.GROUPS.items()},
}


@dataclass
class Without(Setup):
    """A setup with some features removed."""

    drop: tuple[str, ...] = ()

    def features(self, base: list[str]) -> list[str]:
        return [c for c in super().features(base) if c not in self.drop]


def base_features(task: str) -> list[str]:
    return improve.FAD_FEATURES if task == "lasting" else improve.RF_FEATURES


def candidates(task: str, setup: Setup) -> dict[str, tuple[str, ...]]:
    """ALL, then '- <group>' for each group the model uses (only the features it uses)."""
    used = set(setup.features(base_features(task)))
    out: dict[str, tuple[str, ...]] = {ALL: ()}
    for g, cols in GROUPS.items():
        drop = tuple(c for c in cols if c in used)
        if drop:
            out[f"- {g}"] = drop
    return out


@contextlib.contextmanager
def _training(feats: list[str], patience: int | None = None, fixed_trees: int | None = None) -> Iterator[None]:
    """Temporarily adjust the shared training settings for one ablation run."""
    saved = improve.CATEGORICAL, lgbm.EARLY_STOP, lgbm.MAX_ROUNDS, lgb.early_stopping
    improve.CATEGORICAL = [c for c in saved[0] if c in feats]  # a dropped categorical has no column
    try:
        if patience is not None:
            lgbm.EARLY_STOP = patience
        if fixed_trees is not None:
            lgbm.MAX_ROUNDS = fixed_trees
            lgb.early_stopping = lambda *a, **k: lambda env: None  # no stopping: every tree is used
        yield
    finally:
        improve.CATEGORICAL, lgbm.EARLY_STOP, lgbm.MAX_ROUNDS, lgb.early_stopping = saved


def _screen(task: str, data: pl.DataFrame, s: Setup, fold) -> dict[str, float]:
    if task == "lasting":
        return improve.screen_fad(data, s, fold)
    return improve.screen_risefall(data, int(task.split("_")[1]), s, fold)


def run_task(task: str, only: set[str] | None = None) -> list[dict]:
    fold = folds()[0]
    setup = in_use(task)
    if task == "lasting":
        data = improve.load_trends()
    else:
        data = improve.load_risefall(int(task.split("_")[1]), fold.train_end, setup.en_rows)[0]
    rows, base_trees = [], None
    for name, drop in candidates(task, setup).items():
        if only and name not in only and name != ALL:
            continue
        s = Without(**asdict(setup), drop=drop)
        feats = s.features(base_features(task))
        with _training(feats):
            r, retry = _screen(task, data, s, fold), "none"
        if r["trees"] < MIN_TREES:
            with _training(feats, patience=RETRY_PATIENCE):
                r, retry = _screen(task, data, s, fold), "patient"
        if r["trees"] < MIN_TREES and base_trees:
            with _training(feats, fixed_trees=base_trees):
                r, retry = _screen(task, data, s, fold), "fixed"
                r["trees"] = base_trees
        if name == ALL:
            base_trees = r["trees"]
        rows.append({"task": task, "candidate": name, "n_dropped": len(drop), "retry": retry, **r})
        log.info("%s %s: mean PR-AUC %.4f (%d trees, retry %s)", task, name, r["pr_auc_mean"], r["trees"], retry)
    return rows


def with_changes(df: pl.DataFrame) -> pl.DataFrame:
    """Add change_* columns: each run minus the all-features run of the same task."""
    metrics = [c for c in df.columns if c.startswith("pr_auc_")]
    base = df.filter(pl.col("candidate") == ALL).select("task", *[pl.col(c).alias(f"_b_{c}") for c in metrics])
    return (
        df.join(base, on="task", how="left")
        .with_columns([(pl.col(c) - pl.col(f"_b_{c}")).alias(c.replace("pr_auc_", "change_")) for c in metrics])
        .drop([f"_b_{c}" for c in metrics])
    )


def run(tasks: tuple[str, ...] = TASKS, only: set[str] | None = None, write: bool = True) -> pl.DataFrame:
    rows = [r for t in tasks for r in run_task(t, only)]
    df = with_changes(pl.DataFrame(rows))
    if write:
        df.write_csv(OUT)
    return df
