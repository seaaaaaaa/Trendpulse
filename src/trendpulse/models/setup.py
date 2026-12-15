"""Which LightGBM setup each task uses (D31, D32).

A Setup names the extra feature groups (features/extra.py), the score model, the English training
rows and the hyperparameters. The improvement experiments (analysis/improve.py) write the
candidates and whether each was adopted to reports/checkpoint3/tables/; in_use() reads them, so
the backtest, the film/TV variants and the Checkpoint 4 jobs all train the adopted setup.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import polars as pl

from trendpulse.config import REPO_ROOT
from trendpulse.features import extra

TABLES = REPO_ROOT / "reports" / "checkpoint3" / "tables"
EN_ROWS_DEFAULT = 1_500_000


@dataclass
class Setup:
    groups: list[str] = field(default_factory=list)
    binary_score: bool = False
    en_rows: int = EN_ROWS_DEFAULT
    params: dict = field(default_factory=dict)
    ranker: bool = False  # LambdaRank score model (D32)
    seeds: int = 1  # score models averaged over this many seeds (D32)

    def features(self, base: list[str]) -> list[str]:
        return base + [c for g in self.groups for c in extra.GROUPS[g]]

    def fit_kwargs(self) -> dict:
        return {
            "params": self.params or None,
            "binary_score": self.binary_score,
            "ranker": self.ranker,
            "seeds": self.seeds,
        }


def _adopted(table: str, task: str) -> bool:
    f = TABLES / table
    if not f.exists():
        return False
    t = pl.read_csv(f).filter(pl.col("task") == task)
    return t.height == 1 and bool(t["adopt"][0])


def _load(choice: str, family: str) -> Setup:
    return Setup(**json.loads((TABLES / choice).read_text())[family])


def in_use(task: str) -> Setup:
    """task: rise_7, rise_30 or lasting. Round 2 if adopted, else round 1 if adopted, else the
    original setup (D25)."""
    family = "lasting" if task == "lasting" else "risefall"
    if _adopted("improve2_adopt.csv", task):
        return _load("improve2_choice.json", family)
    if _adopted("improve_adopt.csv", task):
        return _load("improve_choice.json", family)
    return Setup()
