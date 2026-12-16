"""Final models for live use: the setup in use (models/setup.py), fitted once on every labelled row.

The fit follows the backtest protocol exactly, with one more fold: Fold(2027), whose training
window ends on 2026-12-01 (31 Dec 2026 minus the 30-day purge). Early stopping and calibration use
the last 182 days of training (Jun-Nov 2026), purged 30 days from the fit rows. The models are
frozen afterwards: the live track record then scores exactly the models the backtest describes.

Per task (rise_7, rise_30, lasting) three models are saved: the shared one (film + TV) and the
film-only and TV-only ones, so each watch-list can use the variant chosen in usecase_choice.csv.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import pickle
from dataclasses import asdict
from pathlib import Path

import polars as pl

from trendpulse import paths
from trendpulse.analysis.checkpoint3 import CATEGORICAL, FAD_FEATURES, RF_FEATURES, load_risefall_fold, load_trends
from trendpulse.models.backtest import Fold, split
from trendpulse.models.lgbm import fit_fad, fit_risefall
from trendpulse.models.setup import Setup, in_use

log = logging.getLogger(__name__)

FOLD = Fold(2027)
TASKS = ("rise_7", "rise_30", "lasting")
VARIANTS = ("shared", "film", "tv")
MODELS = paths.DATA / "models"


def model_path(task: str, variant: str, root: Path = MODELS) -> Path:
    return root / f"{task}_{variant}.pkl.gz"


def _rows(df: pl.DataFrame, variant: str) -> pl.DataFrame:
    return df if variant == "shared" else df.filter(pl.col("domain") == variant)


def _fit(task: str, setup: Setup, rows: pl.DataFrame):
    if task == "lasting":
        return fit_fad(rows, FOLD, setup.features(FAD_FEATURES), CATEGORICAL, setup.params or None)
    h = int(task.split("_")[1])
    return fit_risefall(rows, FOLD, h, setup.features(RF_FEATURES), CATEGORICAL, **setup.fit_kwargs())


def train(tasks: tuple[str, ...] = TASKS, root: Path = MODELS) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    meta: dict = {"fold_train_end": FOLD.train_end.isoformat(), "trained_on": dt.date.today().isoformat()}
    for task in tasks:
        setup = in_use(task)
        if task == "lasting":
            data, _ = split(load_trends(setup), FOLD, "lasting")
        else:
            data, _ = load_risefall_fold(FOLD, int(task.split("_")[1]), setup)
        for v in VARIANTS:
            rows = _rows(data, v)
            model = _fit(task, setup, rows)
            model_path(task, v, root).write_bytes(gzip.compress(pickle.dumps(model), 6))
            meta[f"{task}_{v}"] = {
                "rows": rows.height,
                "last_row_date": rows["date"].max().isoformat(),
                "setup": asdict(setup),
            }
            log.info("%s %s: %d rows, saved", task, v, rows.height)
        del data
    (root / "models.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def load(task: str, variant: str, root: Path = MODELS):
    # our own files, written by train() above
    return pickle.loads(gzip.decompress(model_path(task, variant, root).read_bytes()))
