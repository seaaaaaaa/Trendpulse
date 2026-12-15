"""Metrics with block-bootstrap confidence intervals.

Rows in the same week are correlated (one news event moves many articles), so the bootstrap
resamples whole blocks (a Monday for rise/fall, an onset week for trends), not single rows.
Each metric is computed from per-block sufficient statistics, so 1,000 resamples over millions
of rows take seconds:
  - confusion counts (macro-F1), abs-error sums (MAE), Brier sums
  - positives/negatives per score bin (PR-AUC: average precision over score thresholds)
  - top-k hits per ranking group (precision@k: per Monday and language, the k highest scores)
  - probability-bin counts (expected calibration error)
Point estimates use the same statistics (score bins: 1,000 quantile bins of the group's scores).
"""

from __future__ import annotations

import numpy as np
import polars as pl

CLASSES = ("FALL", "STABLE", "RISE")
N_BOOT = 1000
N_SCORE_BINS = 1000
N_PROB_BINS = 10


def _ap_from_bins(pos: np.ndarray, tot: np.ndarray) -> np.ndarray:
    """Average precision from counts per score bin (columns sorted by descending score).
    pos, tot: (B, n_bins). Ties inside a bin share one threshold."""
    tp = np.cumsum(pos, axis=1)
    n = np.cumsum(tot, axis=1)
    prec = np.divide(tp, n, out=np.zeros_like(tp, dtype=float), where=n > 0)
    total_pos = pos.sum(axis=1, keepdims=True)
    return np.divide(
        (prec * pos).sum(axis=1, keepdims=True),
        total_pos,
        out=np.full_like(total_pos, np.nan, dtype=float),
        where=total_pos > 0,
    )[:, 0]


def _macro_f1(conf: np.ndarray) -> np.ndarray:
    """conf: (B, 3, 3) true x predicted."""
    tp = np.diagonal(conf, axis1=1, axis2=2)
    pred = conf.sum(axis=1)
    true = conf.sum(axis=2)
    f1 = np.divide(2 * tp, pred + true, out=np.zeros_like(tp, dtype=float), where=(pred + true) > 0)
    return f1.mean(axis=1)


def topk_hits(df: pl.DataFrame, score: str, positive: str, group: list[str], k: int, seed: int = 0) -> pl.DataFrame:
    """Per ranking group: hits among the k highest scores (ties broken at random, seeded)."""
    rng = np.random.default_rng(seed)
    return (
        df.with_columns(pl.Series("_tie", rng.random(df.height)))
        .sort([*group, score, "_tie"], descending=[False] * len(group) + [True, True])
        .group_by(group, maintain_order=True)
        .head(k)
        .group_by(group)
        .agg(pl.col(positive).sum().alias("hits"), pl.len().alias("slots"))
    )


def evaluate(df: pl.DataFrame, block: str, score: str, positive: str, rank_group: list[str], **kw) -> dict[str, float]:
    """Point estimate and 95% percentile CI for each available metric (see bootstrap())."""
    return summarise(
        bootstrap(df, block, score, positive, rank_group, **kw), n_rows=len(df), n_boot=kw.get("n_boot", N_BOOT)
    )


def summarise(samples: dict[str, np.ndarray], n_rows: int, n_boot: int) -> dict[str, float]:
    out: dict[str, float] = {"n": float(n_rows), "blocks": float(samples.pop("_blocks")[0])}
    for name, vals in samples.items():
        out[name] = float(vals[0])
        lo, hi = np.nanpercentile(vals[1:], [2.5, 97.5]) if n_boot > 0 else (np.nan, np.nan)
        out[f"{name}_lo"], out[f"{name}_hi"] = float(lo), float(hi)
    return out


def compare(
    a: pl.DataFrame, b: pl.DataFrame, block: str, score: str, positive: str, rank_group: list[str], **kw
) -> dict[str, float]:
    """Paired difference a - b for every shared metric. a and b must hold the same rows (same
    blocks), so with the same seed both use identical resamples: the CI is for the difference."""
    sa = bootstrap(a, block, score, positive, rank_group, **kw)
    sb = bootstrap(b, block, score, positive, rank_group, **kw)
    assert sa.pop("_blocks")[0] == sb.pop("_blocks")[0], "compare() needs the same blocks in a and b"
    diff = {k: sa[k] - sb[k] for k in sa if k in sb and not np.isnan(sa[k][0]) and not np.isnan(sb[k][0])}
    diff["_blocks"] = np.array([0.0])
    return summarise(diff, n_rows=len(a), n_boot=kw.get("n_boot", N_BOOT))


def bootstrap(
    df: pl.DataFrame,
    block: str,
    score: str,
    positive: str,
    rank_group: list[str],
    k: int = 10,
    prob: str | None = None,
    y_class: str | None = None,
    pred_class: str | None = None,
    y_value: str | None = None,
    pred_value: str | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Metric values: row 0 = point estimate, rows 1.. = block-bootstrap resamples.

    df: one row per prediction with the columns named in the arguments.
      score/positive         -> pr_auc, prevalence, precision_at_k (ranked within rank_group)
      prob/positive          -> brier, ece
      y_class/pred_class     -> macro_f1
      y_value/pred_value     -> mae
    """
    blocks = df[block].unique().sort()
    bidx = {b: i for i, b in enumerate(blocks.to_list())}
    nb = len(bidx)
    d = df.with_columns(pl.col(block).replace_strict(bidx, return_dtype=pl.Int64).alias("_b"))
    stats: dict[str, np.ndarray] = {}

    # PR-AUC: score bins by descending score
    edges = np.unique(np.quantile(d[score].to_numpy(), np.linspace(0, 1, N_SCORE_BINS + 1)))
    sbin = len(edges) - np.searchsorted(edges, d[score].to_numpy(), side="right")  # 0 = highest scores
    n_sb = len(edges) + 1
    flat = d["_b"].to_numpy() * n_sb + sbin
    y = d[positive].cast(pl.Int64).to_numpy()
    stats["pos"] = np.bincount(flat, weights=y, minlength=nb * n_sb).reshape(nb, n_sb)
    stats["tot"] = np.bincount(flat, minlength=nb * n_sb).reshape(nb, n_sb).astype(float)

    hits = topk_hits(d, score, positive, ["_b", *rank_group], k, seed).group_by("_b").agg(pl.col("hits", "slots").sum())
    hs = np.zeros((nb, 2))
    hs[hits["_b"].to_numpy()] = hits.select("hits", "slots").to_numpy()
    stats["topk"] = hs

    if prob is not None:
        p = d[prob].to_numpy()
        pb = np.minimum((p * N_PROB_BINS).astype(int), N_PROB_BINS - 1)
        f = d["_b"].to_numpy() * N_PROB_BINS + pb
        stats["brier"] = np.bincount(d["_b"].to_numpy(), weights=(p - y) ** 2, minlength=nb)[:, None]
        stats["cal_n"] = np.bincount(f, minlength=nb * N_PROB_BINS).reshape(nb, N_PROB_BINS).astype(float)
        stats["cal_p"] = np.bincount(f, weights=p, minlength=nb * N_PROB_BINS).reshape(nb, N_PROB_BINS)
        stats["cal_y"] = np.bincount(f, weights=y, minlength=nb * N_PROB_BINS).reshape(nb, N_PROB_BINS)
    if y_class is not None and pred_class is not None:
        ci = {c: i for i, c in enumerate(CLASSES)}
        t = d[y_class].replace_strict(ci, return_dtype=pl.Int64).to_numpy()
        pr = d[pred_class].replace_strict(ci, return_dtype=pl.Int64).to_numpy()
        stats["conf"] = np.bincount(d["_b"].to_numpy() * 9 + t * 3 + pr, minlength=nb * 9).reshape(nb, 9).astype(float)
    if y_value is not None and pred_value is not None:
        err = np.abs(d[y_value].to_numpy() - d[pred_value].to_numpy())
        stats["abs"] = np.bincount(d["_b"].to_numpy(), weights=err, minlength=nb)[:, None]
    stats["n"] = np.bincount(d["_b"].to_numpy(), minlength=nb)[:, None].astype(float)

    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(nb), rng.multinomial(nb, np.full(nb, 1 / nb), size=n_boot)])  # row 0 = point estimate
    agg = {name: w @ s for name, s in stats.items()}
    n = agg["n"][:, 0]
    metrics = {
        "pr_auc": _ap_from_bins(agg["pos"], agg["tot"]),
        "prevalence": agg["pos"].sum(axis=1) / n,
        "precision_at_k": agg["topk"][:, 0] / agg["topk"][:, 1],
    }
    if "brier" in agg:
        metrics["brier"] = agg["brier"][:, 0] / n
        cn = agg["cal_n"]
        gap = np.abs(np.divide(agg["cal_p"] - agg["cal_y"], cn, out=np.zeros_like(cn), where=cn > 0))
        metrics["ece"] = (gap * cn).sum(axis=1) / n
    if "conf" in agg:
        metrics["macro_f1"] = _macro_f1(agg["conf"].reshape(-1, 3, 3))
    if "abs" in agg:
        metrics["mae"] = agg["abs"][:, 0] / n
    metrics["_blocks"] = np.array([float(nb)])
    return metrics


def calibration_table(df: pl.DataFrame, prob: str, positive: str, n_bins: int = N_PROB_BINS) -> pl.DataFrame:
    """Mean predicted probability vs observed rate per probability bin (for reliability plots)."""
    return (
        df.with_columns(pl.min_horizontal((pl.col(prob) * n_bins).floor(), n_bins - 1).alias("bin"))
        .group_by("bin")
        .agg(
            pl.col(prob).mean().alias("mean_pred"),
            pl.col(positive).cast(pl.Float64).mean().alias("observed"),
            pl.len().alias("n"),
        )
        .sort("bin")
    )
