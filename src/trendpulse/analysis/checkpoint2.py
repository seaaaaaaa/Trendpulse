"""Checkpoint 2: baseline backtest. Writes reports/checkpoint2/tables/*.csv.

Rise/fall: every (horizon, model, language, film/TV/all) over the pooled test years 2022-2026,
plus point estimates per test year. Fad vs lasting: every (model, language, film/TV/all).
Ranking for precision@10: rise/fall = the 10 highest RISE scores per Monday and language;
fad vs lasting = the 10 highest lasting scores per month (of t = onset + 6) and language.
"""

from __future__ import annotations

import logging

import polars as pl

from trendpulse import paths
from trendpulse.config import REPO_ROOT
from trendpulse.models.backtest import iter_folds
from trendpulse.models.baselines import DECAY_X, FAD_MODELS, MOMENTUM_X, RISEFALL_MODELS, fad, risefall
from trendpulse.models.metrics import calibration_table, evaluate

log = logging.getLogger(__name__)
OUT = REPO_ROOT / "reports" / "checkpoint2"
GROUPS = ("all", "film", "tv")


def _groups(df: pl.DataFrame):
    for lang in ("en", "ko", "th"):
        for g in GROUPS:
            sub = df.filter(pl.col("lang") == lang)
            if g != "all":
                sub = sub.filter(pl.col("domain") == g)
            if sub.height:
                yield lang, g, sub


def risefall_predictions(h: int, model: str, rf: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for fold, train, test in iter_folds(rf, f"class_{h}"):
        for lang in ("en", "ko", "th"):
            te = test.filter(pl.col("lang") == lang)
            if te.height:
                p = risefall(train.filter(pl.col("lang") == lang), te, h, model)
                parts.append(p.with_columns(pl.lit(fold.test_year).alias("test_year")))
    return pl.concat(parts).with_columns((pl.col(f"class_{h}") == "RISE").alias("is_rise"))


def run_risefall(n_boot: int = 1000) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    rf = pl.read_parquet(
        paths.GOLD / "features" / "risefall.parquet",
        columns=["lang", "page_id", "domain", "date", *MOMENTUM_X, "change_7", "change_30", "class_7", "class_30"],
    )
    pooled, yearly, calib = [], [], []
    for h in (7, 30):
        for model in RISEFALL_MODELS:
            p = risefall_predictions(h, model, rf)
            has_prob = p["prob"].null_count() == 0
            kw = dict(
                block="date", score="score", positive="is_rise", rank_group=["lang"],
                prob="prob" if has_prob else None, y_class=f"class_{h}", pred_class="pred_class",
                y_value=f"change_{h}", pred_value="pred_change",
            )  # fmt: skip
            for lang, g, sub in _groups(p):
                pooled.append(
                    {"horizon": h, "model": model, "lang": lang, "group": g, **evaluate(sub, n_boot=n_boot, **kw)}
                )
                if g == "all":
                    for y in sorted(sub["test_year"].unique().to_list()):
                        m = evaluate(sub.filter(pl.col("test_year") == y), n_boot=0, **kw)
                        yearly.append({"horizon": h, "model": model, "lang": lang, "test_year": y, **m})
                    if has_prob:
                        c = calibration_table(sub, "prob", "is_rise")
                        calib.append(c.with_columns(horizon=pl.lit(h), model=pl.lit(model), lang=pl.lit(lang)))
            log.info("rise/fall h=%d %s done (%d test rows)", h, model, p.height)
    return pl.DataFrame(pooled), pl.DataFrame(yearly), pl.concat(calib)


def run_fad(n_boot: int = 1000) -> tuple[pl.DataFrame, pl.DataFrame]:
    tr = pl.read_parquet(
        paths.GOLD / "features" / "trends.parquet",
        columns=["lang", "page_id", "domain", "date", "onset", "ep_growth_since_onset", *DECAY_X, "lasting"],
    ).filter(pl.col("domain").is_in(["film", "tv"]))
    rows, calib = [], []
    for model in FAD_MODELS:
        parts = [
            fad(train, test, model).with_columns(pl.lit(f.test_year).alias("test_year"))
            for f, train, test in iter_folds(tr, "lasting")
        ]
        p = pl.concat(parts).with_columns(pl.col("date").dt.truncate("1mo").alias("month"))
        has_prob = p["prob"].null_count() == 0
        kw = dict(
            block="month", score="score", positive="lasting", rank_group=["lang"], prob="prob" if has_prob else None
        )
        for lang, g, sub in _groups(p):
            rows.append({"model": model, "lang": lang, "group": g, **evaluate(sub, n_boot=n_boot, **kw)})
            if g == "all" and has_prob:
                c = calibration_table(sub, "prob", "lasting")
                calib.append(c.with_columns(model=pl.lit(model), lang=pl.lit(lang)))
        log.info("fad %s done (%d test trends)", model, p.height)
    return pl.DataFrame(rows), pl.concat(calib)


def run_all(n_boot: int = 1000) -> dict[str, pl.DataFrame]:
    out = OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rf_pooled, rf_yearly, rf_calib = run_risefall(n_boot)
    fad_pooled, fad_calib = run_fad(n_boot)
    tables = {
        "risefall_metrics": rf_pooled,
        "risefall_by_year": rf_yearly,
        "risefall_calibration": rf_calib,
        "fad_metrics": fad_pooled,
        "fad_calibration": fad_calib,
    }
    for name, df in tables.items():
        df.write_csv(out / f"{name}.csv")
    return tables


# ---------------------------------------------------------------- figures
NAMES = {"en": "English", "ko": "Korean", "th": "Thai"}
MODEL_STYLE = {  # validated palette (dataviz): violet / yellow / magenta; reference baselines in gray
    "momentum": ("#6a4ce2", "Momentum"),
    "momentum_fitted": ("#f2a600", "Momentum (fitted)"),
    "decay_curve": ("#f2a600", "Decay curve (fitted)"),
    "base_rate": ("#ee7fac", "Base rate by language × film/TV"),
}
GRAY, TEXT = "#8a8a8a", "#1f1f1f"


def _dot_panel(
    ax, m: pl.DataFrame, models: list[str], metric: str, reference: str, digits: int = 2, styles: dict | None = None
) -> None:
    """reference: a model name drawn as a gray tick, or "prevalence" (chance level for PR-AUC)."""
    import numpy as np

    langs = ["en", "ko", "th"]
    offsets = np.linspace(-0.22, 0.22, len(models)) if len(models) > 1 else np.zeros(1)
    for i, lang in enumerate(langs):
        y0 = len(langs) - 1 - i
        if reference == "prevalence":
            r = m.filter(pl.col("lang") == lang)["prevalence"][0]
        else:
            r = m.filter((pl.col("model") == reference) & (pl.col("lang") == lang))[metric][0]
        ax.plot([r, r], [y0 - 0.35, y0 + 0.35], color=GRAY, linewidth=2, solid_capstyle="butt")
        for off, model in zip(offsets, models, strict=True):
            row = m.filter((pl.col("model") == model) & (pl.col("lang") == lang)).row(0, named=True)
            color = (styles or MODEL_STYLE)[model][0]
            ax.errorbar(
                row[metric],
                y0 + off,
                xerr=[[row[metric] - row[f"{metric}_lo"]], [row[f"{metric}_hi"] - row[metric]]],
                fmt="o",
                color=color,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=1.5,
                elinewidth=2,
                capsize=0,
            )
            ax.text(
                row[f"{metric}_hi"] + 0.01, y0 + off, f"{row[metric]:.{digits}f}", va="center", fontsize=8, color=TEXT
            )
    ax.set_yticks(range(len(langs)), [NAMES[lg] for lg in reversed(langs)])
    ax.set_xlim(left=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.tick_params(axis="x", colors="#5c5c5c", labelsize=9)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _header(fig, title: str, takeaway: str) -> float:
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.18 / h, title, ha="left", va="top", fontsize=13, color=TEXT, fontweight="bold")
    fig.text(0.01, 1 - 0.50 / h, takeaway, ha="left", va="top", fontsize=10, color="#5c5c5c")
    return 1 - 1.25 / h


def _legend(fig, items: list[tuple[str, str, str]], top: float) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker="o" if kind == "dot" else None,
            linestyle="none" if kind == "dot" else "-",
            linewidth=2,
            markersize=8,
            label=label,
        )
        for kind, c, label in items
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.01, top + 0.06), ncol=len(items), frameon=False, fontsize=9
    )


def draw(tables: dict[str, pl.DataFrame], takeaways: dict[str, str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rf = tables["risefall_metrics"].filter(pl.col("group") == "all")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, h in zip(axes, (7, 30), strict=True):
        _dot_panel(
            ax, rf.filter(pl.col("horizon") == h), ["momentum", "momentum_fitted"], "pr_auc", "no_change", digits=3
        )
        ax.set_title(f"Next {h} days", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("PR-AUC for RISE (95% CI)", color="#5c5c5c", fontsize=9)
    top = _header(fig, "Rise/fall baselines: how well they rank the articles about to rise", takeaways["risefall"])
    _legend(
        fig,
        [
            ("line", GRAY, "No change (= share of rises)"),
            ("dot", *MODEL_STYLE["momentum"]),
            ("dot", *MODEL_STYLE["momentum_fitted"]),
        ],
        top,
    )
    fig.tight_layout(rect=(0, 0, 1, top - 0.02))
    fig.savefig(fig_dir / "risefall_pr_auc.png", dpi=150)
    plt.close(fig)

    fd = tables["fad_metrics"].filter(pl.col("group") == "all")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    _dot_panel(ax, fd, ["base_rate", "momentum", "decay_curve"], "pr_auc", "prevalence")
    ax.set_xlabel("PR-AUC for LASTING (95% CI)", color="#5c5c5c", fontsize=9)
    top = _header(fig, "Fad vs lasting baselines: ranking the trends that will last 30+ days", takeaways["fad"])
    _legend(
        fig,
        [
            ("line", GRAY, "Chance (= share lasting)"),
            ("dot", *MODEL_STYLE["base_rate"]),
            ("dot", *MODEL_STYLE["momentum"]),
            ("dot", *MODEL_STYLE["decay_curve"]),
        ],
        top,
    )
    fig.tight_layout(rect=(0, 0, 1, top - 0.02))
    fig.savefig(fig_dir / "fad_pr_auc.png", dpi=150)
    plt.close(fig)
