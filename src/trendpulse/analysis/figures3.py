"""Checkpoint 3 figures, drawn from reports/checkpoint3/tables/*.csv (no recomputation).
Palette: languages blue / orange / green, models violet / yellow (validated, see Checkpoint 2)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from trendpulse.analysis.checkpoint2 import GRAY, NAMES, TEXT, _dot_panel, _header, _legend
from trendpulse.analysis.checkpoint2 import MODEL_STYLE as CP2_STYLE
from trendpulse.config import REPO_ROOT

OUT = REPO_ROOT / "reports" / "checkpoint3"
TABLES, FIG = OUT / "tables", OUT / "figures"
CP2 = REPO_ROOT / "reports" / "checkpoint2" / "tables"
LANG_COLOR = {"en": "#257de0", "ko": "#f47230", "th": "#00b894"}
VIOLET, YELLOW = "#6a4ce2", "#f2a600"
MODEL_STYLE = {
    **CP2_STYLE,
    "lightgbm": (VIOLET, "LightGBM"),
    "best": (YELLOW, "Best baseline"),
    "momentum_fitted": (YELLOW, "Momentum (fitted)"),
    "decay_curve": (YELLOW, "Decay curve (fitted)"),
}
SUB = "#5c5c5c"

FEATURE_NAMES = {
    "volatility_28": "Volatility, last 28 days",
    "log_avg28": "Views, 28-day avg (log)",
    "ly_change_7": "Same 7 days last year: change",
    "ly_change_30": "Same 30 days last year: change",
    "ly_next7_vs_now": "Next week last year vs now",
    "mobile_share_7": "Mobile share, last 7 days",
    "mobile_share_28": "Mobile share, last 28 days",
    "mobile_shift": "Mobile share shift",
    "fr_max_ratio": "Sequel/prequel vs its baseline",
    "fr_max_growth_7": "Sequel/prequel growth, 7 days",
    "fr_days_to_release": "Days to sequel/prequel release",
    "fr_days_since_release": "Days since sequel/prequel release",
    "growth_7": "Growth, last 7 days",
    "growth_28": "Growth, last 28 days",
    "ratio_avg7_avg28": "7-day avg vs 28-day avg",
    "ratio_avg7_base": "7-day avg vs baseline",
    "log_avg7": "Views, 7-day avg (log)",
    "log_base": "Baseline views (log)",
    "days_since_release": "Days since release",
    "days_to_release": "Days to release",
    "ep_now_vs_peak": "Day-7 level vs first-week peak",
    "ep_growth_since_onset": "Growth since onset",
    "ep_peak_vs_base": "First-week peak vs baseline",
    "ep_log_peak": "First-week peak views (log)",
    "ep_days_since_peak": "Days since first-week peak",
    "ep_hot_days": "Hot days in first week",
    "is_tv": "TV (vs film)",
    "page_age_days": "Article age",
    "editors_7": "Editors, last 7 days",
    "edits_7": "Edits, last 7 days",
    "mkt_ratio_base": "Language-wide traffic vs baseline",
    "rel_growth_7": "Growth vs language-wide growth",
    "xl_n_other_exist": "Articles in other languages",
    "log_v1": "Views on day t (log)",
    "log_med28": "28-day median views (log)",
    "growth_1": "Growth, last day",
    "ratio_avg7_peak": "7-day avg vs past peak",
    "rel_ratio_base": "vs baseline, relative to language",
    "mkt_log_avg7": "Language-wide views (log)",
    "top_rank": "Top-1,000 rank",
    "top_days_7": "Days in top 1,000, last 7",
    "age_days": "Days since first views",
    "holiday_next_7": "Public holiday in next 7 days",
    "trending_days_30": "Trending days, last 30",
    "edits_28": "Edits, last 28 days",
    "country": "Country of origin",
    "broadcaster": "Broadcaster",
    "genre": "Genre",
    "original_language": "Original language",
}


def _name(f: str) -> str:
    return FEATURE_NAMES.get(f, f.replace("_", " "))


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9c9c9c")
    ax.tick_params(colors=SUB, labelsize=9)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name: str, top: float) -> None:
    fig.tight_layout(rect=(0, 0, 1, top - 0.02))
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def _metrics_with_baseline(task: str) -> pl.DataFrame:
    """LightGBM rows (CP3) + the best Checkpoint 2 baseline rows, same schema for _dot_panel."""
    if task == "fad":
        lg = pl.read_csv(TABLES / "fad_metrics.csv").filter(pl.col("group") == "all")
        base = pl.read_csv(CP2 / "fad_metrics.csv").filter(
            (pl.col("group") == "all") & pl.col("model").is_in(["momentum", "decay_curve"])
        )
    else:
        h = int(task.split("_")[1])
        lg = pl.read_csv(TABLES / "risefall_metrics.csv").filter((pl.col("group") == "all") & (pl.col("horizon") == h))
        base = pl.read_csv(CP2 / "risefall_metrics.csv").filter(
            (pl.col("group") == "all") & (pl.col("horizon") == h) & (pl.col("model") == "momentum_fitted")
        )
    cols = [
        "model",
        "lang",
        "prevalence",
        "pr_auc",
        "pr_auc_lo",
        "pr_auc_hi",
        "precision_at_k",
        "precision_at_k_lo",
        "precision_at_k_hi",
    ]
    # best baseline per language (by PR-AUC), drawn under one label
    base = base.sort("pr_auc", descending=True).unique("lang", keep="first").with_columns(pl.lit("best").alias("model"))
    return pl.concat([lg.select(cols), base.select(cols)], how="vertical_relaxed")


def pr_auc(takeaway: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    titles = {
        "rise_7": "Rise, next 7 days",
        "rise_30": "Rise, next 30 days",
        "fad": "Lasting 30+ days (fad vs lasting)",
    }
    for ax, (task, title) in zip(axes, titles.items(), strict=True):
        m = _metrics_with_baseline(task)
        _dot_panel(
            ax, m, ["best", "lightgbm"], "pr_auc", "prevalence", digits=2 if task == "fad" else 3, styles=MODEL_STYLE
        )
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("PR-AUC (95% CI)", color=SUB, fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    top = _header(fig, "LightGBM vs the best baseline, 2022–2026 test years", takeaway)
    _legend(
        fig,
        [
            ("line", GRAY, "Chance (= share of positives)"),
            ("dot", YELLOW, "Best baseline (Checkpoint 2)"),
            ("dot", VIOLET, "LightGBM"),
        ],
        top,
    )
    _save(fig, "lgbm_pr_auc.png", top)


def shap(takeaway: str) -> None:
    rf = pl.read_csv(TABLES / "risefall_shap.csv").filter(pl.col("task") == "rise_7")
    fd = pl.read_csv(TABLES / "fad_shap.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.4))
    for row, (df, label) in enumerate(((rf, "Rise in the next 7 days"), (fd, "Lasting 30+ days"))):
        for col, lang in enumerate(("en", "ko", "th")):
            ax = axes[row, col]
            d = df.filter(pl.col("lang") == lang).sort("mean_abs_shap", descending=True).head(10).reverse()
            ax.barh(range(d.height), d["mean_abs_shap"], color=LANG_COLOR[lang], height=0.62)
            ax.set_yticks(range(d.height), [_name(f) for f in d["feature"]], fontsize=8.5)
            for i, (v, s) in enumerate(zip(d["mean_abs_shap"], d["direction"], strict=True)):
                arrow = "" if s is None or np.isnan(s) or abs(s) < 0.2 else ("  ↑ raises" if s > 0 else "  ↓ lowers")
                ax.text(v, i, arrow, va="center", fontsize=7.5, color=SUB)
            ax.set_title(f"{NAMES[lang]} · {label}", loc="left", fontsize=10, color=TEXT)
            _style(ax)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, d["mean_abs_shap"].max() * 1.45)
            if row == 1:
                ax.set_xlabel("Mean |SHAP| (log-odds)", color=SUB, fontsize=9)
    top = _header(fig, "What the models use: top 10 features by mean |SHAP|, per language", takeaway)
    _save(fig, "shap_top_features.png", top + 0.03)


def calibration(takeaway: str) -> None:
    rf = pl.read_csv(TABLES / "risefall_calibration.csv").filter(pl.col("horizon") == 7)
    fd = pl.read_csv(TABLES / "fad_calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    panels = ((rf, "P(RISE), next 7 days", 200), (fd, "P(lasting 30+ days)", 30))
    for ax, (df, title, min_n) in zip(axes, panels, strict=True):
        lim = 0
        for lang in ("en", "ko", "th"):
            for kind, ls in (("raw", ":"), ("calibrated", "-")):
                d = df.filter((pl.col("lang") == lang) & (pl.col("kind") == kind) & (pl.col("n") >= min_n)).sort("bin")
                if d.height:
                    ax.plot(
                        d["mean_pred"],
                        d["observed"],
                        ls,
                        color=LANG_COLOR[lang],
                        linewidth=2,
                        marker="o" if ls == "-" else None,
                        markersize=5,
                        label=f"{NAMES[lang]}" if kind == "calibrated" else None,
                    )
                    lim = max(lim, d["mean_pred"].max(), d["observed"].max())
        lim = min(1.0, lim * 1.08)
        ax.plot([0, lim], [0, lim], color=GRAY, linewidth=1.2, linestyle="--")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Predicted probability", color=SUB, fontsize=9)
        ax.set_ylabel("Observed share", color=SUB, fontsize=9)
        _style(ax)
    top = _header(fig, "Calibration: predicted vs observed (bins with ≥200 rows; ≥30 trends for lasting)", takeaway)
    items = [("line", LANG_COLOR[lg], NAMES[lg]) for lg in ("en", "ko", "th")] + [
        ("line", GRAY, "Perfect calibration (dashed)"),
        ("line", "#b0b0b0", "Dotted = before calibration"),
    ]
    _legend(fig, items, top)
    _save(fig, "calibration.png", top)


def survival(takeaway_km: str, takeaway_cox: str) -> None:
    km = pl.read_csv(TABLES / "survival_km_curves.csv").filter(pl.col("day") <= 60)
    med = pl.read_csv(TABLES / "survival_km.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, lang in zip(axes, ("en", "ko", "th"), strict=True):
        for domain, color in (("film", VIOLET), ("tv", YELLOW)):
            d = km.filter((pl.col("lang") == lang) & (pl.col("domain") == domain)).sort("day")
            ax.step(d["day"], d["survival"], where="post", color=color, linewidth=2)
            r = med.filter((pl.col("lang") == lang) & (pl.col("domain") == domain)).row(0, named=True)
            ax.text(
                61,
                d["survival"][-1],
                f"{'Film' if domain == 'film' else 'TV'}: median {r['median_days']:.0f} d",
                va="center",
                fontsize=8.5,
                color=TEXT,
            )
        ax.axvline(30, color=GRAY, linewidth=1, linestyle="--")
        ax.set_title(NAMES[lang], loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Days since onset", color=SUB, fontsize=9)
        ax.set_xlim(0, 80)
        _style(ax)
    axes[0].set_ylabel("Share still trending", color=SUB, fontsize=9)
    top = _header(fig, "How long trends last: Kaplan–Meier, film vs TV", takeaway_km)
    _legend(fig, [("line", VIOLET, "Film"), ("line", YELLOW, "TV"), ("line", GRAY, "30 days = lasting (dashed)")], top)
    _save(fig, "survival_km.png", top)

    pw = pl.read_csv(TABLES / "survival_cox_piecewise.csv")
    from trendpulse.analysis.survival import LABELS

    order = pw.filter(pl.col("period").str.starts_with("first")).sort("hazard_ratio")["covariate"].to_list()
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for off, (period, color) in zip(
        (0.17, -0.17), (("first 3 weeks after day 7", VIOLET), ("after day 30 (lasting trends)", YELLOW)), strict=True
    ):
        d = pw.filter(pl.col("period") == period)
        for i, c in enumerate(order):
            r = d.filter(pl.col("covariate") == c).row(0, named=True)
            ax.errorbar(
                r["hazard_ratio"],
                i + off,
                xerr=[[r["hazard_ratio"] - r["hr_lo"]], [r["hr_hi"] - r["hazard_ratio"]]],
                fmt="o",
                color=color,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.2,
                elinewidth=2,
            )
    ax.axvline(1, color=GRAY, linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(order)), [LABELS[c] for c in order], fontsize=9)
    ax.set_xlabel(
        "Hazard ratio of the trend ending (per 1 SD; yes vs no for TV / recent release) · < 1 = lasts longer",
        color=SUB,
        fontsize=9,
    )
    _style(ax)
    ax.grid(axis="y", visible=False)
    top = _header(fig, "Fad vs lasting signals: Cox model on trends alive at day 7", takeaway_cox)
    _legend(fig, [("dot", VIOLET, "Days 7–30 after onset"), ("dot", YELLOW, "After day 30")], top)
    _save(fig, "survival_cox_hr.png", top)


def lead_lag(takeaway: str) -> None:
    t = pl.read_csv(TABLES / "leadlag.csv").filter(pl.col("domain") == "all")
    rows = [
        ("en vs ko", "US / English"),
        ("en vs ko", "Korean"),
        ("en vs th", "US / English"),
        ("en vs th", "Thai"),
        ("en vs th", "Korean"),
        ("ko vs th", "US / English"),
        ("ko vs th", "Korean"),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = []
    for i, (pair, origin) in enumerate(reversed(rows)):
        r = t.filter((pl.col("pair") == pair) & (pl.col("origin") == origin))
        if r.height == 0:
            continue
        r = r.row(0, named=True)
        a, b = pair.split(" vs ")
        share_a = r["share_a_first"]
        color = "#4a4a4a"
        ax.errorbar(
            r["mean_lag"],
            i,
            xerr=[[r["mean_lag"] - r["mean_lag_lo"]], [r["mean_lag_hi"] - r["mean_lag"]]],
            fmt="o",
            color=color,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            elinewidth=2,
        )
        ax.text(
            r["mean_lag_hi"] + 0.3,
            i,
            f"{NAMES[a]} first {share_a:.0%} · same day {r['share_same_day']:.0%} · "
            f"{NAMES[b]} first {r['share_b_first']:.0%}  (n={r['matches']:.0f})",
            va="center",
            fontsize=8,
            color=TEXT,
        )
        labels.append((i, f"{origin} titles: {NAMES[a]} vs {NAMES[b]}"))
    ax.axvline(0, color=GRAY, linewidth=1.2)
    ax.set_yticks([i for i, _ in labels], [s for _, s in labels], fontsize=9)
    ax.set_xlabel("Mean days the first-named language leads (95% CI, bootstrap over titles)", color=SUB, fontsize=9)
    ax.set_xlim(-6, 22)
    _style(ax)
    ax.grid(axis="y", visible=False)
    top = _header(fig, "Which language trends first? Same title trending in two languages within 30 days", takeaway)
    _save(fig, "leadlag.png", top)


def did(takeaway: str) -> None:
    es = pl.read_csv(TABLES / "did_event_study.csv")
    langs = [lg for lg in ("en", "ko", "th") if es.filter(pl.col("lang") == lg).height]
    fig, axes = plt.subplots(1, len(langs), figsize=(4.4 * len(langs), 4.2), sharey=True, squeeze=False)
    for ax, lang in zip(axes[0], langs, strict=True):
        for design, color in (("sequel trend", LANG_COLOR[lang]), ("placebo (one year earlier)", GRAY)):
            d = es.filter((pl.col("lang") == lang) & (pl.col("design") == design)).sort("k")
            ax.fill_between(d["k"], np.expm1(d["lo"]), np.expm1(d["hi"]), color=color, alpha=0.18, linewidth=0)
            ax.plot(d["k"], np.expm1(d["effect"]), color=color, linewidth=2)
        ax.axhline(0, color="#9c9c9c", linewidth=1)
        ax.axvline(-0.5, color=GRAY, linewidth=1, linestyle="--")
        ax.axvspan(-12.5, -8.5, color="#f2f2f2", zorder=0)
        ax.set_title(NAMES[lang], loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Weeks from the sequel's trend onset", color=SUB, fontsize=9)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _style(ax)
    axes[0][0].set_ylabel("Earlier film's views vs matched controls", color=SUB, fontsize=9)
    top = _header(fig, "Does a sequel lift the earlier film? Event-study difference-in-differences", takeaway)
    _legend(
        fig,
        [
            ("line", "#4a4a4a", "Sequel trend, in the language colour (95% CI band)"),
            ("line", GRAY, "Placebo: one year earlier"),
            ("line", "#d9d9d9", "Reference weeks (shaded)"),
        ],
        top,
    )
    _save(fig, "did_event_study.png", top)


TAKEAWAYS = {
    "pr_auc": "LightGBM beats the best baseline in every language: rises ranked at 2.3–2.6× chance, and fad vs "
    "lasting PR-AUC 0.73–0.82 vs 0.53–0.61.",
    "shap": "Rises: views on day t vs the 7-day average, distance from the past peak, volatility, film vs TV.\n"
    "Lasting: growth since onset and the current level. ↑/↓ = higher value raises/lowers the odds.",
    "calibration": "After isotonic calibration on the validation window, predicted probabilities track observed rates "
    "(ECE ≤ 0.04).",
    "km": "Half of film trends are over within 7 days; TV trends last 10–12 days. 6–9% of film trends and 24–29% of "
    "TV trends last 30+ days.",
    "cox": "Trends still growing at day 7 last longer; most effects fade after day 30, which is why proportional "
    "hazards fails.",
    "leadlag": "Titles trend first in their home language: US titles reach English ~5 days before Korean or Thai; "
    "Thai titles reach Thai first.",
    "domain": "Training film and TV separately changes PR-AUC by at most ±0.01 (Thai film lasting −0.01, wide CI). "
    "Both models are kept and serve different watch-lists (D30).",
    "use_cases": "The three models score almost the same. The blend is chosen for 16 of 27 lists; "
    "13 of those gains held up on 2024–2026, and none reversed.",
    "agreement": "Yes: picks both models make come true far more often (English TV, 7 days: 91% vs 59–65%). About "
    "7–9 of each top 10 carry the badge.",
    "improve": "Rise gains in every language and all 30 year × language checks (English +0.015 / +0.025).\n"
    "For lasting the tuned model was slightly worse, so the current one stays.",
    "improve2": "Round 2 needed a clear gain in all three languages (a second look at the test years). "
    "Nothing passed;\n"
    "the weekly rhythm for lasting is the most promising (better everywhere, Thai +0.013) but not proven.",
    "did": "A sequel's trend roughly doubles views of the earlier film for 4 weeks (English +106%; Korean, Thai more). "
    "The placebo a year earlier is small (+12–24%), so the effect is mostly real.",
}


def draw_all(takeaways: dict[str, str] = TAKEAWAYS) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    pr_auc(takeaways["pr_auc"])
    shap(takeaways["shap"])
    calibration(takeaways["calibration"])
    survival(takeaways["km"], takeaways["cox"])
    lead_lag(takeaways["leadlag"])
    if (TABLES / "did_event_study.csv").exists():
        did(takeaways["did"])
    if (TABLES / "domain_metrics.csv").exists():
        domain_split(takeaways["domain"])
    if (TABLES / "improve_diff.csv").exists():
        improve(takeaways["improve"])
    if (TABLES / "improve2_diff.csv").exists():
        improve2(takeaways["improve2"])
    if (TABLES / "usecase_metrics.csv").exists():
        use_cases(takeaways["use_cases"])
        agreement(takeaways["agreement"])


def domain_split(takeaway: str) -> None:
    """Shared vs separate film / TV models, ranked within film / TV (D29)."""
    m = pl.read_csv(TABLES / "domain_metrics.csv")
    tasks = {"rise_7": "Rise, next 7 days", "rise_30": "Rise, next 30 days", "lasting": "Lasting 30+ days"}
    rows = [(lg, d) for lg in ("en", "ko", "th") for d in ("film", "tv")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    for ax, (task, title) in zip(axes, tasks.items(), strict=True):
        t = m.filter(pl.col("task") == task)
        for i, (lang, dom) in enumerate(reversed(rows)):
            sub = t.filter((pl.col("lang") == lang) & (pl.col("domain") == dom))
            if sub.height == 0:
                continue
            chance = sub["prevalence"][0]
            ax.plot([chance, chance], [i - 0.35, i + 0.35], color=GRAY, linewidth=2, solid_capstyle="butt")
            for off, (model, color) in zip((0.15, -0.15), (("shared", VIOLET), ("separate", YELLOW)), strict=True):
                r = sub.filter(pl.col("model") == model).row(0, named=True)
                ax.errorbar(
                    r["pr_auc"],
                    i + off,
                    xerr=[[r["pr_auc"] - r["pr_auc_lo"]], [r["pr_auc_hi"] - r["pr_auc"]]],
                    fmt="o",
                    color=color,
                    markersize=7,
                    markeredgecolor="white",
                    markeredgewidth=1.2,
                    elinewidth=2,
                )
        ax.set_yticks(range(len(rows)), [f"{NAMES[lg]} · {'TV' if d == 'tv' else 'film'}" for lg, d in reversed(rows)])
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("PR-AUC, ranked within film / TV (95% CI)", color=SUB, fontsize=9)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        _style(ax)
        ax.grid(axis="y", visible=False)
    top = _header(fig, "Separate film and TV models vs one shared model, 2022–2026", takeaway)
    _legend(
        fig,
        [("line", GRAY, "Chance"), ("dot", VIOLET, "Shared model (film + TV)"), ("dot", YELLOW, "Separate model")],
        top,
    )
    _save(fig, "domain_split.png", top)


MAGENTA = "#ee7fac"
VARIANT_STYLE = {
    "shared": (VIOLET, "Shared model"),
    "separate": (YELLOW, "Separate film / TV model"),
    "blend": (MAGENTA, "Blend (average of both)"),
}
TASK_TITLES = {"rise_7": "Rise, next 7 days", "rise_30": "Rise, next 30 days", "lasting": "Lasting 30+ days"}
UC_SHORT = {"all_titles": "All titles", "top_films": "Top films", "top_tv": "Top TV"}


def use_cases(takeaway: str) -> None:
    """PR-AUC per use case x language for each variant; the variant each list uses is ringed."""
    m = pl.read_csv(TABLES / "usecase_metrics.csv")
    ch = pl.read_csv(TABLES / "usecase_choice.csv")
    rows = [(uc, lg) for lg in ("en", "ko", "th") for uc in ("all_titles", "top_films", "top_tv")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.4), sharey=True)
    for ax, (task, title) in zip(axes, TASK_TITLES.items(), strict=True):
        t = m.filter(pl.col("task") == task)
        for i, (uc, lang) in enumerate(reversed(rows)):
            sub = t.filter((pl.col("use_case") == uc) & (pl.col("lang") == lang))
            if sub.height == 0:
                continue
            chosen = ch.filter((pl.col("task") == task) & (pl.col("use_case") == uc) & (pl.col("lang") == lang))[
                "choice"
            ][0]
            ax.plot([sub["prevalence"][0]] * 2, [i - 0.35, i + 0.35], color=GRAY, linewidth=2, solid_capstyle="butt")
            for off, v in zip((0.22, 0.0, -0.22), ("shared", "separate", "blend"), strict=True):
                r = sub.filter(pl.col("variant") == v).row(0, named=True)
                ax.errorbar(
                    r["pr_auc"],
                    i + off,
                    xerr=[[r["pr_auc"] - r["pr_auc_lo"]], [r["pr_auc_hi"] - r["pr_auc"]]],
                    fmt="o",
                    color=VARIANT_STYLE[v][0],
                    markersize=6.5,
                    elinewidth=1.6,
                    markeredgecolor=TEXT if v == chosen else "white",
                    markeredgewidth=1.6 if v == chosen else 1,
                )
        ax.set_yticks(range(len(rows)), [f"{NAMES[lg]} · {UC_SHORT[uc]}" for uc, lg in reversed(rows)], fontsize=9)
        for y in (2.5, 5.5):
            ax.axhline(y, color="#d9d9d9", linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("PR-AUC (95% CI)", color=SUB, fontsize=9)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        _style(ax)
        ax.grid(axis="y", visible=False)
    top = _header(fig, "Which model serves which watch-list (dark ring = the model the list uses)", takeaway)
    items = [("line", GRAY, "Chance")] + [("dot", c, lab) for c, lab in VARIANT_STYLE.values()]
    _legend(fig, items, top)
    _save(fig, "use_cases.png", top)


def agreement(takeaway: str) -> None:
    """Precision of top-10 picks by badge, per task x language x film/TV."""
    a = pl.read_csv(TABLES / "agreement.csv")
    style = {
        "both agree": (TEXT, "Both models agree"),
        "shared only": (VIOLET, "Shared model only"),
        "separate only": (YELLOW, "Separate model only"),
    }
    rows = [(lg, d) for lg in ("en", "ko", "th") for d in ("film", "tv")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    for ax, (task, title) in zip(axes, TASK_TITLES.items(), strict=True):
        t = a.filter(pl.col("task") == task)
        for i, (lang, dom) in enumerate(reversed(rows)):
            for off, badge in zip((0.22, 0.0, -0.22), style, strict=True):
                r = t.filter((pl.col("lang") == lang) & (pl.col("domain") == dom) & (pl.col("badge") == badge))
                if r.height == 0 or r["picks"][0] == 0:
                    continue
                r = r.row(0, named=True)
                ax.errorbar(
                    r["precision"],
                    i + off,
                    xerr=[[r["precision"] - r["precision_lo"]], [r["precision_hi"] - r["precision"]]],
                    fmt="o",
                    color=style[badge][0],
                    markersize=6.5,
                    markeredgecolor="white",
                    elinewidth=1.6,
                )
        ax.set_yticks(range(len(rows)), [f"{NAMES[lg]} · {'TV' if d == 'tv' else 'film'}" for lg, d in reversed(rows)])
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Share of top-10 picks that came true (95% CI)", color=SUB, fontsize=9)
        ax.set_xlim(0, 1.02)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _style(ax)
        ax.grid(axis="y", visible=False)
    top = _header(fig, "The agreement badge: are picks both models make more often right?", takeaway)
    _legend(fig, [("dot", c, lab) for c, lab in style.values()], top)
    _save(fig, "agreement.png", top)


def improve(takeaway: str) -> None:
    """Paired PR-AUC gain of the improved model over the current one, 2022-2026 (95% CI)."""
    d = pl.read_csv(TABLES / "improve_diff.csv").filter(pl.col("years") == "2022-2026")
    adopt = dict(pl.read_csv(TABLES / "improve_adopt.csv").select("task", "adopt").iter_rows())
    rows = [(t, lg) for t in TASK_TITLES for lg in ("en", "ko", "th")]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for i, (task, lang) in enumerate(reversed(rows)):
        r = d.filter((pl.col("task") == task) & (pl.col("lang") == lang)).row(0, named=True)
        color = VIOLET if adopt[task] else GRAY
        ax.errorbar(
            r["pr_auc"],
            i,
            xerr=[[r["pr_auc"] - r["pr_auc_lo"]], [r["pr_auc_hi"] - r["pr_auc"]]],
            fmt="o",
            color=color,
            markersize=7,
            markeredgecolor="white",
            elinewidth=1.8,
        )
    ax.axvline(0, color=TEXT, linewidth=1)
    for y in (2.5, 5.5):
        ax.axhline(y, color="#d9d9d9", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [f"{TASK_TITLES[t]} · {NAMES[lg]}" for t, lg in reversed(rows)])
    ax.set_xlabel("PR-AUC gain over the current model, 2022–2026 (95% CI)", color=SUB, fontsize=9)
    _style(ax)
    ax.grid(axis="y", visible=False)
    top = _header(fig, "Tuning and new features: a clear gain for rise/fall, none for lasting", takeaway)
    _legend(fig, [("dot", VIOLET, "Adopted"), ("dot", GRAY, "Not adopted (current model stays)")], top)
    _save(fig, "improve.png", top)


def improve2(takeaway: str) -> None:
    """Round 2 (D32): paired PR-AUC gain over the setup in use, 2022-2026 (95% CI)."""
    d = pl.read_csv(TABLES / "improve2_diff.csv").filter(pl.col("years") == "2022-2026")
    labels = {
        "rise_7": "Rise, 7 days: 3 seeds vs round 1",
        "rise_30": "Rise, 30 days: 3 seeds vs round 1",
        "lasting": "Lasting: + weekly rhythm vs current",
    }
    rows = [(t, lg) for t in labels for lg in ("en", "ko", "th")]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for i, (task, lang) in enumerate(reversed(rows)):
        r = d.filter((pl.col("task") == task) & (pl.col("lang") == lang)).row(0, named=True)
        color = VIOLET if r["pr_auc_lo"] > 0 else GRAY
        ax.errorbar(
            r["pr_auc"],
            i,
            xerr=[[r["pr_auc"] - r["pr_auc_lo"]], [r["pr_auc_hi"] - r["pr_auc"]]],
            fmt="o",
            color=color,
            markersize=7,
            markeredgecolor="white",
            elinewidth=1.8,
        )
    ax.axvline(0, color=TEXT, linewidth=1)
    for y in (2.5, 5.5):
        ax.axhline(y, color="#d9d9d9", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [f"{labels[t]} · {NAMES[lg]}" for t, lg in reversed(rows)], fontsize=9)
    ax.set_xlabel("PR-AUC gain, 2022–2026 (95% CI)", color=SUB, fontsize=9)
    _style(ax)
    ax.grid(axis="y", visible=False)
    top = _header(fig, "Round 2: small gains, none clear in all three languages", takeaway)
    _legend(fig, [("dot", VIOLET, "CI above zero"), ("dot", GRAY, "CI includes zero")], top)
    _save(fig, "improve2.png", top)
