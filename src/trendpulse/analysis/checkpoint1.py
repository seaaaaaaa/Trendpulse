"""Checkpoint 1 numbers and figures (data ready). Writes reports/checkpoint1/figures/*.png and
returns tables; the markdown note with takeaways is written from these.

Charts: one panel per language (small multiples, each with its own y-axis: English traffic is
~100x Korean/Thai, so a shared axis would flatten two of the three lines). Palette: validated
default categorical slots 1-3; lines are direct-labelled and every figure has a table twin.
"""

from __future__ import annotations

import duckdb
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from trendpulse import paths
from trendpulse.config import REPO_ROOT

OUT = REPO_ROOT / "reports" / "checkpoint1"
FIG = OUT / "figures"
COLORS = {"en": "#257de0", "ko": "#f47230", "th": "#00b894"}
NAMES = {"en": "English", "ko": "Korean", "th": "Thai"}
TEXT, GRID = "#1f1f1f", "#e6e6e6"


def _tick(v: float, _pos: int) -> str:
    """Thousands separators for counts; keep decimals for small values (e.g. 2.5M views)."""
    return f"{v:,.0f}" if v >= 10 or v == 0 else f"{v:g}"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9c9c9c")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors="#5c5c5c", labelsize=9)
    ax.set_axisbelow(True)


def _panels(df: pl.DataFrame, x: str, y: str, title: str, ylabel: str, takeaway: str, fname: str, kind: str = "line"):
    FIG.mkdir(parents=True, exist_ok=True)
    langs = [lang for lang in ("en", "ko", "th") if lang in df["lang"].unique().to_list()]
    fig, axes = plt.subplots(len(langs), 1, figsize=(9, 2.4 * len(langs) + 0.9), sharex=True)
    for ax, lang in zip(axes if len(langs) > 1 else [axes], langs, strict=True):
        d = df.filter(pl.col("lang") == lang).sort(x)
        if kind == "line":
            ax.plot(d[x], d[y], color=COLORS[lang], linewidth=2)
        else:
            ax.bar(d[x], d[y], color=COLORS[lang], width=20)
        ax.set_title(NAMES[lang], loc="left", fontsize=10, color=TEXT, pad=4)
        ax.set_ylabel(ylabel, color="#5c5c5c", fontsize=9)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_tick))
        _style(ax)
    height = fig.get_figheight()
    top = 1 - 0.95 / height  # header band of ~0.95 in for title + takeaway
    fig.text(0.01, 1 - 0.18 / height, title, ha="left", va="top", fontsize=13, color=TEXT, fontweight="bold")
    fig.text(0.01, 1 - 0.50 / height, takeaway, ha="left", va="top", fontsize=10, color="#5c5c5c")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def monthly_views() -> pl.DataFrame:
    con = duckdb.connect()
    con.register("ent", pl.read_parquet(paths.ENTITIES / "entities.parquet").to_arrow())
    df = con.sql(f"""
        SELECT p.lang, date_trunc('month', p.date)::DATE AS month, sum(p.views) / 1e6 AS views_m
        FROM read_parquet('{paths.PAGEVIEWS}/*/*/*.parquet', hive_partitioning = true) p
        JOIN ent ON ent.lang = p.lang AND ent.page_id = p.page_id AND ent.domain IN ('film', 'tv')
        GROUP BY ALL ORDER BY 1, 2
    """).pl()
    con.close()
    return df


def eligible_per_week() -> pl.DataFrame:
    con = duckdb.connect()
    df = con.sql(f"""
        SELECT lang, date_trunc('week', date)::DATE AS week,
               sum(eligible::INT) / count(DISTINCT date) AS eligible_per_day
        FROM read_parquet('{paths.GOLD}/daily/*/*.parquet', hive_partitioning = true)
        GROUP BY ALL HAVING sum(eligible::INT) > 0 ORDER BY 1, 2
    """).pl()
    con.close()
    return df


def onsets_per_month() -> pl.DataFrame:
    ep = pl.read_parquet(paths.GOLD / "episodes.parquet").filter(pl.col("domain").is_in(["film", "tv"]))
    return ep.group_by("lang", pl.col("onset").dt.truncate("1mo").alias("month")).agg(pl.len().alias("onsets"))


def episode_summary() -> pl.DataFrame:
    ep = pl.read_parquet(paths.GOLD / "episodes.parquet").filter(pl.col("domain").is_in(["film", "tv"]))
    return (
        ep.group_by("lang", "domain")
        .agg(
            pl.len().alias("trends"),
            pl.col("duration").median().alias("median_days"),
            (pl.col("lasting") == True).mean().round(3).alias("share_lasting"),  # noqa: E712
            pl.col("lasting").is_null().mean().round(3).alias("share_unknown"),
            pl.col("censored").mean().round(3).alias("share_censored"),
        )
        .sort("lang", "domain")
    )


def risefall_balance() -> pl.DataFrame:
    sn = pl.read_parquet(paths.GOLD / "snapshots.parquet").filter(pl.col("domain").is_in(["film", "tv"]))
    return (
        sn.unpivot(index=["lang"], on=["class_7", "class_30"], variable_name="horizon", value_name="cls")
        .drop_nulls("cls")
        .group_by("lang", "horizon", "cls")
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("lang", "horizon")).round(3).alias("share"))
        .sort("lang", "horizon", "cls")
    )


def make() -> dict[str, pl.DataFrame]:
    mv = monthly_views()
    el = eligible_per_week()
    on = onsets_per_month()
    return {
        "monthly_views": mv,
        "eligible": el,
        "onsets": on,
        "episodes": episode_summary(),
        "risefall": risefall_balance(),
    }


def draw(tables: dict[str, pl.DataFrame], takeaways: dict[str, str]) -> None:
    _panels(
        tables["monthly_views"],
        "month",
        "views_m",
        "Film & TV attention on Wikipedia, 2020–2026",
        "views / month (M)",
        takeaways["monthly_views"],
        "monthly_views.png",
    )
    _panels(
        tables["eligible"],
        "week",
        "eligible_per_day",
        "Articles eligible for prediction each day",
        "eligible articles",
        takeaways["eligible"],
        "eligible.png",
    )
    _panels(
        tables["onsets"],
        "month",
        "onsets",
        "New trends per month (film & TV)",
        "trend onsets",
        takeaways["onsets"],
        "onsets.png",
        kind="bar",
    )
