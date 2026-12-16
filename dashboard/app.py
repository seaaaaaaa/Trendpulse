"""TrendPulse dashboard: which films and TV series are about to trend on English, Korean and Thai Wikipedia.

Run locally:   uv run --group dashboard streamlit run dashboard/app.py
Data: the weekly job's output (status.json, watchlist.parquet, track_record.parquet, picks.parquet).
It is read from data/live/out when that folder exists, else from the `live` GitHub release
(override with TRENDPULSE_LIVE_SOURCE, a folder or a URL ending in /).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from urllib.parse import quote

import altair as alt
import polars as pl
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "live" / "out"
RELEASE = "https://github.com/seaaaaaaa/Trendpulse/releases/download/live/"
TABLES = ROOT / "reports" / "checkpoint3" / "tables"
FIGURES = ROOT / "reports" / "checkpoint3" / "figures"

LANGS = {"en": "English", "ko": "Korean", "th": "Thai"}
LISTS = {"all_titles": "Films and TV together", "top_films": "Films only", "top_tv": "TV series only"}
TASKS = {"rise_7": "next 7 days", "rise_30": "next 30 days"}
FILM, TV, GREY = "#257de0", "#f47230", "#8c8c8c"  # dataviz reference palette, slots 1-2

st.set_page_config(page_title="TrendPulse", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- data
def _source() -> str:
    src = os.environ.get("TRENDPULSE_LIVE_SOURCE")
    if src:
        return src
    return str(LOCAL) if (LOCAL / "status.json").exists() else RELEASE


@st.cache_data(ttl=3600, show_spinner=False)
def _bytes(name: str) -> bytes | None:
    src = _source()
    if src.startswith("http"):
        r = requests.get(src + name, timeout=60)
        return r.content if r.status_code == 200 else None
    f = Path(src) / name
    return f.read_bytes() if f.exists() else None


def table(name: str) -> pl.DataFrame:
    b = _bytes(name)
    return pl.read_parquet(io.BytesIO(b)) if b else pl.DataFrame()


def status() -> dict:
    b = _bytes("status.json")
    return json.loads(b) if b else {}


@st.cache_data(show_spinner=False)
def backtest() -> pl.DataFrame:
    """Backtest precision of the top 10 and PR-AUC for each list's chosen variant (2022-2026)."""
    m = pl.read_csv(TABLES / "usecase_metrics.csv")
    c = pl.read_csv(TABLES / "usecase_choice.csv").select("task", "use_case", "lang", pl.col("choice").alias("variant"))
    return m.join(c, on=["task", "use_case", "lang", "variant"]).select(
        "task", "use_case", "lang", "pr_auc", "prevalence", "precision_at_k"
    )


def wiki(lang: str, title: str | None) -> str | None:
    return f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}" if title else None


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.0%}"


def views_chart(rows: pl.DataFrame, lang: str, key: str) -> None:
    """Daily views of one chosen title over the last 180 days, trend days marked."""
    hist = table("history.parquet")
    if not rows.height or not hist.height:
        return
    options = dict(zip(rows["title"].fill_null("?").to_list(), rows["page_id"].to_list(), strict=False))
    pick = st.selectbox("Views history", list(options), key=f"{key}_hist")
    if pick not in options:  # the list changed under the picker
        return
    h = hist.filter((pl.col("lang") == lang) & (pl.col("page_id") == options[pick]))
    if not h.height:
        return
    df = h.with_columns(pl.when(pl.col("trending")).then(pl.lit("trending")).otherwise(pl.lit("normal")).alias("state"))
    base = alt.Chart(df.to_pandas()).encode(x=alt.X("date:T", title=None))
    line = base.mark_line(strokeWidth=2, color=FILM).encode(
        y=alt.Y("views:Q", title="Daily views"),
        tooltip=[alt.Tooltip("date:T", title="Day"), alt.Tooltip("views:Q", title="Views", format=",")],
    )
    marks = (
        base.transform_filter(alt.datum.state == "trending")
        .mark_point(size=40, filled=True, color=TV)
        .encode(y="views:Q", tooltip=[alt.Tooltip("date:T", title="Trending on"), alt.Tooltip("views:Q", format=",")])
    )
    st.altair_chart((line + marks).properties(height=220), width="stretch")
    st.caption("Orange dots: days the article was trending (7-day views at least 3x its usual level).")


@st.cache_data(show_spinner=False)
def km_curves() -> pl.DataFrame:
    return pl.read_csv(TABLES / "survival_km_curves.csv")


def expected_days(lang: str, domain: str, so_far: int) -> int | None:
    """Median total length of trends like this one (same language, film/TV) that have already lasted
    `so_far` days: the first day where the Kaplan-Meier survival drops below half of S(so_far)."""
    km = km_curves().filter((pl.col("lang") == lang) & (pl.col("domain") == domain)).sort("day")
    if not km.height:
        return None
    at = km.filter(pl.col("day") <= so_far)
    s0 = at["survival"][-1] if at.height else 1.0
    after = km.filter((pl.col("day") > so_far) & (pl.col("survival") <= s0 / 2))
    return int(after["day"][0]) if after.height else None


# ---------------------------------------------------------------- page
s = status()
st.title("TrendPulse")
st.caption(
    "Which films and TV series are about to get much more attention on English, Korean and Thai Wikipedia. "
    "Predictions come from LightGBM models trained on Wikipedia pageviews from 2020 to 2026 and are updated "
    "every week."
)
if not s:
    st.warning("No predictions published yet. Run `uv run trendpulse weekly` (see the README).")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Predictions for", s["prediction_date"])
c2.metric("Data through", s["data_through"])
c3.metric("Articles scored this week", f"{s['rise_rows']:,}")

wl = table("watchlist.parquet")
tab_watch, tab_trends, tab_record, tab_findings, tab_about = st.tabs(
    ["Watch-list", "Live trends", "Track record", "Findings", "How it works"]
)

# ---------------------------------------------------------------- watch-list
with tab_watch:
    f1, f2, f3 = st.columns(3)
    lang = f1.selectbox("Wikipedia", list(LANGS), format_func=LANGS.get, key="wl_lang")
    task = f2.selectbox("Rise in the", list(TASKS), format_func=TASKS.get, key="wl_task")
    uc = f3.selectbox("List", list(LISTS), format_func=LISTS.get, key="wl_list")
    rows = wl.filter((pl.col("task") == task) & (pl.col("use_case") == uc) & (pl.col("lang") == lang)).sort("rank")
    bt = backtest().filter((pl.col("task") == task) & (pl.col("use_case") == uc) & (pl.col("lang") == lang))
    if bt.height:
        b = bt.row(0, named=True)
        st.markdown(
            f"A **rise** means average daily views over the {TASKS[task]} are at least 1.5× the last 7 days. "
            f"Usually {pct(b['prevalence'])} of articles rise. In the 2022–2026 backtest, "
            f"**{pct(b['precision_at_k'])} of this list's weekly top 10 rose**."
        )
    show = rows.head(20).select(
        "rank",
        "title",
        pl.struct("title").map_elements(lambda r, lg=lang: wiki(lg, r["title"]), return_dtype=pl.String).alias("link"),
        pl.when(pl.col("domain") == "tv").then(pl.lit("TV")).otherwise(pl.lit("Film")).alias("type"),
        (pl.col("prob").clip(0.01, 0.99) * 100).round(0).alias("chance"),
        pl.col("avg7").cast(pl.Int64).alias("views_per_day"),
        pl.col("growth_7_pct").alias("change_7d"),
        pl.col("badge").fill_null(""),
        pl.col("reasons").fill_null("") if "reasons" in rows.columns else pl.lit("").alias("reasons"),
    )
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "title": "Title",
            "type": "Type",
            "chance": st.column_config.ProgressColumn(
                "Chance of rising", format="%d%%", min_value=0, max_value=100, help="Calibrated probability"
            ),
            "views_per_day": st.column_config.NumberColumn("Views/day (last 7 days)", format="localized"),
            "change_7d": st.column_config.NumberColumn("Change vs a week before", format="%+d%%"),
            "badge": st.column_config.TextColumn(
                "Both models agree", help="In the top 10 of both the shared and the film-only/TV-only model"
            ),
            "reasons": st.column_config.TextColumn(
                "Top reasons", help="What pushed this prediction up most (SHAP values of the shared model)"
            ),
            "link": st.column_config.LinkColumn("Wikipedia", display_text="open"),
        },
    )
    views_chart(rows.head(20), lang, f"wl_{lang}_{task}_{uc}")  # one picker per list: no stale title
    st.caption(
        "Chance = calibrated probability: of articles given 30%, about 3 in 10 rose in the backtest "
        "(shown between 1% and 99%). "
        "Ranks use the model chosen for each list in the backtest."
    )

# ---------------------------------------------------------------- live trends
with tab_trends:
    st.markdown(
        "A **trend** starts when an article's 7-day views reach 3× its usual level. It is **lasting** if it "
        "stays up for 30 days or more, and a **fad** otherwise. After a trend's first 7 days the model "
        "estimates the chance that it lasts. Trends already past 30 days are listed last, as lasting."
    )
    t1, t2 = st.columns(2)
    lang_t = t1.selectbox("Wikipedia", list(LANGS), format_func=LANGS.get, key="tr_lang")
    only_open = t2.toggle("Ongoing trends only", value=True)
    tr = wl.filter((pl.col("task") == "lasting") & (pl.col("use_case") == "all_titles") & (pl.col("lang") == lang_t))
    if only_open and tr.height:
        tr = tr.filter(pl.col("ongoing"))
    if tr.height:
        tr = tr.with_columns(
            pl.struct("domain", "duration")
            .map_elements(lambda r, lg=lang_t: expected_days(lg, r["domain"], r["duration"]), return_dtype=pl.Int64)
            .alias("expected_total")
        ).with_columns(
            pl.col("expected_total").cast(pl.String).fill_null("—"),
            (pl.col("duration") >= 30).alias("decided"),  # already lasted 30 days: no prediction left to make
        )
        tr = tr.sort("decided", "prob", descending=[False, True])
        st.dataframe(
            tr.select(
                "title",
                pl.struct("title")
                .map_elements(lambda r, lg=lang_t: wiki(lg, r["title"]), return_dtype=pl.String)
                .alias("link"),
                pl.when(pl.col("domain") == "tv").then(pl.lit("TV")).otherwise(pl.lit("Film")).alias("type"),
                "onset",
                pl.col("duration").alias("days_so_far"),
                pl.when(pl.col("decided"))
                .then(None)
                .otherwise((pl.col("prob").clip(0.01, 0.99) * 100).round(0))
                .alias("chance_lasting"),
                pl.when(pl.col("decided"))
                .then(pl.lit("Lasting: 30+ days"))
                .when(pl.col("ongoing"))
                .then(pl.lit("Running"))
                .otherwise(pl.lit("Ended"))
                .alias("status"),
                "expected_total",
                pl.col("reasons").fill_null("") if "reasons" in tr.columns else pl.lit("").alias("reasons"),
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "title": "Title",
                "type": "Type",
                "onset": st.column_config.DateColumn("Started"),
                "days_so_far": st.column_config.NumberColumn("Days so far"),
                "chance_lasting": st.column_config.ProgressColumn(
                    "Chance it lasts 30+ days", format="%d%%", min_value=0, max_value=100
                ),
                "status": st.column_config.TextColumn("Status"),
                "expected_total": st.column_config.TextColumn(
                    "Typical total length (days)",
                    help="Median length of past trends of the same type and language that lasted this long",
                ),
                "reasons": st.column_config.TextColumn("Top reasons"),
                "link": st.column_config.LinkColumn("Wikipedia", display_text="open"),
            },
        )
        views_chart(tr, lang_t, f"tr_{lang_t}_{only_open}")
    else:
        st.info("No trends past their first week in this window.")

    km = pl.read_csv(TABLES / "survival_km_curves.csv", try_parse_dates=True).filter(
        (pl.col("lang") == lang_t) & (pl.col("day") <= 60)
    )
    if km.height:
        st.subheader("How long trends last (2020–2026)")
        km = km.with_columns(
            pl.when(pl.col("domain") == "tv").then(pl.lit("TV")).otherwise(pl.lit("Film")).alias("type")
        )
        base = alt.Chart(km.to_pandas()).encode(
            x=alt.X("day:Q", title="Days since the trend started"),
            y=alt.Y("survival:Q", title="Share still trending", axis=alt.Axis(format="%")),
            color=alt.Color("type:N", scale=alt.Scale(domain=["Film", "TV"], range=[FILM, TV]), legend=None),
        )
        lines = base.mark_line(strokeWidth=2)
        hover = alt.selection_point(fields=["day"], nearest=True, on="pointerover", empty=False)
        points = base.mark_point(size=60, filled=True).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        rule = (
            alt.Chart(km.to_pandas())
            .mark_rule(color=GREY)
            .encode(
                x="day:Q",
                opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
                tooltip=[
                    alt.Tooltip("day:Q", title="Day"),
                    alt.Tooltip("type:N"),
                    alt.Tooltip("survival:Q", format=".0%"),
                ],
            )
            .add_params(hover)
        )
        last = km.filter(pl.col("day") == km["day"].max())
        labels = (
            alt.Chart(last.to_pandas())
            .mark_text(align="left", dx=6, fontSize=13)
            .encode(
                x="day:Q",
                y="survival:Q",
                text="type:N",
                color=alt.Color("type:N", scale=alt.Scale(domain=["Film", "TV"], range=[FILM, TV]), legend=None),
            )
        )
        st.altair_chart((lines + points + rule + labels).properties(height=300), width="stretch")
        st.caption("Kaplan–Meier curves: TV trends run longer than film trends in every language.")

# ---------------------------------------------------------------- track record
with tab_record:
    st.markdown(
        "Every week's predictions are saved when they are made and scored once the outcome is known "
        "(7 or 30 days later). Nothing here was seen by the models during training."
    )
    tk = table("track_record.parquet")
    picks = table("picks.parquet")
    if tk.height == 0:
        first = s["prediction_date"]
        st.info(f"The first live results arrive 7 days after the first prediction date ({first}).")
    else:
        r1, r2, r3 = st.columns(3)
        lang_r = r1.selectbox("Wikipedia", list(LANGS), format_func=LANGS.get, key="tk_lang")
        task_r = r2.selectbox("Rise in the", list(TASKS), format_func=TASKS.get, key="tk_task")
        uc_r = r3.selectbox("List", list(LISTS), format_func=LISTS.get, key="tk_list")
        g = tk.filter((pl.col("task") == task_r) & (pl.col("use_case") == uc_r) & (pl.col("lang") == lang_r)).sort(
            "pred_date"
        )
        bt = backtest().filter((pl.col("task") == task_r) & (pl.col("use_case") == uc_r) & (pl.col("lang") == lang_r))
        if g.height:
            m1, m2, m3 = st.columns(3)
            m1.metric("Weeks scored", g.height)
            m2.metric("Top-10 picks that rose (live)", pct(g["p_at_10"].mean()))
            if bt.height:
                m3.metric("Same list in the backtest", pct(bt["precision_at_k"][0]))
            chart = (
                alt.Chart(g.to_pandas())
                .mark_line(point=alt.OverlayMarkDef(size=64, filled=True), strokeWidth=2, color=FILM)
                .encode(
                    x=alt.X("pred_date:T", title="Prediction date"),
                    y=alt.Y(
                        "p_at_10:Q",
                        title="Top-10 picks that rose",
                        axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    tooltip=[
                        alt.Tooltip("pred_date:T", title="Week of"),
                        alt.Tooltip("p_at_10:Q", title="Top 10 that rose", format=".0%"),
                        alt.Tooltip("base_rate:Q", title="All articles that rose", format=".1%"),
                        alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".3f"),
                    ],
                )
            )
            if bt.height:
                rule = alt.Chart(bt.to_pandas()).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y="precision_at_k:Q")
                chart = chart + rule
            st.altair_chart(chart.properties(height=260), width="stretch")
            st.caption("Dashed line: the backtest average for this list.")
        p = picks.filter((pl.col("task") == task_r) & (pl.col("use_case") == uc_r) & (pl.col("lang") == lang_r))
        if p.height:
            latest = p["pred_date"].max()
            st.subheader(f"The top 10 from {latest}: what happened")
            st.dataframe(
                p.filter(pl.col("pred_date") == latest)
                .sort("rank")
                .select(
                    "rank",
                    "title",
                    (pl.col("prob").clip(0.01, 0.99) * 100).round(0).alias("chance"),
                    pl.when(pl.col("rose")).then(pl.lit("rose")).otherwise(pl.lit("did not rise")).alias("result"),
                    pl.col("actual_change_pct").alias("actual_change"),
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "rank": st.column_config.NumberColumn("#", width="small"),
                    "title": "Title",
                    "chance": st.column_config.NumberColumn("Predicted chance", format="%d%%"),
                    "result": "Result",
                    "actual_change": st.column_config.NumberColumn("Actual change in views", format="%+d%%"),
                },
            )

# ---------------------------------------------------------------- findings
with tab_findings:
    st.markdown(
        """
**What the backtest (2022–2026, five years the models never trained on) shows**

- **The weekly top 10 is right most of the time.** For English, 95% of the weekly top-10 picks rose by 1.5× or
  more within 7 days, while only 4.6% of all articles did. PR-AUC (a score over the whole ranking, where
  random guessing scores the rise rate) is 0.12 vs 0.05 for the best simple rule.
- **Titles trend first in their home language.** US titles trend on English Wikipedia about 5 days before Korean
  and Thai, and Thai titles usually trend on Thai first. Korean titles start on Korean and English together.
- **Fads vs lasting trends:** growth in the first week and being a TV series are the strongest signs that a trend
  will last. Median trend: 7 days for films, 10–12 for TV.
- **Sequels revive the original.** When a sequel starts trending, views of the earlier film about double for
  roughly four weeks (English +106%, against +12% in a placebo test a year earlier).
"""
    )
    for name, caption in [
        ("lgbm_pr_auc.png", "Model vs best simple rule, by language and horizon (PR-AUC)"),
        ("use_cases.png", "PR-AUC per watch-list for each model variant (dark ring: the variant the list uses)"),
        ("leadlag.png", "Which language trends first"),
        ("did_event_study.png", "Views of the earlier film around a sequel's trend"),
    ]:
        if (FIGURES / name).exists():
            st.image(str(FIGURES / name), caption=caption)

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(
        f"""
**Data.** Daily Wikimedia pageviews (bots removed) for every English, Korean and Thai Wikipedia article that
Wikidata lists as a film or TV series, from January 2020. Plus edit activity, Wikidata facts (genre, country,
release date) and links between languages.

**Models.** LightGBM, one model per question: rise in 7 days, rise in 30 days, and fad vs lasting. Each list uses
the model chosen in the backtest: one shared film+TV model, a film-only/TV-only pair, or their average.
The models were trained once on data up to 1 December 2026 and are not retuned, so the track record is honest.

**Every week** a GitHub Actions job downloads the new daily pageview files, rebuilds the features with the same
code the backtest used, scores every eligible article for the latest Monday and checks earlier predictions.

**Limits.** Wikipedia attention is not box office or ratings. New articles created after the Wikidata snapshot
are not covered until it is refreshed. Korean and Thai have fewer articles, so their numbers are noisier.

Models trained: {s.get("models", {}).get("trained_on", "?")}. Last run: {s.get("run_at", "?")} UTC.
Code: [github.com/seaaaaaaa/Trendpulse](https://github.com/seaaaaaaa/Trendpulse)
"""
    )
