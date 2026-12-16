"""The weekly predictions job (Checkpoint 4).

    trendpulse weekly        (run on Tuesdays or later: the daily dump for Monday appears on Tuesday)

1. data      newest daily pageview dumps -> archive -> silver pageviews and top-1,000 lists;
             recent edits from the recent-changes feed
2. rebuild   labels and features with the SAME code as the backtest, with the period extended
             to the newest day. They go to data/live/gold (TRENDPULSE_GOLD), so the Checkpoint 3
             files stay untouched. Only rows from LOOKBACK_DAYS back are kept; features still see
             all history.
3. predict   for the newest Monday t: P(rise in 7 / 30 days) for every eligible article, with the
             shared, film-only and TV-only final models (live/final_models.py), and P(lasting) for
             trends that reached day 7 within the lookback.
4. score     every earlier prediction whose outcome is now known: precision of the top 10 and
             PR-AUC per list and language (the live track record).
5. publish   data/live/out/: predictions/, track_record.parquet, picks.parquet, status.json.
             The GitHub Actions workflow uploads that folder to the `live` release; the dashboard
             reads it from there.

Every prediction is stored when it is made and never changed, so the track record is out-of-sample.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from pathlib import Path

import polars as pl
from sklearn.metrics import average_precision_score

from trendpulse import paths
from trendpulse.config import Scope, scope

log = logging.getLogger(__name__)

LIVE = paths.DATA / "live"
LIVE_GOLD = LIVE / "gold"
OUT = Path(os.environ.get("TRENDPULSE_LIVE_OUT", LIVE / "out"))
PRED = OUT / "predictions"
LOOKBACK_DAYS = 120
K = 10
HORIZONS = (7, 30)
SHOW_COLS = ["lang", "page_id", "qid", "domain", "date"]


def live_scope(last: dt.date, cfg: Scope | None = None) -> Scope:
    cfg = cfg or scope()
    return cfg.model_copy(update={"period": cfg.period.model_copy(update={"end": last})})


def last_monday(day: dt.date) -> dt.date:
    return day - dt.timedelta(days=day.weekday())


# ---------------------------------------------------------------- 1. data
def _months_after(start: dt.date, end: dt.date) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def update_data(today: dt.date | None = None) -> dt.date:
    """Step 1. Returns the newest day with pageviews."""
    from trendpulse.ingest import dumps, pageviews
    from trendpulse.live import daily_dumps, recent_edits

    base = scope()
    last = daily_dumps.update(base, today)  # also writes the live months' top-1,000 lists
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet")
    for y, m in _months_after(base.period.end + dt.timedelta(days=1), last):
        archive = paths.archive_partition(y, m) / dumps.SUCCESS
        marker = paths.PAGEVIEWS / f"_built_{y:04d}-{m:02d}"
        if marker.exists() and marker.stat().st_mtime >= archive.stat().st_mtime:
            continue
        n = pageviews.build_month(y, m, ent)
        marker.write_text(str(n))
        log.info("silver pageviews %d-%02d: %d rows", y, m, n)
    recent_edits.update(last, base)
    return last


# ---------------------------------------------------------------- 2. rebuild
def rebuild(last: dt.date) -> None:
    from trendpulse.features import build as features
    from trendpulse.features import extra
    from trendpulse.labels import build as labels

    LIVE_GOLD.mkdir(parents=True, exist_ok=True)
    same = paths.GOLD.exists() and os.path.samefile(paths.GOLD, LIVE_GOLD)
    assert same, "run through `trendpulse weekly`, which sets TRENDPULSE_GOLD (never overwrite data/gold)"
    cfg = live_scope(last)
    since = last_monday(last) - dt.timedelta(days=LOOKBACK_DAYS)
    t0 = time.monotonic()
    labels.build_all(cfg)
    features.build_all(cfg, since=since)
    extra.build(history_from=since - dt.timedelta(days=extra.HISTORY_DAYS))  # identical, far less memory
    log.info("live rebuild through %s (rows from %s) in %.0f s", last, since, time.monotonic() - t0)


# ---------------------------------------------------------------- 3. predict
def titles(last: dt.date) -> pl.DataFrame:
    from trendpulse.ingest.pageviews import titles as month_titles

    return pl.concat(
        [
            month_titles(lang, last.year, last.month).with_columns(pl.lit(lang).alias("lang"))
            for lang in scope().languages
        ]
    ).select("lang", "page_id", pl.col("title").str.replace_all("_", " "))


def _variants(rows: pl.DataFrame, task: str, h: int | None) -> pl.DataFrame:
    """score/prob of the shared model and of the film-only / TV-only model (as *_separate)."""
    from trendpulse.live.final_models import load

    def run(model, df: pl.DataFrame) -> pl.DataFrame:
        out = model.predict(df, h) if h else model.predict(df)
        cols = ["score", "prob"] + (["pred_change"] if h else [])
        return out.select(*SHOW_COLS, *cols)

    shared = run(load(task, "shared"), rows)
    sep = pl.concat([run(load(task, d), rows.filter(pl.col("domain") == d)) for d in ("film", "tv")])
    keys = SHOW_COLS
    return shared.rename({c: f"{c}_shared" for c in shared.columns if c not in keys}).join(
        sep.rename({c: f"{c}_separate" for c in sep.columns if c not in keys}), on=keys, how="left"
    )


def predict(last: dt.date) -> dict[str, pl.DataFrame]:
    from trendpulse.analysis.checkpoint3 import IDS
    from trendpulse.features.extra import with_extra
    from trendpulse.models.setup import in_use

    t = last_monday(last)
    names = titles(last)
    PRED.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # rise / fall: every eligible article on Monday t
    out = None
    for h in HORIZONS:
        setup = in_use(f"rise_{h}")
        rows = with_extra(
            pl.scan_parquet(paths.GOLD / "features" / "risefall.parquet").filter(pl.col("date") == t), setup.groups
        ).collect()
        p = _variants(rows.sort(IDS), f"rise_{h}", h)
        p = p.rename({c: f"{c}_{h}" for c in p.columns if c not in SHOW_COLS})
        if out is None:
            ctx = rows.select(
                *SHOW_COLS,
                (pl.col("log_avg7").exp() - 1).round(0).alias("avg7"),
                ((pl.col("growth_7").exp() - 1) * 100).round(0).alias("growth_7_pct"),
                pl.col("trending"),
            )
            out = ctx.join(p, on=SHOW_COLS, how="left")
        else:
            out = out.join(p, on=SHOW_COLS, how="left")
    assert out is not None
    rise = out.join(names, on=["lang", "page_id"], how="left").with_columns(pl.lit(last).alias("data_through"))
    rise.write_parquet(PRED / f"rise_{t.isoformat()}.parquet")

    # fad vs lasting: trends that reached day 7 within the lookback, with their current state
    setup = in_use("lasting")
    tr = with_extra(
        # trends whose day 7 is after Monday t belong to next week's predictions
        pl.scan_parquet(paths.GOLD / "features" / "trends.parquet").filter(
            pl.col("domain").is_in(["film", "tv"]) & (pl.col("date") <= t)
        ),
        setup.groups,
    ).collect()
    lasting = pl.DataFrame()
    if tr.height:
        p = _variants(tr.sort(IDS), "lasting", None)
        state = tr.select(*SHOW_COLS, "onset", "last_day", "duration", "censored", "lasting")
        lasting = (
            state.join(p, on=SHOW_COLS, how="left")
            .join(names, on=["lang", "page_id"], how="left")
            .with_columns(pl.lit(t).alias("pred_date"), pl.lit(last).alias("data_through"))
        )
        lasting.write_parquet(PRED / f"lasting_{t.isoformat()}.parquet")
    log.info("predictions for %s: %d rise/fall rows, %d trends", t, rise.height, lasting.height)
    wl = watchlist(rise, lasting)
    wl = wl.join(explain(wl, t, tr), on=["task", "lang", "page_id", "date"], how="left")
    wl.write_parquet(OUT / "watchlist.parquet")
    history(wl, last).write_parquet(OUT / "history.parquet")
    return {"rise": rise, "lasting": lasting}


# plain-language names for the reasons column (the rest come from the Checkpoint 3 figures)
MORE_NAMES = {
    "log_v1": "Views on the day",
    "log_avg7": "Views, last 7 days",
    "log_avg28": "Views, last 28 days",
    "log_med28": "Typical daily views",
    "log_base": "Usual views level",
    "ep_log_peak": "First-week peak views",
    "mkt_log_avg7": "Language-wide views",
    "rel_ratio_base": "Above its usual level, vs the language",
    "trending": "Already trending",
    "hot": "Views 3x baseline today",
    "n_past_trends": "Past trends",
    "days_since_trend": "Days since last trend",
    "days_since_peak": "Days since its peak",
    "accel_7": "Growth speeding up",
    "share_nonzero_28": "Days with views, last 28",
    "month": "Time of year",
    "holiday_today": "Public holiday today",
    "xl_other_trending": "Trending in another language",
    "xl_other_trend_days_30": "Trend days in other languages",
    "xl_other_max_ratio": "Other languages vs baseline",
    "xl_other_max_growth_7": "Growth in other languages",
    "mkt_growth_7": "Language-wide growth",
    "editors_28": "Editors, last 28 days",
    "anon_share_28": "Anonymous edit share",
    "reverts_7": "Reverts, last 7 days",
    "bytes_abs_7": "Size of edits, last 7 days",
    "edit_growth": "Editing speeding up",
    "days_since_edit": "Days since last edit",
    "lang": "Language",
}


def _feature_name(f: str) -> str:
    from trendpulse.analysis.figures3 import FEATURE_NAMES

    return MORE_NAMES.get(f) or FEATURE_NAMES.get(f, f.replace("_", " "))


def explain(wl: pl.DataFrame, t: dt.date, trends: pl.DataFrame) -> pl.DataFrame:
    """Top 3 reasons (largest positive SHAP contributions of the shared model) for every watch-list row."""
    from trendpulse.features.extra import with_extra
    from trendpulse.live.final_models import load
    from trendpulse.models.lgbm import matrix, shap_values
    from trendpulse.models.setup import in_use

    out = []
    for task in wl["task"].unique().to_list():
        keys = wl.filter(pl.col("task") == task).select("lang", "page_id", "date").unique()
        if task == "lasting":
            rows = trends.join(keys, on=["lang", "page_id", "date"])
        else:
            rows = with_extra(
                pl.scan_parquet(paths.GOLD / "features" / "risefall.parquet").filter(pl.col("date") == t),
                in_use(task).groups,
            ).collect()
            rows = rows.join(keys, on=["lang", "page_id", "date"])
        if not rows.height:
            continue
        model = load(task, "shared")
        x = matrix(model.encoder.transform(rows), model.features)
        rise = getattr(model, "rise", None)
        if rise:
            sv = shap_values(rise[0], x)
        elif task == "lasting":
            sv = shap_values(model.clf, x)
        else:
            sv = shap_values(model.clf, x, n_class=3, cls=2)
        names = [_feature_name(f) for f in model.features]
        reasons = []
        for v in sv:
            top = [i for i in v.argsort()[::-1][:3] if v[i] > 0]
            reasons.append("; ".join(names[i] for i in top))
        out.append(
            rows.select("lang", "page_id", "date").with_columns(
                pl.lit(task).alias("task"), pl.Series("reasons", reasons)
            )
        )
    return (
        pl.concat(out)
        if out
        else pl.DataFrame(
            schema={"lang": pl.String, "page_id": pl.Int64, "date": pl.Date, "task": pl.String, "reasons": pl.String}
        )
    )


HISTORY_DAYS = 180


def history(wl: pl.DataFrame, last: dt.date) -> pl.DataFrame:
    """Daily (bot-cleaned) views of every watch-list article over the last HISTORY_DAYS days."""
    frames = []
    for lang in wl["lang"].unique().to_list():
        ids = wl.filter(pl.col("lang") == lang)["page_id"].unique()
        frames.append(
            pl.scan_parquet(str(paths.GOLD / "daily" / f"lang={lang}" / "*.parquet"))
            .filter(pl.col("page_id").is_in(ids.implode()) & (pl.col("date") > last - dt.timedelta(days=HISTORY_DAYS)))
            .select("page_id", "date", "views", "trending")
            .collect()
            .with_columns(pl.lit(lang).alias("lang"))
        )
    return pl.concat(frames).sort("lang", "page_id", "date")


SHOW = 50  # rows per list kept for the dashboard


def watchlist(rise: pl.DataFrame, lasting: pl.DataFrame) -> pl.DataFrame:
    """What the dashboard shows: per task x list x language, the top SHOW articles of the variant
    chosen for that list (usecase_choice.csv), with the "both agree" badge."""
    keep = ["lang", "page_id", "title", "domain", "date"]
    frames = []
    for h in HORIZONS:
        r = ranked(rise, f"rise_{h}", suffix=f"_{h}").filter(pl.col("rank") <= SHOW)
        frames.append(
            r.select(
                pl.lit(f"rise_{h}").alias("task"),
                "use_case",
                "variant",
                "rank",
                *keep,
                "prob",
                "badge",
                "avg7",
                "growth_7_pct",
                "trending",
                ((pl.col(f"pred_change_shared_{h}").exp() - 1) * 100).round(0).alias("pred_change_pct"),
            )
        )
    if lasting.height:
        r = ranked(lasting, "lasting")
        frames.append(
            r.select(
                pl.lit("lasting").alias("task"),
                "use_case",
                "variant",
                "rank",
                *keep,
                "prob",
                "badge",
                "onset",
                "last_day",
                "duration",
                pl.col("censored").alias("ongoing"),
            )
        )
    return pl.concat(frames, how="diagonal_relaxed")


# ---------------------------------------------------------------- 4. score
def _choices() -> dict[tuple[str, str, str], str]:
    from trendpulse.models.variants import load_choices

    return load_choices()


def ranked(df: pl.DataFrame, task: str, suffix: str = "") -> pl.DataFrame:
    """Per use case x language: the chosen variant's score and prob, rank, and the agreement badge.
    One row per (use case, article)."""
    from trendpulse.models.variants import USE_CASES

    choices = _choices()
    frames = []
    for uc in USE_CASES.values():
        sub = uc.rows(df)
        for lang in sub["lang"].unique().to_list():
            g = sub.filter(pl.col("lang") == lang)
            v = choices.get((task, uc.name, lang), uc.model)
            ss, sp = pl.col(f"score_shared{suffix}"), pl.col(f"score_separate{suffix}")
            ps, pp = pl.col(f"prob_shared{suffix}"), pl.col(f"prob_separate{suffix}")
            score = {"shared": ss, "separate": sp, "blend": (ss + sp) / 2}[v]
            prob = {"shared": ps, "separate": pp, "blend": (ps + pp) / 2}[v]
            g = g.with_columns(
                score.alias("score"),
                prob.alias("prob"),
                pl.lit(uc.name).alias("use_case"),
                pl.lit(v).alias("variant"),
                ss.rank("random", descending=True, seed=0).alias("_rs"),
                sp.rank("random", descending=True, seed=1).alias("_rp"),
            ).with_columns(
                pl.col("score").rank("random", descending=True, seed=2).alias("rank"),
                pl.when((pl.col("_rs") <= K) & (pl.col("_rp") <= K) & pl.lit(uc.domain is not None))
                .then(pl.lit("both agree"))
                .otherwise(None)
                .alias("badge"),
            )
            frames.append(g.drop("_rs", "_rp"))
    return pl.concat(frames, how="diagonal_relaxed")


def _metrics(g: pl.DataFrame, positive: str) -> dict:
    y = g[positive].cast(pl.Int8).to_numpy()
    top = g.filter(pl.col("rank") <= K)
    return {
        "n": g.height,
        "base_rate": float(y.mean()) if len(y) else None,
        "pr_auc": float(average_precision_score(y, g["score"].to_numpy())) if 0 < y.sum() < len(y) else None,
        "p_at_10": float(top[positive].cast(pl.Float64).mean()) if top.height else None,
    }


def first_lasting_predictions(preds: pl.DataFrame) -> pl.DataFrame:
    """Each trend's first stored prediction, kept only if it was made within a week of the trend's day 7
    (`date`) while the trend was still running (`censored` at prediction time). Trends the job first saw
    later, or that had already ended (old trends on the first run), would not be live predictions."""
    return (
        preds.sort("pred_date")
        .unique(["lang", "page_id", "onset"], keep="first")
        .filter((pl.col("pred_date") <= pl.col("date") + pl.duration(days=7)) & pl.col("censored"))
    )


def score(last: dt.date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Track record of every stored prediction whose outcome is known by `last`."""
    snaps = pl.read_parquet(paths.GOLD / "snapshots.parquet").select(
        "lang", "page_id", "date", "class_7", "class_30", "change_7", "change_30"
    )
    rows, picks = [], []
    for f in sorted(PRED.glob("rise_*.parquet")):
        d = dt.date.fromisoformat(f.stem.removeprefix("rise_"))
        pred = pl.read_parquet(f)
        for h in HORIZONS:
            if d + dt.timedelta(days=h) > last:
                continue
            df = pred.join(snaps, on=["lang", "page_id", "date"], how="inner").filter(
                pl.col(f"class_{h}").is_not_null()
            )
            df = df.with_columns((pl.col(f"class_{h}") == "RISE").alias("rose"))
            r = ranked(df, f"rise_{h}", suffix=f"_{h}")
            for (uc, lang, v), g in r.group_by("use_case", "lang", "variant"):
                rows.append(
                    {"pred_date": d, "task": f"rise_{h}", "use_case": uc, "lang": lang, "variant": v}
                    | _metrics(g, "rose")
                )
            picks.append(
                r.filter(pl.col("rank") <= K).select(
                    pl.lit(d).alias("pred_date"),
                    pl.lit(f"rise_{h}").alias("task"),
                    "use_case",
                    "lang",
                    "rank",
                    "page_id",
                    "title",
                    "domain",
                    "prob",
                    "badge",
                    "rose",
                    ((pl.col(f"change_{h}").exp() - 1) * 100).round(0).alias("actual_change_pct"),
                )
            )
    # lasting: each trend scored once, with its first stored prediction, after the outcome is known
    lf = sorted(PRED.glob("lasting_*.parquet"))
    if lf:
        eps = pl.read_parquet(paths.GOLD / "episodes.parquet").select(
            "lang", "page_id", "onset", pl.col("lasting").alias("outcome")
        )
        first = first_lasting_predictions(pl.concat([pl.read_parquet(f) for f in lf], how="diagonal_relaxed"))
        done = first.join(eps, on=["lang", "page_id", "onset"]).filter(pl.col("outcome").is_not_null())
        if done.height:
            # pooled over every resolved trend: PR-AUC and base rate (a weekly top 10 has too few trends)
            r = ranked(done, "lasting")
            for (uc, lang, v), g in r.group_by("use_case", "lang", "variant"):
                m = _metrics(g, "outcome") | {"p_at_10": None}
                rows.append(
                    {"pred_date": g["pred_date"].max(), "task": "lasting", "use_case": uc, "lang": lang, "variant": v}
                    | m
                )
    track = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
    pk = pl.concat(picks, how="diagonal_relaxed") if picks else pl.DataFrame()
    return track, pk


# ---------------------------------------------------------------- 5. publish
def limit_duckdb() -> None:
    """Cap every DuckDB connection of this process at TRENDPULSE_DUCKDB_MEMORY / _THREADS, if set.
    DuckDB otherwise takes 80% of the machine's memory and keeps it after a query, which leaves too
    little for Polars and LightGBM on a 16 GB GitHub runner. Queries that need more spill to disk."""
    import duckdb

    limits = {
        k: v
        for k, v in {
            "memory_limit": os.environ.get("TRENDPULSE_DUCKDB_MEMORY"),
            "threads": os.environ.get("TRENDPULSE_DUCKDB_THREADS"),
        }.items()
        if v
    }
    if not limits or getattr(duckdb.connect, "_trendpulse_limited", False):
        return
    connect = duckdb.connect

    def limited(database: str = ":memory:", read_only: bool = False, config: dict | None = None):
        return connect(database, read_only=read_only, config={**limits, **(config or {})})

    limited._trendpulse_limited = True  # type: ignore[attr-defined]
    duckdb.connect = limited
    log.info("duckdb limited to %s", limits)


def run(skip_data: bool = False, today: dt.date | None = None) -> dict:
    t0 = time.monotonic()
    limit_duckdb()
    if skip_data:
        from trendpulse.live.daily_dumps import DAYS

        last = max(dt.date.fromisoformat(f.stem.removeprefix("date=")) for f in DAYS.glob("date=*.parquet"))
    else:
        last = update_data(today)
    rebuild(last)
    preds = predict(last)
    track, picks = score(last)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in (("track_record", track), ("picks", picks)):
        if df.height:
            df.write_parquet(OUT / f"{name}.parquet")
        else:
            (OUT / f"{name}.parquet").unlink(missing_ok=True)  # nothing scored yet: no stale file
    from trendpulse.live.final_models import MODELS

    status = {
        "prediction_date": last_monday(last).isoformat(),
        "data_through": last.isoformat(),
        "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "rise_rows": preds["rise"].height,
        "trend_rows": preds["lasting"].height,
        "scored_predictions": track.height,
        "models": json.loads((MODELS / "models.json").read_text()),
        "seconds": round(time.monotonic() - t0),
    }
    (OUT / "status.json").write_text(json.dumps(status, indent=2, default=str))
    log.info("weekly run done: %s", {k: v for k, v in status.items() if k != "models"})
    return status
