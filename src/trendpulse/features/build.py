"""Assemble model tables from gold/daily + episodes + Wikidata.

  gold/features/risefall.parquet  Monday x eligible rows: features + change_7/30, class_7/30
  gold/features/trends.parquet    one row per trend at t = onset + 6: features + duration,
                                  censored, lasting (fad vs lasting and survival)

Cross-language signals are joined on (qid, date) from the *other* languages' articles.
Categorical metadata is kept as raw Wikidata IDs; top-k encoding is fitted inside each
backtest fold (models/), never here, so test years can't influence it.
"""

from __future__ import annotations

import datetime as dt
import logging

import duckdb
import polars as pl

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.features.core import (
    ATTENTION,
    CALENDAR,
    FAD,
    HISTORY,
    TOPLIST,
    episode_features,
    per_article_features,
)
from trendpulse.features.editing import EDITING, editing_features
from trendpulse.features.market import MARKET, add_market, daily_totals, market_features

log = logging.getLogger(__name__)

SIGNAL_COLS = ["trending", "trending_days_30", "ratio_avg7_base", "growth_7"]
CROSSLANG = [
    "xl_n_other_exist",
    "xl_other_trending",
    "xl_other_trend_days_30",
    "xl_other_max_ratio",
    "xl_other_max_growth_7",
]
METADATA = ["is_tv", "country", "original_language", "genre", "broadcaster", "days_since_release", "days_to_release"]
CATEGORICAL = ["country", "original_language", "genre", "broadcaster", "lang"]
FEATURES = ATTENTION + HISTORY + TOPLIST + EDITING + MARKET + CALENDAR + CROSSLANG + METADATA + ["lang"]


def _ensure(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Add missing feature columns as nulls (e.g. editing features before edit data exists)."""
    return df.with_columns([pl.lit(None).alias(c) for c in cols if c not in df.columns])


def _first_valid(cfg: Scope) -> dt.date:
    tr = cfg.trending
    return cfg.period.start + dt.timedelta(days=tr.baseline_days + tr.rolling_days + tr.max_gap_days + 1)


def per_language(
    lang: str, cfg: Scope, multi_lang_qids: set[str], since: dt.date | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Per-article features for the rows we need, plus cross-language signals. `since` keeps only
    model rows dated on or after it (the weekly job); the features themselves still see all history."""
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("lang") == lang)
    episodes = pl.read_parquet(paths.GOLD / "episodes.parquet").filter(pl.col("lang") == lang)
    first_valid = max(_first_valid(cfg), since) if since else _first_valid(cfg)
    top_files = list((paths.TOPLISTS / f"lang={lang}").glob("*.parquet"))
    top = (
        pl.read_parquet(top_files).select("page_id", "date", pl.col("rank").cast(pl.Int32).alias("top_rank"))
        if top_files
        else None
    )
    edits_glob = paths.DATA / "silver" / "edits" / f"lang={lang}"
    has_edits = any(edits_glob.glob("*.parquet"))
    con = duckdb.connect()
    created = (
        con.sql(f"""
            SELECT page_id, min(page_created)::DATE AS _created
            FROM read_parquet('{edits_glob}/*.parquet') GROUP BY 1
        """).pl()
        if has_edits
        else None
    )
    snaps, trend_rows, signals = [], [], []
    for f in sorted((paths.GOLD / "daily" / f"lang={lang}").glob("chunk=*.parquet")):
        daily = pl.read_parquet(f).sort("page_id", "date")
        if top is not None:
            daily = daily.join(top, on=["page_id", "date"], how="left")
        feats = per_article_features(daily, lang).join(ent.select("page_id", "qid"), on="page_id", how="left")
        if has_edits and created is not None:
            con.register("ids", daily.select("page_id").unique().to_arrow())
            edits = con.sql(f"""
                SELECT page_id, ts, editor, is_bot, is_anon, is_revert, bytes_diff
                FROM read_parquet('{edits_glob}/*.parquet') WHERE page_id IN (SELECT page_id FROM ids)
            """).pl()
            ed = editing_features(edits, daily.select("page_id", "date"), created)
            feats = feats.join(ed, on=["page_id", "date"], how="left")
        snaps.append(
            feats.filter((pl.col("date").dt.weekday() == 1) & pl.col("eligible") & (pl.col("date") >= first_valid))
        )
        ep = episodes.filter(pl.col("page_id").is_in(daily["page_id"].unique().implode()))
        if since:
            ep = ep.filter(pl.col("onset") + pl.duration(days=cfg.trending.observe_days) >= since)
        if ep.height:
            ef = episode_features(daily, ep, cfg.trending.observe_days)
            row = feats.join(ef, left_on=["page_id", "date"], right_on=["page_id", "t"])
            trend_rows.append(row.join(ep, on=["page_id", "onset"], how="left", suffix="_ep"))
        sig = feats.filter(pl.col("qid").is_in(list(multi_lang_qids)))
        signals.append((sig.filter(pl.col("date") >= since) if since else sig).select("qid", "date", *SIGNAL_COLS))
        log.info("%s: %s done", lang, f.name)
    con.close()
    cat = lambda xs: pl.concat(xs, how="diagonal_relaxed") if xs else pl.DataFrame()  # noqa: E731
    return (
        cat(snaps).with_columns(lang=pl.lit(lang)),
        cat(trend_rows).with_columns(lang=pl.lit(lang)),
        cat(signals).with_columns(lang=pl.lit(lang)),
    )


def add_crosslang(rows: pl.DataFrame, signals: pl.DataFrame, exist: pl.DataFrame) -> pl.DataFrame:
    """Signals from the same QID in the *other* languages on the same date t."""
    con = duckdb.connect()
    con.register("r", rows.select("lang", "qid", "date").unique().to_arrow())
    con.register("s", signals.to_arrow())
    con.register("e", exist.to_arrow())
    xl = con.sql("""
        SELECT r.lang, r.qid, r.date,
               (SELECT count(*) FROM e WHERE e.qid = r.qid AND e.lang <> r.lang AND e.first_seen <= r.date)
                   AS xl_n_other_exist,
               coalesce(bool_or(s.trending), false) AS xl_other_trending,
               coalesce(max(s.trending_days_30), 0) AS xl_other_trend_days_30,
               max(s.ratio_avg7_base) AS xl_other_max_ratio,
               max(s.growth_7) AS xl_other_max_growth_7
        FROM r LEFT JOIN s ON s.qid = r.qid AND s.date = r.date AND s.lang <> r.lang
        GROUP BY ALL
    """).pl()
    con.close()
    return rows.join(xl, on=["lang", "qid", "date"], how="left")


def add_metadata(rows: pl.DataFrame) -> pl.DataFrame:
    """Static Wikidata facts. Release timing only in forms knowable at t:
    days since release once it has happened; days to release only within a year ahead."""
    meta = pl.read_parquet(paths.WIKIDATA / "metadata.parquet")
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").select("qid", "domain").unique("qid")
    out = rows.drop("domain", strict=False).join(ent, on="qid", how="left").join(meta, on="qid", how="left")
    release = pl.coalesce("publication_date", "start_date")
    diff = (release - pl.col("date")).dt.total_days()
    return out.with_columns(
        (pl.col("domain") == "tv").alias("is_tv"),
        pl.when(diff <= 0).then(-diff).otherwise(None).alias("days_since_release"),
        pl.when((diff > 0) & (diff <= 365)).then(diff).otherwise(None).alias("days_to_release"),
    )


def build_all(cfg: Scope | None = None, since: dt.date | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    cfg = cfg or scope()
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("domain").is_in(cfg.model_domains))
    multi = set(ent.group_by("qid").agg(pl.col("lang").n_unique().alias("n")).filter(pl.col("n") > 1)["qid"])
    log.info("%d QIDs have articles in more than one language", len(multi))

    con = duckdb.connect()
    con.register("ent", ent.select("lang", "page_id", "qid").to_arrow())
    exist = con.sql(f"""
        SELECT ent.lang, ent.qid, min(p.date) AS first_seen
        FROM read_parquet('{paths.PAGEVIEWS}/*/*/*.parquet', hive_partitioning = true) p
        JOIN ent ON ent.lang = p.lang AND ent.page_id = p.page_id
        WHERE p.views > 0 GROUP BY ALL
    """).pl()
    con.close()

    snaps, trends, signals = [], [], []
    for lang in cfg.languages:
        s, t, g = per_language(lang, cfg, multi, since)
        snaps.append(s)
        trends.append(t)
        signals.append(g)
    sig = pl.concat([g for g in signals if g.height], how="diagonal_relaxed")

    out_dir = paths.GOLD / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = ["change_7", "change_30", "class_7", "class_30"]
    labels = pl.scan_parquet(paths.GOLD / "snapshots.parquet").select("lang", "page_id", "date", *targets)
    if since is not None:  # only rows from `since` are built; reading every label would double peak memory
        labels = labels.filter(pl.col("date") >= since)
    labels = labels.collect()

    rf = pl.concat([s for s in snaps if s.height], how="diagonal_relaxed")
    market = market_features(daily_totals(cfg.model_domains))
    rf = add_market(add_metadata(add_crosslang(rf, sig, exist)), market).join(
        labels, on=["lang", "page_id", "date"], how="inner"
    )
    ids = ["lang", "page_id", "qid", "domain", "date"]
    rf = _ensure(rf, FEATURES).select(*dict.fromkeys([*ids, *FEATURES, *targets]))
    rf.write_parquet(out_dir / "risefall.parquet")

    tr = pl.concat([t for t in trends if t.height], how="diagonal_relaxed")
    tr = add_market(add_metadata(add_crosslang(tr, sig, exist)), market)
    tr = _ensure(tr, FEATURES).select(
        *dict.fromkeys([*ids, "onset", *FEATURES, *FAD, "duration", "censored", "lasting", "last_day"])
    )
    tr.write_parquet(out_dir / "trends.parquet")
    log.info("risefall rows: %d, trend rows: %d", rf.height, tr.height)
    return rf, tr
