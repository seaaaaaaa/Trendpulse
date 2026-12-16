"""Apply the DEFINITIONS.md rules to the full data, a chunk of articles at a time.

Outputs (gold/):
  daily/lang=xx/chunk=NNN.parquet  page_id, date, views, avg7, med28, base, eligible, hot, trending
  episodes.parquet                 one row per trend episode (onset, end, duration, censored, lasting)
  snapshots.parquet                Monday x eligible article rows with rise/fall targets (h = 7, 30)
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import shutil

import duckdb
import numpy as np
import polars as pl

from trendpulse import paths
from trendpulse.clean.bots import flag_bot_days
from trendpulse.config import Scope, scope
from trendpulse.labels.core import (
    add_daily_state,
    add_rise_fall_targets,
    dense_daily,
    episodes_for_article,
    label_lasting,
    open_flags,
)

log = logging.getLogger(__name__)
# articles per batch; results don't depend on it (articles are independent). The weekly job on a 16 GB
# runner uses smaller batches (TRENDPULSE_CHUNK_ARTICLES) to lower peak memory.
CHUNK_ARTICLES = int(os.environ.get("TRENDPULSE_CHUNK_ARTICLES", 4000))


def candidate_articles(lang: str, cfg: Scope) -> pl.DataFrame:
    """Modelled-domain articles that could ever be eligible: some month total >= 7 x the
    eligibility minimum (a 28-day median >= m needs >= 14 days >= m, so >= 7 such days in one
    of the two calendar months the window touches). Safe pre-filter, saves most of the work."""
    m = cfg.eligibility.min_median_views_28d[lang]
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(
        (pl.col("lang") == lang) & pl.col("domain").is_in(cfg.model_domains)
    )
    con = duckdb.connect()
    con.register("ent", ent.select("page_id").to_arrow())
    keep = con.sql(f"""
        SELECT page_id FROM (
            SELECT page_id, month, sum(views) AS total
            FROM read_parquet('{paths.PAGEVIEWS}/lang={lang}/*/*.parquet', hive_partitioning = true)
            WHERE page_id IN (SELECT page_id FROM ent)
            GROUP BY ALL
        ) GROUP BY page_id HAVING max(total) >= {7 * m}
    """).pl()
    con.close()
    return ent.join(keep, on="page_id")


def build_language(lang: str, cfg: Scope | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    cfg = cfg or scope()
    tr = cfg.trending
    min_med = cfg.eligibility.min_median_views_28d[lang]
    min_avg = tr.min_avg_views[lang]
    start, end = cfg.period.start, cfg.period.end
    first_valid = start + dt.timedelta(days=tr.baseline_days + tr.rolling_days + tr.max_gap_days + 1)

    arts = candidate_articles(lang, cfg)
    log.info("%s: %d candidate articles", lang, arts.height)
    out_dir = paths.GOLD / "daily" / f"lang={lang}"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    ids = arts["page_id"].sort().to_list()
    episodes, snaps = [], []
    con = duckdb.connect()
    for k in range(0, len(ids), CHUNK_ARTICLES):
        chunk = pl.DataFrame({"page_id": ids[k : k + CHUNK_ARTICLES]})
        con.register("chunk", chunk.to_arrow())
        views = con.sql(f"""
            SELECT page_id, date, sum(views)::INTEGER AS views,
                   sum(CASE WHEN access = 'desktop' THEN views ELSE 0 END)::INTEGER AS desktop
            FROM read_parquet('{paths.DATA}/silver/pageviews_access/lang={lang}/*/*.parquet',
                              hive_partitioning = true)
            WHERE page_id IN (SELECT page_id FROM chunk)
            GROUP BY ALL
        """).pl()
        dense = dense_daily(views, start, end).join(
            views.select("page_id", "date", "desktop"), on=["page_id", "date"], how="left"
        )
        # causal bot-spike cleaning (clean/bots.py); everything downstream uses the cleaned views
        dense = flag_bot_days(dense.with_columns(pl.col("desktop").fill_null(0)), min_avg).rename(
            {"views": "views_raw", "views_clean": "views"}
        )
        df = add_daily_state(dense, min_med, tr, min_avg)

        # episodes, sequentially per article
        in_ep = np.zeros(df.height, dtype=bool)
        offset = 0
        for (pid,), g in df.group_by(["page_id"], maintain_order=True):
            a, b, h = g["avg7"].fill_null(0).to_numpy(), g["base"].fill_null(np.inf).to_numpy(), g["hot"].to_numpy()
            dates = g["date"]
            eps = episodes_for_article(a, b, h, tr, min_avg)
            in_ep[offset : offset + g.height] = open_flags(g.height, eps, tr.max_gap_days)
            for onset, last, censored, frozen in eps:
                if dates[onset] < first_valid:
                    continue  # baseline window not fully inside the data: possibly a left-truncated trend
                duration = last - onset + 1
                episodes.append(
                    {
                        "lang": lang,
                        "page_id": pid,
                        "onset": dates[onset],
                        "last_day": dates[last],
                        "duration": duration,
                        "censored": censored,
                        "lasting": label_lasting(duration, censored, tr),
                        "base_at_onset": frozen,
                        "peak_avg7": float(a[onset : last + 1].max()),
                    }
                )
            offset += g.height
        df = df.with_columns(pl.Series("trending", in_ep))

        df.select(
            "page_id", "date", "views", "views_raw", "bot_flag", "avg7", "med28", "base", "eligible", "hot", "trending"
        ).write_parquet(out_dir / f"chunk={k // CHUNK_ARTICLES:03d}.parquet", compression="zstd")
        snap = add_rise_fall_targets(df).filter(
            (pl.col("date").dt.weekday() == 1) & pl.col("eligible") & (pl.col("date") >= first_valid)
        )
        snaps.append(
            snap.select("page_id", "date", "trending", "change_7", "change_30").with_columns(lang=pl.lit(lang))
        )
        log.info("%s: chunk %d/%d done", lang, k // CHUNK_ARTICLES + 1, -(-len(ids) // CHUNK_ARTICLES))
    con.close()

    ep = pl.DataFrame(episodes, infer_schema_length=None) if episodes else pl.DataFrame()
    sn = pl.concat(snaps) if snaps else pl.DataFrame()
    return ep, sn


def build_all(cfg: Scope | None = None) -> None:
    cfg = cfg or scope()
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").select("lang", "page_id", "qid", "domain")
    eps, snaps = [], []
    for lang in cfg.languages:
        ep, sn = build_language(lang, cfg)
        eps.append(ep)
        snaps.append(sn)
    t = 1.5
    ep = pl.concat([e for e in eps if e.height]).join(ent, on=["lang", "page_id"], how="left")
    sn = (
        pl.concat([s for s in snaps if s.height])
        .join(ent, on=["lang", "page_id"], how="left")
        .with_columns(
            [
                pl.when(pl.col(f"change_{h}") >= np.log(t))
                .then(pl.lit("RISE"))
                .when(pl.col(f"change_{h}") <= -np.log(t))
                .then(pl.lit("FALL"))
                .when(pl.col(f"change_{h}").is_not_null())
                .then(pl.lit("STABLE"))
                .alias(f"class_{h}")
                for h in (7, 30)
            ]
        )
    )
    ep.write_parquet(paths.GOLD / "episodes.parquet")
    sn.write_parquet(paths.GOLD / "snapshots.parquet")
    log.info("episodes: %d, snapshots: %d", ep.height, sn.height)
