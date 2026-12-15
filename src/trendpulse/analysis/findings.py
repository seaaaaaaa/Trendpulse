"""Checkpoint 3 (part 3): findings.

1. Lead-lag   which language trends first? Same Wikidata item trending in two languages within
              LAG_WINDOW days; lag = onset(B) - onset(A). Both articles must have existed for
              at least 30 days before the earlier onset (a missing article cannot trend).
              95% CIs: bootstrap over items (QIDs).
2. DiD        does a film's sequel release lift views of the earlier film? Stacked
              event-study difference-in-differences; controls = films with no sequel link,
              same language, matched on pre-period views. Placebo = the same design with the
              event date moved one year earlier. CIs: bootstrap over events.
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import polars as pl

from trendpulse import paths
from trendpulse.config import REPO_ROOT

log = logging.getLogger(__name__)
OUT = REPO_ROOT / "reports" / "checkpoint3"
LANGS = ("en", "ko", "th")
LAG_WINDOW = 30
MIN_AGE_BEFORE = 30
N_BOOT = 1000

# origin of the production (Wikidata country of origin / original language)
KOREA, THAILAND = ("Q884",), ("Q869",)
KOREAN, THAI = ("Q9176",), ("Q9217",)
US, ENGLISH = ("Q30",), ("Q1860",)


def _origin() -> pl.Expr:
    c, lang = pl.col("country"), pl.col("original_language")
    return (
        pl.when(c.is_in(KOREA) | lang.is_in(KOREAN))
        .then(pl.lit("Korean"))
        .when(c.is_in(THAILAND) | lang.is_in(THAI))
        .then(pl.lit("Thai"))
        .when(c.is_in(US) | lang.is_in(ENGLISH))
        .then(pl.lit("US / English"))
        .otherwise(pl.lit("Other"))
        .alias("origin")
    )


def shared_trends() -> pl.DataFrame:
    """One row per (qid, language pair) match: the closest onset in B for each episode in A."""
    tr = (
        pl.read_parquet(
            paths.GOLD / "features" / "trends.parquet",
            columns=["lang", "page_id", "qid", "domain", "onset", "page_age_days", "country", "original_language"],
        )
        .filter(pl.col("domain").is_in(["film", "tv"]))
        .with_columns((pl.col("page_age_days") - 6).alias("age_at_onset"))  # features are read at onset + 6
    )
    rows = []
    for a, b in (("en", "ko"), ("en", "th"), ("ko", "th")):
        cols_a = ["qid", "domain", "country", "original_language", "onset", "age_at_onset"]
        ea = tr.filter(pl.col("lang") == a).select(cols_a).rename({"onset": "onset_a", "age_at_onset": "age_a"})
        eb = tr.filter(pl.col("lang") == b).select(
            "qid", pl.col("onset").alias("onset_b"), pl.col("age_at_onset").alias("age_b")
        )
        m = (
            ea.join(eb, on="qid")
            .with_columns((pl.col("onset_b") - pl.col("onset_a")).dt.total_days().alias("lag"))
            .filter(pl.col("lag").abs() <= LAG_WINDOW)
        )
        # each A episode keeps its closest B episode, and each B episode is used once
        m = (
            m.sort(pl.col("lag").abs(), "qid", "onset_a", "onset_b")
            .unique(["qid", "onset_a"], keep="first", maintain_order=True)
            .unique(["qid", "onset_b"], keep="first", maintain_order=True)
        )
        # the later article must have existed MIN_AGE_BEFORE days before the earlier onset
        first = pl.min_horizontal("onset_a", "onset_b")
        m = m.filter(
            (pl.col("age_a") - (pl.col("onset_a") - first).dt.total_days() >= MIN_AGE_BEFORE)
            & (pl.col("age_b") - (pl.col("onset_b") - first).dt.total_days() >= MIN_AGE_BEFORE)
        )
        rows.append(m.with_columns(pl.lit(a).alias("lang_a"), pl.lit(b).alias("lang_b")))
    return pl.concat(rows).with_columns(_origin(), pl.format("{} vs {}", "lang_a", "lang_b").alias("pair"))


def _boot_by_qid(df: pl.DataFrame, rng: np.random.Generator) -> dict[str, float]:
    """Median lag, share where A leads / same day / B leads; 95% CI by resampling QIDs."""
    qids = df["qid"].unique().sort().to_numpy()
    idx = {q: i for i, q in enumerate(qids)}
    gid = np.array([idx[q] for q in df["qid"].to_list()])
    lag = df["lag"].to_numpy()

    def stats(w: np.ndarray) -> np.ndarray:
        ww = w[gid]
        order = np.argsort(lag)
        cw = np.cumsum(ww[order])
        med = lag[order][np.searchsorted(cw, cw[-1] / 2)]
        tot = ww.sum()
        return np.array(
            [
                med,
                (ww * (lag > 0)).sum() / tot,
                (ww * (lag == 0)).sum() / tot,
                (ww * (lag < 0)).sum() / tot,
                (ww * lag).sum() / tot,
            ]
        )

    point = stats(np.ones(len(qids)))
    boots = np.array([stats(rng.multinomial(len(qids), np.full(len(qids), 1 / len(qids)))) for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["median_lag", "share_a_first", "share_same_day", "share_b_first", "mean_lag"]
    out: dict[str, float] = {"matches": float(len(df)), "titles": float(len(qids))}
    for i, n in enumerate(names):
        out[n], out[f"{n}_lo"], out[f"{n}_hi"] = float(point[i]), float(lo[i]), float(hi[i])
    return out


def lead_lag() -> tuple[pl.DataFrame, pl.DataFrame]:
    m = shared_trends()
    rng = np.random.default_rng(0)
    rows = []
    for (pair, a, b), g in m.group_by("pair", "lang_a", "lang_b", maintain_order=True):
        for origin in ("all", "Korean", "Thai", "US / English", "Other"):
            sub = g if origin == "all" else g.filter(pl.col("origin") == origin)
            for domain in ("all", "film", "tv"):
                s = sub if domain == "all" else sub.filter(pl.col("domain") == domain)
                if s.height >= 20:
                    rows.append(
                        {
                            "pair": pair,
                            "lang_a": a,
                            "lang_b": b,
                            "origin": origin,
                            "domain": domain,
                            **_boot_by_qid(s, rng),
                        }
                    )
    log.info("lead-lag: %d matched trend pairs", m.height)
    return pl.DataFrame(rows), m.select("pair", "qid", "domain", "origin", "onset_a", "onset_b", "lag")


# ---------------------------------------------------------------- difference-in-differences
WEEKS = (-12, 11)  # event-time window, in weeks; week 0 contains the sequel's trend onset
REF = (-12, -9)  # reference weeks (matching + baseline)
LONG = (-64, -13)  # long-run level, used for matching only
BUSY_WEEKS = 26  # controls: franchise films with no franchise event within this many weeks
PERIODS = {
    "pre-trend check (weeks -8..-5)": (-8, -5),
    "build-up (weeks -4..-1)": (-4, -1),
    "effect (weeks 0..3)": (0, 3),
    "later (weeks 4..11)": (4, 11),
}
N_CONTROLS = 5
CONTROL_POOL = 20_000  # candidate control films per language (seeded sample)
PLACEBO_SHIFT = 364  # days (52 weeks: same weekday)
DATA_START, DATA_END = dt.date(2020, 1, 1), dt.date(2026, 11, 30)


def did_events() -> pl.DataFrame:
    """(lang, page_id of the earlier film, sequel page_id, event_week). Event = first trend onset
    of the sequel's article in that language; the earlier film must have its own article."""
    from trendpulse.ingest.wikidata import fetch_follows

    follows = fetch_follows()
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("domain") == "film")
    episodes = pl.read_parquet(paths.GOLD / "episodes.parquet").filter(pl.col("domain") == "film")
    first_onset = episodes.group_by("lang", "page_id").agg(pl.col("onset").min())
    seq = ent.join(follows, on="qid").join(first_onset, on=["lang", "page_id"]).rename({"page_id": "sequel_page"})
    prev = ent.select("lang", pl.col("qid").alias("prev_qid"), pl.col("page_id").alias("prev_page"))
    ev = seq.join(prev, on=["lang", "prev_qid"]).with_columns(pl.col("onset").dt.truncate("1w").alias("event_week"))
    lo = DATA_START + dt.timedelta(weeks=-WEEKS[0] + 1)
    hi = DATA_END - dt.timedelta(weeks=WEEKS[1] + 1)
    ev = ev.filter(pl.col("event_week").is_between(lo, hi))
    return (
        ev.select("lang", "prev_page", "sequel_page", "qid", "prev_qid", "event_week")
        .sort("lang", "event_week", "prev_page", "sequel_page")
        .unique(["lang", "prev_page", "event_week"], keep="first", maintain_order=True)
    )


def weekly_views(lang: str, pages: list[int]) -> pl.DataFrame:
    """(page_id, week, y = log(1 + mean daily views)) for the given pages, Monday weeks."""
    return (
        pl.scan_parquet(paths.GOLD / "daily" / f"lang={lang}" / "*.parquet")
        .select("page_id", "date", "views")
        .filter(pl.col("page_id").is_in(pages))
        .group_by("page_id", pl.col("date").dt.truncate("1w").alias("week"))
        .agg(pl.col("views").mean().log1p().alias("y"), pl.len().alias("days"))
        .filter(pl.col("days") == 7)
        .drop("days")
        .collect()
    )


def _event_panel(
    ev: pl.DataFrame, wk: pl.DataFrame, pool: pl.DataFrame, shift_days: int, busy: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Per event: treated and matched-control mean y in each event week -> D(k) (DiD vs REF).
    busy: (page_id, busy_week) of franchise events; a control is skipped if it has one within
    BUSY_WEEKS of the (possibly shifted) event week."""
    ev = ev.with_columns((pl.col("event_week") - pl.duration(days=shift_days)).alias("ew")).with_row_index("event")
    ev = ev.filter(pl.col("ew") + pl.duration(weeks=LONG[0]) >= DATA_START)
    rel = pl.int_ranges(WEEKS[0], WEEKS[1] + 1)
    grid = (
        ev.select("event", "ew", "prev_page", k=rel)
        .explode("k")
        .with_columns((pl.col("ew") + pl.duration(weeks=pl.col("k"))).alias("week"))
    )
    treat = grid.join(wk, left_on=["prev_page", "week"], right_on=["page_id", "week"], how="left").rename({"y": "y_t"})
    # matching on two levels, both before the pre-trend check weeks:
    #   ref  = mean y over the reference weeks (-12..-9)
    #   long = mean y over weeks LONG (-64..-13), so controls aren't picked on a short-lived high
    #          (matching on the reference weeks alone made controls revert downward afterwards)
    lv = wk.sort("page_id", "week").with_columns(
        pl.col("y").rolling_mean_by("week", f"{REF[1] - REF[0] + 1}w").over("page_id").alias("ref"),
        pl.col("y").rolling_mean_by("week", f"{LONG[1] - LONG[0] + 1}w").over("page_id").alias("long"),
    )
    at = ev.select(
        "event",
        "prev_page",
        "sequel_page",
        (pl.col("ew") + pl.duration(weeks=REF[1])).alias("w_ref"),
        (pl.col("ew") + pl.duration(weeks=LONG[1])).alias("w_long"),
    )

    def levels(pages: pl.DataFrame) -> pl.DataFrame:
        r = pages.join(lv.select("page_id", pl.col("week").alias("w_ref"), "ref"), on=["page_id", "w_ref"])
        lg = pages.join(lv.select("page_id", pl.col("week").alias("w_long"), "long"), on=["page_id", "w_long"])
        return r.join(lg.select("event", "page_id", "long"), on=["event", "page_id"]).drop_nulls(["ref", "long"])

    t_lv = levels(at.select("event", pl.col("prev_page").alias("page_id"), "w_ref", "w_long")).rename(
        {"ref": "ref_t", "long": "long_t"}
    )
    pool_lv = levels(at.select("event", "w_ref", "w_long").join(pool, how="cross")).rename(
        {"ref": "ref_c", "long": "long_c"}
    )
    matched = (
        pool_lv.join(t_lv.select("event", "ref_t", "long_t"), on="event")
        .join(at.select("event", "prev_page", "sequel_page"), on="event")
        .filter((pl.col("page_id") != pl.col("prev_page")) & (pl.col("page_id") != pl.col("sequel_page")))
    )
    if busy is not None:
        ew = ev.select("event", "ew")
        near = (
            matched.select("event", "page_id")
            .join(ew, on="event")
            .join(busy, on="page_id")
            .filter((pl.col("busy_week") - pl.col("ew")).dt.total_days().abs() <= 7 * BUSY_WEEKS)
            .select("event", "page_id")
            .unique()
        )
        matched = matched.join(near, on=["event", "page_id"], how="anti")
    matched = (
        matched.with_columns(
            ((pl.col("ref_c") - pl.col("ref_t")).abs() + (pl.col("long_c") - pl.col("long_t")).abs()).alias("dist")
        )
        .sort("event", "dist", "page_id")
        .group_by("event", maintain_order=True)
        .head(N_CONTROLS)
    )
    ctrl = (
        matched.select("event", "page_id")
        .join(grid.select("event", "k", "week"), on="event")
        .join(wk, on=["page_id", "week"], how="left")
        .group_by("event", "k")
        .agg(pl.col("y").mean().alias("y_c"), pl.col("y").count().alias("n_c"))
    )
    panel = treat.join(ctrl, on=["event", "k"]).filter(pl.col("y_t").is_not_null() & (pl.col("n_c") > 0))
    panel = panel.with_columns((pl.col("y_t") - pl.col("y_c")).alias("gap"))
    base = (
        panel.filter(pl.col("k").is_between(*REF))
        .group_by("event")
        .agg(pl.col("gap").mean().alias("gap_ref"), pl.len().alias("n_ref"))
    )
    base = base.filter(pl.col("n_ref") == REF[1] - REF[0] + 1)
    full = panel.group_by("event").len().filter(pl.col("len") == WEEKS[1] - WEEKS[0] + 1).select("event")
    return (
        panel.join(base, on="event").join(full, on="event").with_columns((pl.col("gap") - pl.col("gap_ref")).alias("D"))
    )


def _boot_events(panel: pl.DataFrame, rng: np.random.Generator) -> tuple[pl.DataFrame, list[dict[str, float]]]:
    events = panel["event"].unique().sort().to_numpy()
    wide = panel.pivot(on="k", index="event", values="D").sort("event")
    ks = [int(c) for c in wide.columns[1:]]
    m = wide.select([str(k) for k in ks]).to_numpy()
    w = rng.multinomial(len(events), np.full(len(events), 1 / len(events)), size=N_BOOT)
    boots = w @ m / len(events)
    point = m.mean(axis=0)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    study = pl.DataFrame({"k": ks, "effect": point, "lo": lo, "hi": hi})
    periods = []
    for name, (a, b) in PERIODS.items():
        cols = [i for i, k in enumerate(ks) if a <= k <= b]
        pe, pb = point[cols].mean(), boots[:, cols].mean(axis=1)
        plo, phi = np.percentile(pb, [2.5, 97.5])
        row = {"period": name, "log_effect": float(pe), "lo": float(plo), "hi": float(phi)}
        row |= {"pct_effect": float(np.expm1(pe)), "pct_lo": float(np.expm1(plo)), "pct_hi": float(np.expm1(phi))}
        periods.append(row)
    return study, periods


def did() -> dict[str, pl.DataFrame]:
    ev = did_events()
    from trendpulse.ingest.wikidata import fetch_follows

    linked = fetch_follows()
    linked_qids = pl.concat([linked["qid"], linked["prev_qid"]]).unique()
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("domain") == "film")
    rng = np.random.default_rng(0)
    studies, periods, counts = [], [], []
    for lang in LANGS:
        e = ev.filter(pl.col("lang") == lang)
        if e.height < 30:
            log.info("DiD %s: only %d events, skipped", lang, e.height)
            continue
        # controls: other franchise films (in any P155 pair), so treated and controls are alike;
        # those with a franchise event near the event week are dropped in _event_panel
        cand = ent.filter((pl.col("lang") == lang) & pl.col("qid").is_in(linked_qids.implode()))
        pool = cand.sample(min(CONTROL_POOL, cand.height), seed=0).select("page_id")
        busy = pl.concat(
            [
                e.select(pl.col(c).alias("page_id"), pl.col("event_week").alias("busy_week"))
                for c in ("prev_page", "sequel_page")
            ]
        )
        pages = pl.concat([pool["page_id"], e["prev_page"]]).unique().to_list()
        wk = weekly_views(lang, pages)
        for design, shift in (("sequel trend", 0), ("placebo (one year earlier)", PLACEBO_SHIFT)):
            panel = _event_panel(e, wk, pool, shift, busy)
            study, per = _boot_events(panel, rng)
            n = panel["event"].n_unique()
            studies.append(study.with_columns(lang=pl.lit(lang), design=pl.lit(design)))
            periods += [{"lang": lang, "design": design, "events": n, **p} for p in per]
            counts.append({"lang": lang, "design": design, "events": n, "candidate_events": e.height})
            log.info("DiD %s / %s: %d events", lang, design, n)
    return {
        "did_event_study": pl.concat(studies),
        "did_periods": pl.DataFrame(periods),
        "did_counts": pl.DataFrame(counts),
    }


def run_all() -> dict[str, pl.DataFrame]:
    out = OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    ll, matches = lead_lag()
    tables = {"leadlag": ll, "leadlag_matches": matches, **did()}
    for name, df in tables.items():
        df.write_csv(out / f"{name}.csv")
    return tables
