"""Candidate feature groups for the model-improvement experiment (D31).

Kept in their own table (gold/features/extra.parquet, keyed by lang, page_id, date) so the
experiment can add or drop each group without rebuilding the main feature tables. Every value
uses only data up to the prediction date t.

  seasonal   what the same article did in the same weeks one year earlier (t - 364 days, so the
             same weekday): ly_change_h mirrors the label change_h, measured a year ago
  access     share of views from mobile (web + app) over the last 7 and 28 days, and the shift
  franchise  film sequel / prequel links (Wikidata P155, both directions): how the related films'
             articles in the same language are doing at t, and their release dates. Only related
             articles that already had views in the 28 days before t count, so a sequel that was not
             yet announced (no article) cannot leak in.
"""

from __future__ import annotations

import datetime as dt
import logging
import shutil

import duckdb
import polars as pl

from trendpulse import paths

log = logging.getLogger(__name__)

SEASONAL = ["ly_change_7", "ly_change_30", "ly_next7_vs_now"]
ACCESS = ["mobile_share_7", "mobile_share_28", "mobile_shift"]
FRANCHISE = [
    "fr_n_related",
    "fr_trending",
    "fr_max_ratio",
    "fr_max_growth_7",
    "fr_days_to_release",
    "fr_days_since_release",
]
RHYTHM = ["wk_amp", "wk_days_to_peak", "wk_autocorr"]
LOCAL = ["local_days_to_release", "local_days_since_release", "local_has_date"]
GROUPS = {"seasonal": SEASONAL, "access": ACCESS, "franchise": FRANCHISE, "rhythm": RHYTHM, "local_release": LOCAL}
PLACE = {"en": "us", "ko": "ko", "th": "th"}  # whose release date matters for each Wikipedia
LAG = 364
MIN_VIEWS_7, MIN_VIEWS_28 = 20, 50  # below these the mobile share is too noisy: null
OUT = paths.GOLD / "features" / "extra.parquet"
ACCESS_TMP = paths.DATA / "cache" / "access_by_chunk"
KEYS = ["lang", "page_id", "date"]


def with_extra(lf: pl.LazyFrame, groups: list[str]) -> pl.LazyFrame:
    """Add the columns of the given extra groups to model rows (by lang, page_id, date)."""
    cols = [c for g in groups for c in GROUPS[g]]
    if not cols:
        return lf
    return lf.join(pl.scan_parquet(OUT).select(*KEYS, *cols), on=KEYS, how="left")


def keys() -> pl.DataFrame:
    """All rows the models use: Monday rise/fall rows and fad/lasting trend rows."""
    cols = ["lang", "page_id", "qid", "date"]
    rf = pl.scan_parquet(paths.GOLD / "features" / "risefall.parquet").select(cols)
    tr = pl.scan_parquet(paths.GOLD / "features" / "trends.parquet").select(cols)
    return pl.concat([rf, tr]).unique(KEYS).collect()


def _chunk_files(lang: str) -> list:
    return sorted((paths.GOLD / "daily" / f"lang={lang}").glob("*.parquet"))


def split_access(lang: str, history_from: dt.date | None = None) -> None:
    """Mobile and total views per page and day, written per daily chunk (one DuckDB pass)."""
    out = ACCESS_TMP / f"lang={lang}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    pages = pl.concat(
        [
            pl.scan_parquet(f).select("page_id").unique().with_columns(pl.lit(i).alias("chunk")).collect()
            for i, f in enumerate(_chunk_files(lang))
        ]
    )
    con = duckdb.connect()
    con.register("pages", pages.to_arrow())
    con.sql(f"""
        COPY (
            SELECT pages.chunk, a.page_id, a.date,
                   sum(CASE WHEN a.access <> 'desktop' THEN a.views ELSE 0 END)::INTEGER AS mobile,
                   sum(a.views)::INTEGER AS total
            FROM read_parquet('{paths.DATA}/silver/pageviews_access/lang={lang}/*/*.parquet') a
            JOIN pages USING (page_id)
            {"" if history_from is None else f"WHERE a.date >= DATE '{history_from.isoformat()}'"}
            GROUP BY ALL
        ) TO '{out}' (FORMAT parquet, PARTITION_BY (chunk))
    """)
    con.close()


def chunk_features(daily: pl.DataFrame, access: pl.DataFrame) -> pl.DataFrame:
    """Per page and day (complete date grid, sorted by page_id, date): seasonal and access
    features, plus the signals other articles' franchise features read."""
    d = daily.join(access, on=["page_id", "date"], how="left").with_columns(
        pl.col("mobile").fill_null(0), pl.col("total").fill_null(0)
    )
    by = "page_id"
    v = pl.col("views")
    d = d.with_columns(
        (v.rolling_sum(7).shift(-7).over(by) / 7).alias("_fut7"),
        (v.rolling_sum(30).shift(-30).over(by) / 30).alias("_fut30"),
        v.rolling_sum(28, min_samples=1).over(by).alias("_v28"),
        pl.col("mobile").rolling_sum(7, min_samples=1).over(by).alias("_m7"),
        pl.col("total").rolling_sum(7, min_samples=1).over(by).alias("_t7"),
        pl.col("mobile").rolling_sum(28, min_samples=1).over(by).alias("_m28"),
        pl.col("total").rolling_sum(28, min_samples=1).over(by).alias("_t28"),
    )
    a7 = pl.col("avg7") + 1
    # weekly rhythm (D32): each day's views against the trailing week, averaged over the same
    # weekday in the last 4 weeks; TV that airs weekly shows a strong 7-day cycle
    d = d.with_columns(((pl.col("views") + 1) / a7).log().alias("_r"))
    r = pl.col("_r")
    d = d.with_columns(((r + r.shift(7) + r.shift(14) + r.shift(21)) / 4).over(by).alias("_g"))
    week = pl.concat_list([pl.col("_g").shift(k).over(by) for k in range(7)])
    d = d.with_columns(
        (week.list.max() - week.list.min()).alias("wk_amp"),
        ((7 - week.list.arg_max()) % 7).cast(pl.Int8).alias("wk_days_to_peak"),
        pl.rolling_corr(r, r.shift(7), window_size=56).over(by).alias("wk_autocorr"),
    )
    d = d.with_columns(
        ((pl.col("_fut7") + 1) / a7).log().alias("_ch7"),
        ((pl.col("_fut30") + 1) / a7).log().alias("_ch30"),
    )
    share7 = pl.when(pl.col("_t7") >= MIN_VIEWS_7).then(pl.col("_m7") / pl.col("_t7"))
    share28 = pl.when(pl.col("_t28") >= MIN_VIEWS_28).then(pl.col("_m28") / pl.col("_t28"))
    return d.with_columns(
        pl.col("_ch7").shift(LAG).over(by).alias("ly_change_7"),
        pl.col("_ch30").shift(LAG).over(by).alias("ly_change_30"),
        ((pl.col("_fut7").shift(LAG).over(by) + 1) / a7).log().alias("ly_next7_vs_now"),
        share7.alias("mobile_share_7"),
        share28.alias("mobile_share_28"),
        (share7 - share28).alias("mobile_shift"),
        ((pl.col("avg7") + 1) / (pl.col("base") + 1)).log().alias("sig_ratio"),
        (a7 / (pl.col("avg7").shift(7).over(by) + 1)).log().alias("sig_growth_7"),
        (pl.col("_v28") > 0).alias("sig_exists"),
    ).select("page_id", "date", *SEASONAL, *ACCESS, *RHYTHM, "trending", "sig_ratio", "sig_growth_7", "sig_exists")


def related_pairs() -> pl.DataFrame:
    """(qid, rel_qid) for film sequel / prequel links, both directions."""
    from trendpulse.ingest.wikidata import fetch_follows

    f = fetch_follows()
    return pl.concat(
        [f.rename({"prev_qid": "rel_qid"}), f.select(pl.col("prev_qid").alias("qid"), pl.col("qid").alias("rel_qid"))]
    ).unique()


def franchise(keys_lang: pl.DataFrame, signals: pl.DataFrame, lang: str, pairs: pl.DataFrame) -> pl.DataFrame:
    """keys_lang: page_id, qid, date. signals: page_id, date, trending, sig_* for related pages."""
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("lang") == lang)
    rel_page = ent.select(pl.col("qid").alias("rel_qid"), pl.col("page_id").alias("rel_page")).unique("rel_qid")
    meta = pl.read_parquet(paths.WIKIDATA / "metadata.parquet").select(
        pl.col("qid").alias("rel_qid"), pl.coalesce("publication_date", "start_date").alias("rel_release")
    )
    sig = signals.rename({"page_id": "rel_page"})
    j = (
        keys_lang.join(pairs, on="qid")
        .join(rel_page, on="rel_qid")
        .join(sig, on=["rel_page", "date"])
        .filter(pl.col("sig_exists"))
        .join(meta, on="rel_qid", how="left")
        .with_columns((pl.col("rel_release") - pl.col("date")).dt.total_days().alias("_diff"))
    )
    agg = j.group_by("page_id", "date").agg(
        pl.len().cast(pl.Int32).alias("fr_n_related"),
        pl.col("trending").any().cast(pl.Int8).alias("fr_trending"),
        pl.col("sig_ratio").max().alias("fr_max_ratio"),
        pl.col("sig_growth_7").max().alias("fr_max_growth_7"),
        pl.col("_diff").filter((pl.col("_diff") > 0) & (pl.col("_diff") <= 365)).min().alias("fr_days_to_release"),
        (-pl.col("_diff"))
        .filter((pl.col("_diff") <= 0) & (pl.col("_diff") >= -365))
        .min()
        .alias("fr_days_since_release"),
    )
    return (
        keys_lang.select("page_id", "date")
        .join(agg, on=["page_id", "date"], how="left")
        .with_columns(pl.col("fr_n_related").fill_null(0))
    )


def local_release(keys_lang: pl.DataFrame, lang: str) -> pl.DataFrame:
    """Release date in the Wikipedia's own country (US for English), from Wikidata P577 with a
    place-of-publication qualifier. Same knowable-at-t forms as add_metadata: days since release
    once it happened, days to release only within a year ahead."""
    from trendpulse.ingest.wikidata import fetch_local_release

    rel = fetch_local_release().filter(pl.col("place") == PLACE[lang]).select("qid", "release")
    diff = (pl.col("release") - pl.col("date")).dt.total_days()
    return (
        keys_lang.join(rel, on="qid", how="left")
        .with_columns(
            pl.when((diff > 0) & (diff <= 365)).then(diff).alias("local_days_to_release"),
            pl.when((diff <= 0) & (diff >= -365)).then(-diff).alias("local_days_since_release"),
            pl.col("release").is_not_null().cast(pl.Int8).alias("local_has_date"),
        )
        .select("page_id", "date", *LOCAL)
    )


# the deepest look back: last year's same weeks (LAG) plus 28-day windows; 500 days leaves room
HISTORY_DAYS = 500


def build(langs: tuple[str, ...] = ("en", "ko", "th"), history_from: dt.date | None = None) -> pl.DataFrame:
    """history_from: read daily views from this day only (the live job, whose rows are all recent).
    Must be at least HISTORY_DAYS before the first row's date; the features are then identical."""
    k_all = keys()
    pairs = related_pairs()
    rel_qids = pairs["rel_qid"].unique()
    out = []
    for lang in langs:
        k = k_all.filter(pl.col("lang") == lang)
        dates = k.select("date").unique()
        ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("lang") == lang)
        rel_pages = ent.filter(pl.col("qid").is_in(rel_qids.implode()))["page_id"].unique()
        split_access(lang, history_from)
        feats, signals = [], []
        for i, f in enumerate(_chunk_files(lang)):
            daily = pl.read_parquet(f, columns=["page_id", "date", "views", "avg7", "base", "trending"])
            if history_from is not None:
                daily = daily.filter(pl.col("date") >= history_from)
            daily = daily.sort("page_id", "date")
            n_days = daily["date"].n_unique()
            assert daily.height == daily["page_id"].n_unique() * n_days, "daily chunk must be a complete date grid"
            acc_dir = ACCESS_TMP / f"lang={lang}" / f"chunk={i}"
            access = (
                pl.read_parquet(acc_dir)
                .select("page_id", "date", "mobile", "total")
                .filter(pl.lit(history_from is None) | (pl.col("date") >= history_from))
                if acc_dir.exists()
                else pl.DataFrame(schema={"page_id": pl.Int64, "date": pl.Date, "mobile": pl.Int32, "total": pl.Int32})
            )
            cf = chunk_features(daily, access).join(dates, on="date")
            feats.append(
                cf.join(k.select("page_id", "date"), on=["page_id", "date"]).select(
                    "page_id", "date", *SEASONAL, *ACCESS, *RHYTHM
                )
            )
            signals.append(
                cf.filter(pl.col("page_id").is_in(rel_pages.implode())).select(
                    "page_id", "date", "trending", "sig_ratio", "sig_growth_7", "sig_exists"
                )
            )
        fe = pl.concat(feats)
        fr = franchise(k.select("page_id", "qid", "date"), pl.concat(signals), lang, pairs)
        lr = local_release(k.select("page_id", "qid", "date"), lang)
        out.append(
            fe.join(fr, on=["page_id", "date"], how="left")
            .join(lr, on=["page_id", "date"], how="left")
            .with_columns(pl.lit(lang).alias("lang"))
        )
        log.info(
            "extra features %s: %d rows, %d with a live related film",
            lang,
            fe.height,
            fr.filter(pl.col("fr_n_related") > 0).height,
        )
        shutil.rmtree(ACCESS_TMP / f"lang={lang}", ignore_errors=True)
    df = pl.concat(out).select(*KEYS, *[c for cols in GROUPS.values() for c in cols])
    df.write_parquet(OUT)
    return df
