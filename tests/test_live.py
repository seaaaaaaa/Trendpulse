import datetime as dt

import duckdb
import polars as pl

from trendpulse import paths
from trendpulse.ingest.dumps import decode_daily_counts
from trendpulse.live import daily_dumps, recent_edits, state, weekly


def test_pack_month_matches_the_monthly_encoding(tmp_path, monkeypatch):
    days = tmp_path / "days"
    tops = tmp_path / "tops"
    monkeypatch.setattr(daily_dumps, "DAYS", days)
    monkeypatch.setattr(daily_dumps, "TOP_DAYS", tops)
    monkeypatch.setattr(paths, "DUMP_ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(paths, "TOPLISTS", tmp_path / "toplists")
    days.mkdir()
    views = {1: 3, 2: 0, 3: 12, 27: 5}  # day 2 has no row, day 27 uses the '[' letter
    for d in range(1, 28):
        rows = [] if d == 2 else [("en", "Old_title" if d < 27 else "New_title", 7, "desktop", views.get(d, 1))]
        pl.DataFrame(rows, schema=["lang", "title", "page_id", "access", "views"], orient="row").with_columns(
            pl.lit(dt.date(2026, 12, d)).alias("date")
        ).select("date", "lang", "title", "page_id", "access", "views").write_parquet(
            daily_dumps.day_file(dt.date(2026, 12, d))
        )
        for lang in ("en",):
            f = tops / f"lang={lang}" / f"date={dt.date(2026, 12, d).isoformat()}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({"date": [dt.date(2026, 12, d)], "page_id": [7], "views": [1.0], "rank": [1]}).write_parquet(f)
    daily_dumps.pack_month(2026, 12, dt.date(2026, 12, 27))
    part = pl.read_parquet(paths.archive_partition(2026, 12) / "lang=en" / "*.parquet")
    assert part.height == 1
    row = part.row(0, named=True)
    want = {d: views.get(d, 1) for d in range(1, 28) if d != 2}
    assert decode_daily_counts(row["daily_counts"]) == want
    assert row["monthly_total"] == sum(want.values())
    assert row["title"] == "New_title"  # the newest title
    assert daily_dumps.partial_through(2026, 12) == dt.date(2026, 12, 27)
    assert pl.read_parquet(paths.TOPLISTS / "lang=en" / "month=2026-12.parquet").columns == [
        "date",
        "page_id",
        "views",
        "rank",
    ]


def test_state_split():
    k = lambda p: state.kind(p, "2026-11")  # noqa: E731
    assert k("silver/pageviews/lang=en/month=2026-11/data.parquet") == "base"
    assert k("silver/pageviews/lang=en/month=2026-12/data.parquet") == "delta"
    assert k("silver/pageviews/_built_2027-01") == "delta"
    assert k("silver/edits/lang=en/2026-11.enwiki.2026-11.parquet") == "base"
    assert k("silver/edits/lang=en/rc-2026-12-03.parquet") == "delta"
    assert k("bronze/dump_archive/month=2026-11/lang=en/data_0.parquet") is None  # full archive: not carried
    assert k("bronze/dump_archive/month=2026-12/lang=en/data_0.parquet") == "delta"
    assert k("bronze/daily_dumps/date=2026-12-01.parquet") == "delta"
    assert k("models/rise_7_shared.pkl.gz") == "base"


def test_live_dates():
    assert weekly.last_monday(dt.date(2026, 12, 15)) == dt.date(2026, 12, 14)
    assert weekly.last_monday(dt.date(2026, 12, 14)) == dt.date(2026, 12, 14)
    cfg = weekly.live_scope(dt.date(2026, 12, 15))
    assert cfg.period.end == dt.date(2026, 12, 15)
    assert cfg.period.months()[-1] == (2026, 12)


def test_recent_edits_mapping():
    raw = pl.DataFrame(
        {
            "page_id": [1, 1, 2],
            "ts": ["2026-12-03T10:00:00Z", "2026-12-03T11:00:00Z", "2026-12-03T12:00:00Z"],
            "user": ["Alice", "~2026-123", "Bob"],
            "is_bot": [False, False, True],
            "is_anon": [False, True, False],
            "is_revert": [False, True, False],
            "was_reverted": [False, False, False],
            "bytes_diff": [10, -10, 5],
            "is_new": [True, False, False],
        }
    )
    out = recent_edits.to_silver(raw, pl.Series([1]))
    assert out["page_id"].to_list() == [1, 1]  # page 2 is not one of ours
    assert out["page_created"][0] == dt.datetime(2026, 12, 3, 10) and out["page_created"][1] is None
    # same editor hash as the history dump (DuckDB hash of the user name)
    assert out["editor"][0] == duckdb.sql("SELECT hash('Alice')").fetchall()[0][0]


def test_ranked_uses_the_chosen_variant(monkeypatch):
    monkeypatch.setattr(
        weekly, "_choices", lambda: {("rise_7", "all_titles", "en"): "blend", ("rise_7", "top_films", "en"): "shared"}
    )
    n = 12
    df = pl.DataFrame(
        {
            "lang": ["en"] * n,
            "page_id": list(range(n)),
            "domain": ["film"] * n,
            "score_shared_7": [float(i) for i in range(n)],
            "score_separate_7": [float(n - i) for i in range(n)],
            "prob_shared_7": [0.1] * n,
            "prob_separate_7": [0.3] * n,
        }
    )
    r = weekly.ranked(df, "rise_7", suffix="_7")
    blend = r.filter(pl.col("use_case") == "all_titles")
    assert blend["variant"][0] == "blend" and blend["prob"].round(6).unique().to_list() == [0.2]
    films = r.filter(pl.col("use_case") == "top_films").sort("rank")
    assert films["page_id"][0] == n - 1  # shared score ranks the highest page first
    # badge: in the top 10 of both the shared and the separate ordering
    both = films.filter(pl.col("badge") == "both agree")["page_id"].to_list()
    assert sorted(both) == [2, 3, 4, 5, 6, 7, 8, 9]  # in the top 10 of both orderings
    assert blend["badge"].null_count() == n  # no badge on the mixed film+TV list


def test_recent_edits_only_needs_the_feed_for_missing_days(tmp_path, monkeypatch):
    """Saved days older than the feed's 30 days must not stop the job; a missing old day must."""
    import pytest

    from trendpulse.config import scope

    ent = tmp_path / "entities"
    ent.mkdir()
    pl.DataFrame({"lang": ["th"], "page_id": [1]}).write_parquet(ent / "entities.parquet")
    monkeypatch.setattr(paths, "ENTITIES", ent)
    monkeypatch.setattr(recent_edits, "EDITS", tmp_path / "edits")
    today = dt.datetime.now(dt.UTC).date()
    history_end = today - dt.timedelta(days=60)
    monkeypatch.setattr(recent_edits, "last_history_ts", lambda lang: dt.datetime.combine(history_end, dt.time(12)))
    monkeypatch.setattr(recent_edits, "session", lambda: None)
    fetched = []

    def fake_fetch(lang, start, end, sess):
        fetched.append(start.date())
        return None

    monkeypatch.setattr(recent_edits, "fetch", fake_fetch)
    monkeypatch.setattr(
        recent_edits,
        "to_silver",
        lambda raw, ids: pl.DataFrame({"ts": [dt.datetime.combine(fetched[-1], dt.time(13))]}),
    )
    folder = tmp_path / "edits" / "lang=th"
    folder.mkdir(parents=True)
    through = today - dt.timedelta(days=1)
    day = history_end
    while day <= today - dt.timedelta(days=4):  # saved by earlier runs
        pl.DataFrame({"ts": [dt.datetime.combine(day, dt.time(13))]}).write_parquet(folder / f"rc-{day}.parquet")
        day += dt.timedelta(days=1)
    cfg = scope()
    recent_edits.update(through, cfg, langs=("th",))
    assert fetched == [today - dt.timedelta(days=k) for k in (3, 2, 1)]
    assert not list(folder.glob("*.tmp"))

    (folder / f"rc-{history_end + dt.timedelta(days=5)}.parquet").unlink()  # a gap the feed no longer has
    with pytest.raises(RuntimeError, match="no longer in the recent-changes feed"):
        recent_edits.update(through, cfg, langs=("th",))


def test_lasting_track_record_keeps_only_timely_first_predictions():
    d = dt.date
    preds = pl.DataFrame(
        {
            "lang": ["en"] * 4,
            "page_id": [1, 2, 3, 3],
            "onset": [d(2026, 12, 1), d(2026, 8, 1), d(2026, 12, 5), d(2026, 12, 5)],
            "date": [d(2026, 12, 7), d(2026, 8, 7), d(2026, 12, 11), d(2026, 12, 11)],  # day 7
            "pred_date": [d(2026, 12, 14), d(2026, 12, 14), d(2026, 12, 21), d(2026, 12, 14)],
            "censored": [True, True, True, True],  # still running when predicted
        }
    )
    out = weekly.first_lasting_predictions(preds).sort("page_id")
    assert out["page_id"].to_list() == [1, 3]  # trend 2 was first seen months after its day 7
    ended = preds.with_columns(pl.col("censored") & (pl.col("page_id") != 1))
    assert 1 not in weekly.first_lasting_predictions(ended)["page_id"].to_list()  # already over when predicted
    assert out.filter(pl.col("page_id") == 3)["pred_date"].item() == d(2026, 12, 14)  # the first prediction


def test_extra_features_need_only_history_days():
    """The live job reads only HISTORY_DAYS of history before its first row; the features must not change."""
    import numpy as np
    from polars.testing import assert_frame_equal

    from trendpulse.features import extra

    rng = np.random.default_rng(0)
    days = pl.date_range(dt.date(2023, 1, 1), dt.date(2025, 6, 30), eager=True)
    n = len(days)
    frames = []
    for pid in (1, 2):
        v = rng.poisson(50 + 40 * np.sin(np.arange(n) / 9.0) ** 2 * pid).astype(np.int64)
        frames.append(
            pl.DataFrame({"page_id": pid, "date": days, "views": v}).with_columns(
                pl.col("views").rolling_mean(7, min_samples=1).alias("avg7"),
                pl.col("views").rolling_median(90, min_samples=1).alias("base"),
                (pl.col("views") > 80).alias("trending"),
            )
        )
    daily = pl.concat(frames).sort("page_id", "date")
    access = daily.select(
        "page_id",
        "date",
        (pl.col("views") * 0.6).cast(pl.Int32).alias("mobile"),
        pl.col("views").cast(pl.Int32).alias("total"),
    )
    first_row = dt.date(2025, 3, 1)
    cut = first_row - dt.timedelta(days=extra.HISTORY_DAYS)
    full = extra.chunk_features(daily, access).filter(pl.col("date") >= first_row)
    trimmed = extra.chunk_features(daily.filter(pl.col("date") >= cut), access.filter(pl.col("date") >= cut)).filter(
        pl.col("date") >= first_row
    )
    assert full.height == 2 * (n - days.to_list().index(first_row))
    assert_frame_equal(full, trimmed)
