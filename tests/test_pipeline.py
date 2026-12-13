"""End-to-end: synthetic dump archive -> pageviews -> labels -> features, in a temp data dir."""

import calendar
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from trendpulse import paths
from trendpulse.config import load_scope


def encode(daily: dict[int, int]) -> str:
    return "".join(f"{chr(ord('A') + d - 1)}{v}" for d, v in sorted(daily.items()) if v > 0)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for name, rel in {
        "DATA": "",
        "DUMP_ARCHIVE": "bronze/dump_archive",
        "WIKIDATA": "bronze/wikidata",
        "ENTITIES": "silver/entities",
        "PAGEVIEWS": "silver/pageviews",
        "GOLD": "gold",
    }.items():
        monkeypatch.setattr(paths, name, root / rel if rel else root)
    return root


def make_cfg():
    cfg = load_scope()
    return cfg.model_copy(
        update={
            "languages": ["en", "ko"],
            "period": cfg.period.model_copy(update={"start": dt.date(2024, 1, 1), "end": dt.date(2024, 8, 31)}),
            "eligibility": cfg.eligibility.model_copy(update={"min_median_views_28d": {"en": 20, "ko": 5}}),
            "trending": cfg.trending.model_copy(update={"min_avg_views": {"en": 300, "ko": 50}}),
        }
    )


def write_archive(cfg, rng):
    # page 1 (en) and 11 (ko) are the same film (Q1); page 2 is a quiet en film; 3 is a song (not modelled)
    arts = {("en", 1): 100, ("en", 2): 40, ("en", 3): 60, ("ko", 11): 20}
    spike_start = dt.date(2024, 5, 10)
    for y, m in cfg.period.months():
        part = paths.archive_partition(y, m)
        for lang in cfg.languages:
            rows = []
            for (lg, pid), base in arts.items():
                if lg != lang:
                    continue
                for access, share in [("desktop", 0.4), ("mobile-web", 0.6)]:
                    daily = {}
                    for d in range(1, calendar.monthrange(y, m)[1] + 1):
                        day = dt.date(y, m, d)
                        boost = 12 if pid in (1, 11) and spike_start <= day < spike_start + dt.timedelta(days=40) else 1
                        daily[d] = int(rng.poisson(base * boost * share))
                    rows.append((f"Page_{pid}", pid, access, sum(daily.values()), encode(daily)))
            out = part / f"lang={lang}"
            out.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                rows, schema=["title", "page_id", "access", "monthly_total", "daily_counts"], orient="row"
            ).write_parquet(out / "data.parquet")
        (part / "_SUCCESS.json").write_text(json.dumps({"rows": {}}))
    paths.ENTITIES.mkdir(parents=True)
    pl.DataFrame(
        {
            "lang": ["en", "en", "en", "ko"],
            "page_id": [1, 2, 3, 11],
            "qid": ["Q1", "Q2", "Q3", "Q1"],
            "domain": ["film", "film", "song", "film"],
        }
    ).write_parquet(paths.ENTITIES / "entities.parquet")
    edits_dir = paths.DATA / "silver" / "edits" / "lang=en"
    edits_dir.mkdir(parents=True)
    ts = [dt.datetime(2024, 5, d, 10) for d in range(8, 16)]  # a burst of edits as the film spikes
    pl.DataFrame(
        {
            "page_id": [1] * len(ts),
            "ts": ts,
            "editor": [d % 3 for d in range(len(ts))],
            "is_bot": [False] * len(ts),
            "is_anon": [True, False] * (len(ts) // 2),
            "is_revert": [False] * len(ts),
            "was_reverted": [False] * len(ts),
            "bytes_diff": [120] * len(ts),
            "page_created": [dt.datetime(2023, 11, 2)] * len(ts),
        }
    ).write_parquet(edits_dir / "2024.parquet")
    paths.WIKIDATA.mkdir(parents=True)
    pl.DataFrame(
        {
            "qid": ["Q1", "Q2"],
            "publication_date": [dt.date(2024, 5, 8), dt.date(2019, 3, 1)],
            "start_date": [None, None],
            "country": ["Q884", "Q30"],
            "original_language": ["Q9176", "Q1860"],
            "genre": ["Q130232", None],
            "broadcaster": [None, None],
            "label_en": ["Film one", "Film two"],
        },
        schema_overrides={"start_date": pl.Date},
    ).write_parquet(paths.WIKIDATA / "metadata.parquet")


def test_end_to_end(data_dir):
    from trendpulse.features.build import FEATURES
    from trendpulse.features.build import build_all as build_features
    from trendpulse.ingest.pageviews import build_all as build_pageviews
    from trendpulse.labels.build import build_all as build_labels

    cfg = make_cfg()
    write_archive(cfg, np.random.default_rng(0))
    build_pageviews(cfg)
    pv = pl.read_parquet(paths.PAGEVIEWS / "**" / "*.parquet", hive_partitioning=True)
    assert set(pv["page_id"].unique()) == {1, 2, 3, 11}  # songs stored too (flagged, not modelled)
    assert pv["date"].min() == dt.date(2024, 1, 1) and pv["date"].max() == dt.date(2024, 8, 31)

    build_labels(cfg)
    ep = pl.read_parquet(paths.GOLD / "episodes.parquet")
    assert set(ep["page_id"]) == {1, 11}  # the spiking film trends in both languages, nothing else
    assert ep.filter(pl.col("page_id") == 1)["onset"][0] >= dt.date(2024, 5, 10)
    assert ep.filter(pl.col("page_id") == 1)["lasting"][0] is True  # ~40-day spike
    snaps = pl.read_parquet(paths.GOLD / "snapshots.parquet")
    assert 3 not in snaps["page_id"].to_list()  # songs are not modelled
    assert set(snaps["class_7"].drop_nulls()) <= {"RISE", "FALL", "STABLE"}

    rf, tr = build_features(cfg)
    assert rf.height > 0 and tr.height == 2
    assert set(FEATURES) <= set(rf.columns)
    row = tr.filter(pl.col("page_id") == 1).row(0, named=True)
    assert row["date"] == row["onset"] + dt.timedelta(days=6)  # fad/survival features at onset + 6
    assert row["xl_n_other_exist"] == 1  # the Korean article exists
    # Korean trend starts the same day: visible as an other-language signal on day t
    assert row["xl_other_trending"] is True
    assert row["days_since_release"] is not None and row["is_tv"] is False
    assert row["editors_7"] == 3 and row["page_age_days"] > 180  # editing features joined
    ko = tr.filter(pl.col("page_id") == 11).row(0, named=True)
    assert ko["edits_7"] is None  # no Korean edit data in this fixture -> nulls, not a crash
