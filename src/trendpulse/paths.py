"""Every data path in one place. All data lives under data/ (gitignored)."""

from __future__ import annotations

import os
from pathlib import Path

from trendpulse.config import REPO_ROOT

DATA = Path(os.environ.get("TRENDPULSE_DATA", REPO_ROOT / "data"))

RAW_DUMPS = DATA / "raw" / "dumps"
HTTP_CACHE = DATA / "cache" / "http"
STATE = DATA / "state"

# bronze: raw but filtered to en/th/ko Wikipedia, never edited after writing
DUMP_ARCHIVE = DATA / "bronze" / "dump_archive"
TOPLISTS = DATA / "bronze" / "toplists"
WIKIDATA = DATA / "bronze" / "wikidata"
PAGE_PROPS = DATA / "bronze" / "page_props"

# silver: cleaned, linked to Wikidata, daily long format
ENTITIES = DATA / "silver" / "entities"
PAGEVIEWS = DATA / "silver" / "pageviews"

# gold: features and labels. The weekly job builds its own copy (TRENDPULSE_GOLD=data/live/gold), so
# the Checkpoint 3 files stay exactly as the backtest used them.
GOLD = Path(os.environ.get("TRENDPULSE_GOLD", DATA / "gold"))

DUCKDB_PATH = DATA / "trendpulse.duckdb"


def month_key(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def archive_partition(year: int, month: int) -> Path:
    return DUMP_ARCHIVE / f"month={month_key(year, month)}"


def pageviews_partition(lang: str, year: int, month: int) -> Path:
    return PAGEVIEWS / f"lang={lang}" / f"month={month_key(year, month)}"


def raw_dump_file(year: int, month: int) -> Path:
    return RAW_DUMPS / f"pageviews-{year:04d}{month:02d}-user.bz2"
