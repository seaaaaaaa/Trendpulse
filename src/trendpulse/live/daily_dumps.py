"""Live pageviews: days after the last complete month, from the daily pageview_complete dumps.

The monthly dumps (ingest/dumps.py) appear a few days after a month ends, too late for a weekly
job. Wikimedia also publishes one file per day (about 500 MB, the day after). The daily files give
exactly the monthly dump's numbers (checked for every en/th/ko page and access type on 2026-11-30),
so live months are built from daily files only.

Each day keeps two small files, so the weekly job's saved state stays small:
  daily_dumps/date=D.parquet          views of our film/TV/song/game pages (all access types)
  toplists_daily/lang=xx/date=D.parquet   that day's top 1,000 articles (identical to the
                                          monthly top lists, checked on 2026-11-30)
The days of a month are then packed into an archive partition in the monthly format (one row per
page and access, `daily_counts` encoded by day of month) plus a monthly top-list file, so silver
pageviews, labels and features run unchanged. A packed month is marked by `partial_through`.

Daily line format: wiki_code title page_id access daily_total hourly_counts.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import duckdb
import requests

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.http import user_agent
from trendpulse.ingest import dumps
from trendpulse.ingest.toplists import TOP_N

log = logging.getLogger(__name__)

BASE = "https://dumps.wikimedia.org/other/pageview_complete/{y:04d}/{y:04d}-{m:02d}/pageviews-{y:04d}{m:02d}{d:02d}-user.bz2"
DAYS = paths.DATA / "bronze" / "daily_dumps"
TOP_DAYS = paths.DATA / "bronze" / "toplists_daily"
CHUNK = 4 * 1024 * 1024


def daily_url(day: dt.date) -> str:
    return BASE.format(y=day.year, m=day.month, d=day.day)


def day_file(day: dt.date) -> Path:
    return DAYS / f"date={day.isoformat()}.parquet"


def _exists(url: str) -> bool:
    r = requests.head(url, headers={"User-Agent": user_agent()}, timeout=60, allow_redirects=True)
    return r.status_code == 200


def _download(url: str, target: Path, tries: int = 10) -> None:
    """Resumable single-host download (the mirror does not carry the daily files)."""
    part = target.with_suffix(".part")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            headers = {"User-Agent": user_agent()} | ({"Range": f"bytes={have}-"} if have else {})
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:  # already complete
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code} from {url}")
                if r.status_code == 200 and have:
                    part.unlink()  # server ignored the range: start over
                with open(part, "ab") as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
            break
        except (requests.RequestException, RuntimeError) as e:
            wait = min(300, 5 * 2**attempt)
            log.warning("download %s failed (%s); retry in %ds", url, e, wait)
            time.sleep(wait)
    else:
        raise RuntimeError(f"could not download {url}")
    size = requests.head(url, headers={"User-Agent": user_agent()}, timeout=60, allow_redirects=True).headers.get(
        "Content-Length"
    )
    if size is not None and part.stat().st_size != int(size):
        part.unlink()
        raise RuntimeError(f"{url}: got {part.stat().st_size if part.exists() else 0} bytes, expected {size}")
    part.rename(target)


def ingest_day(day: dt.date, cfg: Scope | None = None, tries: int = 2) -> int:
    """Download one daily dump, keep en/th/ko Wikipedia rows with a page id, delete the raw file.
    A file that fails to decompress (a corrupt download) is deleted and fetched again."""
    for attempt in range(tries):
        try:
            return _ingest_day(day, cfg)
        except RuntimeError as e:
            if "decompress" not in str(e) or attempt == tries - 1:
                raise
            log.warning("%s; downloading it again", e)
            for f in paths.RAW_DUMPS.glob(f"daily-{day.isoformat()}.*"):
                f.unlink()
    raise AssertionError("unreachable")


def _ingest_day(day: dt.date, cfg: Scope | None = None) -> int:
    cfg = cfg or scope()
    out = day_file(day)
    if out.exists():
        return -1
    raw = paths.RAW_DUMPS / f"daily-{day.isoformat()}.bz2"
    raw.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if not raw.exists():
        _download(daily_url(day), raw)
    text = raw.with_suffix(".txt")
    pattern = "^(" + "|".join(cfg.languages) + r")\.wikipedia "
    ibzip2 = shutil.which("ibzip2") or str(Path(__file__).resolve().parents[3] / ".venv" / "bin" / "ibzip2")
    with open(text, "wb") as f:
        dec = subprocess.Popen([ibzip2, "-d", "-c", "-P", "0", str(raw)], stdout=subprocess.PIPE)
        grep = subprocess.run(["grep", "-E", pattern], stdin=dec.stdout, stdout=f, env={**os.environ, "LC_ALL": "C"})
        assert dec.stdout is not None
        dec.stdout.close()
        if dec.wait() != 0 or grep.returncode not in (0, 1):
            raise RuntimeError(f"decompress/filter failed for {raw}")
    return _slim(day, text, cfg, raw, t0)


def _slim(day: dt.date, source: Path, cfg: Scope, raw: Path | None = None, t0: float | None = None) -> int:
    """Full en/th/ko rows of one day (filtered dump text or a full Parquet file) -> the two small files."""
    t0 = t0 or time.monotonic()
    out = day_file(day)
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    if source.suffix == ".txt":
        con.execute(f"""
            CREATE TEMP TABLE d AS
            SELECT split_part(wiki, '.', 1) AS lang, title, TRY_CAST(page_id AS BIGINT) AS page_id, access,
                   CAST(total AS INTEGER) AS views
            FROM read_csv('{source}', delim=' ', header=false, quote='', escape='', auto_detect=false,
                          columns={{'wiki':'VARCHAR','title':'VARCHAR','page_id':'VARCHAR','access':'VARCHAR',
                                   'total':'VARCHAR','hourly':'VARCHAR'}}, null_padding=true)
            WHERE TRY_CAST(page_id AS BIGINT) IS NOT NULL AND TRY_CAST(total AS INTEGER) IS NOT NULL
        """)
    else:
        con.execute(f"CREATE TEMP TABLE d AS SELECT lang, title, page_id, access, views FROM read_parquet('{source}')")
    langs = {r[0] for r in con.execute("SELECT DISTINCT lang FROM d").fetchall()}
    if set(cfg.languages) - langs:
        raise RuntimeError(f"{day}: no rows for {sorted(set(cfg.languages) - langs)}")
    con.execute(f"CREATE TEMP VIEW ent AS SELECT lang, page_id FROM '{paths.ENTITIES}/entities.parquet'")
    tmp = out.with_suffix(".tmp")
    con.execute(f"""
        COPY (SELECT DATE '{day.isoformat()}' AS date, d.lang, d.title, d.page_id, d.access, d.views
              FROM d JOIN ent USING (lang, page_id))
        TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
    """)
    for lang in cfg.languages:
        # same ranking as ingest/toplists.py: all articles (page_props), views summed over access
        top = TOP_DAYS / f"lang={lang}" / f"date={day.isoformat()}.parquet"
        top.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"""
            COPY (
                SELECT DATE '{day.isoformat()}' AS date, page_id, views::DOUBLE AS views,
                       row_number() OVER (ORDER BY views DESC, page_id) AS rank
                FROM (SELECT page_id, sum(views) AS views FROM d
                      WHERE lang = '{lang}' AND page_id IN (SELECT page_id FROM '{paths.PAGE_PROPS}/{lang}.parquet')
                      GROUP BY 1)
                QUALIFY rank <= {TOP_N}
            ) TO '{top}' (FORMAT parquet)
        """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{tmp}')").fetchall()[0][0]
    con.close()
    tmp.rename(out)
    if source.suffix == ".txt":
        source.unlink()
    if raw is not None:
        raw.unlink()
    log.info("daily %s: %d rows of our pages in %.0f s", day, n, time.monotonic() - t0)
    return int(n)


def pack_month(year: int, month: int, through: dt.date) -> dict[str, int]:
    """Days 1..through.day of a month -> an archive partition in the monthly dump format."""
    days = [dt.date(year, month, d) for d in range(1, through.day + 1)]
    missing = [d for d in days if not day_file(d).exists()]
    if missing:
        raise RuntimeError(f"daily files missing for {missing[:3]}...")
    out_dir = paths.archive_partition(year, month)
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    files = ", ".join(f"'{day_file(d)}'" for d in days)
    con = duckdb.connect()
    # day letter: 'A' = day 1 ... '_' = day 31, the monthly dumps' encoding (ingest/dumps.py)
    con.execute(f"""
        COPY (
            SELECT lang, any_value(title ORDER BY date DESC) AS title, page_id, access,
                   sum(views)::INTEGER AS monthly_total,
                   string_agg(chr((64 + day(date))::INTEGER) || views::VARCHAR, '' ORDER BY date) AS daily_counts
            FROM read_parquet([{files}])
            WHERE views > 0
            GROUP BY lang, page_id, access
        ) TO '{tmp_dir}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (lang), OVERWRITE_OR_IGNORE)
    """)
    counts = dict(
        con.execute(
            f"SELECT lang, count(*) FROM read_parquet('{tmp_dir}/**/*.parquet', hive_partitioning=true) GROUP BY 1"
        ).fetchall()
    )
    for lang in counts:
        top = paths.TOPLISTS / f"lang={lang}" / f"month={year:04d}-{month:02d}.parquet"
        top.parent.mkdir(parents=True, exist_ok=True)
        tops = ", ".join(f"'{TOP_DAYS}/lang={lang}/date={d.isoformat()}.parquet'" for d in days)
        src = f"read_parquet([{tops}], hive_partitioning = false)"
        con.execute(
            f"COPY (SELECT date, page_id, views, rank FROM {src} ORDER BY date, rank) TO '{top}' (FORMAT parquet)"
        )
    con.close()
    meta = {"rows": counts, "partial_through": through.isoformat(), "source": "daily dumps"}
    (tmp_dir / dumps.SUCCESS).write_text(json.dumps(meta, indent=2))
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp_dir.rename(out_dir)
    log.info("packed %d-%02d through %s: %s", year, month, through, counts)
    return counts


def partial_through(year: int, month: int) -> dt.date | None:
    f = paths.archive_partition(year, month) / dumps.SUCCESS
    if not f.exists():
        return None
    p = json.loads(f.read_text()).get("partial_through")
    return dt.date.fromisoformat(p) if p else None


def _month_end(year: int, month: int) -> dt.date:
    nxt = dt.date(year + month // 12, month % 12 + 1, 1)
    return nxt - dt.timedelta(days=1)


def update(cfg: Scope | None = None, today: dt.date | None = None) -> dt.date:
    """Bring the live months (after the scope's last month) up to the newest published day.
    Returns the last day with data."""
    cfg = cfg or scope()
    today = today or dt.date.today()
    last = cfg.period.end
    day = last + dt.timedelta(days=1)
    while day < today:
        if not day_file(day).exists():
            if not _exists(daily_url(day)):
                break
            ingest_day(day, cfg)
        last = day
        day += dt.timedelta(days=1)
    # pack every live month touched (cheap; the newest one is partial)
    y, m = cfg.period.end.year, cfg.period.end.month
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    while dt.date(y, m, 1) <= last:
        through = min(_month_end(y, m), last)
        if partial_through(y, m) != through:
            pack_month(y, m, through)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return last
