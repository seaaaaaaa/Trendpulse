"""Monthly Wikimedia pageview dumps (pageview_complete, agent=user), one month at a time:

    download (resumable, split across two hosts) -> keep en/th/ko Wikipedia rows
    -> Parquet archive -> delete raw -> mark month done.

The archive keeps every en/th/ko Wikipedia row with a page id, still in the dump's
compact per-day encoding. Building the daily film/TV (and song/game) table from it is a
separate, fast step, so changing the article list never needs a re-download.

Dump line format (space-separated, titles use underscores so never contain spaces):
    wiki_code  title  page_id  access  monthly_total  daily_counts
daily_counts encodes day-of-month as a letter: 'A' = day 1 ... 'Z' = 26, '[' = 27 ... '_' = 31,
e.g. "C1Z1" = 1 view on day 3, 1 view on day 26.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import requests

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.http import user_agent

log = logging.getLogger(__name__)

CHUNK = 4 * 1024 * 1024
SUCCESS = "_SUCCESS.json"


def decode_daily_counts(encoded: str) -> dict[int, int]:
    """'C1Z1[3' -> {3: 1, 26: 1, 27: 3}. Pure-Python reference implementation (used in tests;
    the pipeline does the same thing in DuckDB SQL)."""
    out: dict[int, int] = {}
    i = 0
    while i < len(encoded):
        day = ord(encoded[i]) - ord("A") + 1
        if not 1 <= day <= 31:
            raise ValueError(f"bad day letter {encoded[i]!r} in {encoded!r}")
        j = i + 1
        while j < len(encoded) and encoded[j].isdigit():
            j += 1
        if j == i + 1:
            raise ValueError(f"missing count after {encoded[i]!r} in {encoded!r}")
        out[day] = out.get(day, 0) + int(encoded[i + 1 : j])
        i = j
    return out


def is_done(year: int, month: int) -> bool:
    return (paths.archive_partition(year, month) / SUCCESS).exists()


# ---------------------------------------------------------------- download


def _remote_size(url: str) -> int:
    r = requests.head(url, headers={"User-Agent": user_agent()}, timeout=60, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def _fetch_range(url: str, part: Path, start: int, end: int, tries: int = 20) -> None:
    """Download bytes [start, end] (inclusive) of url into part, resuming from part's size."""
    want = end - start + 1
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have == want:
            return
        if have > want:
            part.unlink()
            have = 0
        try:
            headers = {"User-Agent": user_agent(), "Range": f"bytes={start + have}-{end}"}
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"expected 206 Partial Content, got {r.status_code} from {url}")
                with open(part, "ab") as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
        except (requests.RequestException, RuntimeError) as e:
            wait = min(300, 5 * 2**attempt)
            log.warning("range %s %d-%d failed (%s); retry in %ds", url, start, end, e, wait)
            time.sleep(wait)
    if not part.exists() or part.stat().st_size != want:
        raise RuntimeError(f"could not download {url} bytes {start}-{end}")


PIECE = 256 * 1024 * 1024  # work-queue piece size


def download_month(year: int, month: int, cfg: Scope | None = None) -> Path:
    """Resumable download. The file is cut into 256 MB pieces; one worker per host takes
    the next piece from a shared queue, so a faster host simply does more pieces.
    Piece files are named by byte range, so an interrupted run resumes exactly."""
    cfg = cfg or scope()
    target = paths.raw_dump_file(year, month)
    target.parent.mkdir(parents=True, exist_ok=True)
    urls = cfg.dumps.urls(year, month)
    size = _remote_size(urls[0])
    if target.exists() and target.stat().st_size == size:
        return target

    hosts = []
    for u in urls:
        try:
            if _remote_size(u) == size:
                hosts.append(u)
            else:
                log.warning("size mismatch on %s; skipping that host", u)
        except requests.RequestException as e:
            log.warning("host unavailable %s (%s); skipping", u, e)
    free = shutil.disk_usage(target.parent).free
    if free < 3 * size:
        raise RuntimeError(f"not enough disk: {free / 1e9:.1f} GB free, need {3 * size / 1e9:.1f} GB")

    if not hosts:
        raise RuntimeError(f"no host serves {urls[0]}")
    for stale in target.parent.glob(target.name.replace(".bz2", ".part*")):
        stale.unlink()  # leftovers from the old fixed-halves layout
    bounds = [(s, min(s + PIECE, size) - 1) for s in range(0, size, PIECE)]
    parts = [target.with_name(f"{target.name}.r{a}-{b}") for a, b in bounds]
    queue = list(zip(parts, bounds, strict=True))
    lock = threading.Lock()
    errors: list[BaseException] = []

    def worker(u: str) -> None:
        while not errors:
            with lock:
                if not queue:
                    return
                p, b = queue.pop(0)
            try:
                _fetch_range(u, p, *b)
            except BaseException as e:  # surfaced after join
                errors.append(e)

    threads = [threading.Thread(target=worker, args=(u,)) for u in hosts]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]

    tmp = target.with_suffix(".joining")
    with open(tmp, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, CHUNK)
    if tmp.stat().st_size != size:
        raise RuntimeError(f"joined size {tmp.stat().st_size} != remote size {size}")
    tmp.rename(target)
    for p in parts:
        p.unlink()
    secs = time.monotonic() - t0
    log.info("downloaded %s: %.2f GB in %.0f s (%.1f MB/s)", target.name, size / 1e9, secs, size / 1e6 / max(secs, 1))
    return target


# ---------------------------------------------------------------- archive


def archive_select(text: Path) -> str:
    """SQL selecting archive rows from a filtered dump text file. Rows with missing fields are
    dropped: the source dumps contain the odd truncated line (one in May 2020 for an image page)."""
    return f"""
        SELECT split_part(wiki, '.', 1) AS lang, title, TRY_CAST(page_id AS BIGINT) AS page_id,
               access, CAST(monthly_total AS INTEGER) AS monthly_total, daily_counts
        FROM read_csv('{text}', delim=' ', header=false, quote='', escape='', auto_detect=false,
                      columns={{'wiki':'VARCHAR','title':'VARCHAR','page_id':'VARCHAR','access':'VARCHAR',
                               'monthly_total':'VARCHAR','daily_counts':'VARCHAR'}},
                      null_padding=true)
        WHERE TRY_CAST(page_id AS BIGINT) IS NOT NULL AND daily_counts IS NOT NULL
    """


def archive_month(year: int, month: int, raw: Path, cfg: Scope | None = None) -> dict[str, int]:
    """Decompress (multi-core), keep en/th/ko Wikipedia rows, write Parquet, delete raw."""
    cfg = cfg or scope()
    out_dir = paths.archive_partition(year, month)
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    text = raw.with_suffix(".txt")

    pattern = "^(" + "|".join(cfg.languages) + r")\.wikipedia "
    t0 = time.monotonic()
    ibzip2 = shutil.which("ibzip2") or str(Path(__file__).resolve().parents[3] / ".venv" / "bin" / "ibzip2")
    with open(text, "wb") as f:
        dec = subprocess.Popen([ibzip2, "-d", "-c", "-P", "0", str(raw)], stdout=subprocess.PIPE)
        grep = subprocess.run(["grep", "-E", pattern], stdin=dec.stdout, stdout=f, env={**os.environ, "LC_ALL": "C"})
        assert dec.stdout is not None
        dec.stdout.close()
        if dec.wait() != 0 or grep.returncode not in (0, 1):
            raise RuntimeError(f"decompress/filter failed for {raw}")
    log.info("filtered %s in %.0f s -> %.2f GB text", raw.name, time.monotonic() - t0, text.stat().st_size / 1e9)

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    rel = archive_select(text)
    con.execute(
        f"COPY ({rel}) TO '{tmp_dir}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (lang), OVERWRITE_OR_IGNORE)"
    )
    counts = dict(
        con.execute(
            f"SELECT lang, count(*) FROM read_parquet('{tmp_dir}/**/*.parquet', hive_partitioning=true) GROUP BY 1"
        ).fetchall()
    )
    con.close()

    missing = set(cfg.languages) - set(counts)
    if missing:
        raise RuntimeError(f"{raw.name}: no rows for {sorted(missing)}")
    meta = {"rows": counts, "raw_bytes": raw.stat().st_size, "seconds": round(time.monotonic() - t0)}
    (tmp_dir / SUCCESS).write_text(json.dumps(meta, indent=2))
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp_dir.rename(out_dir)
    text.unlink()
    raw.unlink()
    log.info("archived %d-%02d: %s", year, month, counts)
    return counts


# ---------------------------------------------------------------- runner


@dataclass
class Job:
    year: int
    month: int


def pending_months(cfg: Scope | None = None, newest_first: bool = True) -> list[Job]:
    cfg = cfg or scope()
    months = [Job(y, m) for y, m in cfg.period.months() if not is_done(y, m)]
    return list(reversed(months)) if newest_first else months


def run_all(cfg: Scope | None = None, limit: int | None = None) -> None:
    """Newest month first. The next month downloads while the current one is archived,
    so at most two raw files exist at once (~12 GB)."""
    cfg = cfg or scope()
    jobs = pending_months(cfg)[:limit]
    if not jobs:
        log.info("all months archived")
        return
    log.info("%d months to do, newest first: %s ... %s", len(jobs), jobs[0], jobs[-1])

    def fetch(job: Job, slot: dict[str, object]) -> None:
        try:
            slot["path"] = download_month(job.year, job.month, cfg)
        except BaseException as e:
            slot["error"] = e

    nxt: dict[str, object] = {}
    th = threading.Thread(target=fetch, args=(jobs[0], nxt))
    th.start()
    for i, job in enumerate(jobs):
        th.join()
        cur = nxt
        if "error" in cur:
            raise cur["error"]  # type: ignore[misc]
        if i + 1 < len(jobs):
            nxt = {}
            th = threading.Thread(target=fetch, args=(jobs[i + 1], nxt))
            th.start()
        archive_month(job.year, job.month, cur["path"], cfg)  # type: ignore[arg-type]
        log.info("progress: %d/%d months done", i + 1, len(jobs))
