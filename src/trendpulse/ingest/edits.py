"""Edit history from Wikimedia's mediawiki_history dumps (one file per month for enwiki, per year
for kowiki/thwiki): download -> keep article edits of our entities -> Parquet -> delete raw.

Kept per edit: lang, page_id, ts (UTC timestamp), editor (hashed user name: unique-editor counts
without storing names), is_bot, is_anon (anonymous or temporary account), is_revert, was_reverted,
bytes_diff, page_created (creation timestamp of the page). Page ids are current ids, so they
line up with the pageview data across renames.

Column positions (1-based) from the documented 78-field schema
(wikitech: Data_Platform/Data_Lake/Edits/MediaWiki_history_dumps), checked against a real row.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import duckdb
import polars as pl
import requests

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.http import user_agent
from trendpulse.ingest.dumps import _fetch_range

log = logging.getLogger(__name__)

BASE = "https://dumps.wikimedia.org/other/mediawiki_history"
COLS = {  # name: 1-based position in the TSV
    "wiki": 1,
    "entity": 3,
    "type": 4,
    "ts": 5,
    "user_text": 10,
    "is_bot_by": 16,
    "is_anon": 20,
    "is_temp": 21,
    "page_id": 29,
    "page_created": 38,
    "namespace": 34,
    "bytes_diff": 67,
    "was_reverted": 73,
    "is_revert": 76,
}
EDITS = paths.DATA / "silver" / "edits"


def list_files(snapshot: str, lang: str, cfg: Scope) -> list[str]:
    """File names for the period: monthly (YYYY-MM) or yearly (YYYY) ranges."""
    url = f"{BASE}/{snapshot}/{lang}wiki/"
    html = requests.get(url, headers={"User-Agent": user_agent()}, timeout=60).text
    names = sorted(set(re.findall(rf"{snapshot}\.{lang}wiki\.([0-9-]+)\.tsv\.bz2", html)))
    start, end = cfg.period.start, cfg.period.end
    keep = []
    for rng in names:
        y = int(rng[:4])
        m = int(rng[5:7]) if len(rng) == 7 else None
        if (m is None and start.year <= y <= end.year) or (
            m is not None and (start.year, start.month) <= (y, m) <= (end.year, end.month)
        ):
            keep.append(rng)
    return [f"{url}{snapshot}.{lang}wiki.{r}.tsv.bz2" for r in keep]


def _done_marker(url: str) -> Path:
    return EDITS / "_done" / Path(url).name


def process_file(url: str, lang: str, entities: pl.DataFrame) -> int:
    raw = paths.DATA / "raw" / "edits" / Path(url).name
    raw.parent.mkdir(parents=True, exist_ok=True)
    size = int(requests.head(url, headers={"User-Agent": user_agent()}, timeout=60).headers["Content-Length"])
    _fetch_range(url, raw, 0, size - 1)

    text = raw.with_suffix(".txt")
    fields = ",".join(f"${p}" for p in COLS.values())
    awk = f'BEGIN{{FS=OFS="\\t"}} $3=="revision" && $4=="create" && $34=="0" {{print {fields}}}'
    ibzip2 = shutil.which("ibzip2") or str(Path(__file__).resolve().parents[3] / ".venv" / "bin" / "ibzip2")
    with open(text, "wb") as f:
        dec = subprocess.Popen([ibzip2, "-d", "-c", "-P", "0", str(raw)], stdout=subprocess.PIPE)
        flt = subprocess.run(["awk", awk], stdin=dec.stdout, stdout=f, env={**os.environ, "LC_ALL": "C"})
        assert dec.stdout is not None
        dec.stdout.close()
        if dec.wait() != 0 or flt.returncode != 0:
            raise RuntimeError(f"decompress/filter failed for {raw}")

    con = duckdb.connect()
    con.register("ent", entities.filter(pl.col("lang") == lang).select("page_id").to_arrow())
    cols = {name: "VARCHAR" for name in COLS}
    out = EDITS / f"lang={lang}" / f"{Path(url).name.removesuffix('.tsv.bz2')}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (
            SELECT TRY_CAST(page_id AS BIGINT) AS page_id,
                   TRY_CAST(ts AS TIMESTAMP) AS ts,
                   hash(user_text) AS editor,
                   coalesce(is_bot_by, '') <> '' AS is_bot,
                   is_anon = 'true' OR is_temp = 'true' AS is_anon,
                   is_revert = 'true' AS is_revert,
                   was_reverted = 'true' AS was_reverted,
                   TRY_CAST(bytes_diff AS BIGINT) AS bytes_diff,
                   TRY_CAST(page_created AS TIMESTAMP) AS page_created
            FROM read_csv('{text}', delim='\\t', header=false, quote='', escape='', auto_detect=false,
                          columns={cols}, null_padding=true)
            WHERE TRY_CAST(page_id AS BIGINT) IN (SELECT page_id FROM ent)
            ORDER BY page_id, ts
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n = con.execute(f"SELECT count(*) FROM '{out}'").fetchall()[0][0]  # type: ignore[index]
    con.close()
    text.unlink()
    raw.unlink()
    return int(n)


MIRRORS = ("https://dumps.wikimedia.org/other/", "https://mirror.accum.se/mirror/wikimedia.org/other/")


def run_all(cfg: Scope | None = None, snapshot: str = "2026-11") -> None:
    """Resumable: files with a done-marker are skipped. One worker per host (one connection
    each), pulling files from a shared queue, so a slower host just does fewer files."""
    cfg = cfg or scope()
    entities = pl.read_parquet(paths.ENTITIES / "entities.parquet")
    jobs = [(lang, u) for lang in cfg.languages for u in list_files(snapshot, lang, cfg)]
    todo: queue.Queue[tuple[int, str, str]] = queue.Queue()
    for i, (lang, url) in enumerate(jobs, 1):
        if not _done_marker(url).exists():
            todo.put((i, lang, url))
    log.info("%d edit-history files, %d to do", len(jobs), todo.qsize())
    errors: list[BaseException] = []

    def worker(host: str) -> None:
        while not errors:
            try:
                i, lang, url = todo.get_nowait()
            except queue.Empty:
                return
            try:
                t0 = time.monotonic()
                n = process_file(url.replace(MIRRORS[0], host), lang, entities)
                marker = _done_marker(url)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(str(n))
                log.info(
                    "[%d/%d] %s via %s: %d edits kept in %.0f s",
                    i,
                    len(jobs),
                    Path(url).name,
                    host.split("/")[2],
                    n,
                    time.monotonic() - t0,
                )
            except BaseException as e:  # stop both workers; rerun resumes
                errors.append(e)
                raise

    threads = [threading.Thread(target=worker, args=(h,)) for h in MIRRORS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
