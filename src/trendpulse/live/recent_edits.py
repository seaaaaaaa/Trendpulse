"""Live edits: the MediaWiki recent-changes feed, for days after the edit-history dump.

The mediawiki_history dumps (ingest/edits.py) are monthly, so a weekly job reads newer edits from
the API's recentchanges list (kept for 30 days; English has ~115k article edits a day, about 230
requests a day at 500 per request). Rows are mapped to the silver/edits schema:

  editor        hash(user name), DuckDB's hash() as in ingest/edits.py, so editor counts line up
  is_bot        the edit's bot flag            (history: user is a bot by group or name)
  is_anon       an IP edit or a temporary account (names starting with "~")
  is_revert     tagged mw-undo / mw-rollback / mw-manual-revert (history: identity revert)
  was_reverted  tagged mw-reverted
  bytes_diff    newlen - oldlen
  page_created  the timestamp of a page-creation row, else null (history: from the page record)

`compare()` checks these against the history dump on days both cover.
"""

from __future__ import annotations

import datetime as dt
import logging
import time

import duckdb
import polars as pl

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.http import PoliteSession

log = logging.getLogger(__name__)

EDITS = paths.DATA / "silver" / "edits"
REVERT_TAGS = {"mw-undo", "mw-rollback", "mw-manual-revert"}
RETENTION_DAYS = 30
# Wikimedia API limits (mediawiki.org/wiki/Wikimedia_APIs/Rate_limits, new in 2026): 200 requests a
# minute with a User-Agent that has contact details, about 10 without. We stay below both.
PER_MINUTE_WITH_CONTACT = 150
PER_MINUTE_WITHOUT = 8


def session() -> PoliteSession:
    from trendpulse.http import user_agent

    per_minute = PER_MINUTE_WITHOUT if "contact-not-set" in user_agent() else PER_MINUTE_WITH_CONTACT
    http = scope().http.model_copy(update={"max_requests_per_second": per_minute / 60})
    return PoliteSession(http, cache=False)


def api(lang: str) -> str:
    return f"https://{lang}.wikipedia.org/w/api.php"


def fetch(lang: str, start: dt.datetime, end: dt.datetime, sess: PoliteSession | None = None) -> pl.DataFrame:
    """Every article edit / creation in [start, end) (UTC)."""
    s = sess or session()
    params = {
        "action": "query",
        "list": "recentchanges",
        "rcnamespace": 0,
        "rctype": "edit|new",
        "rcprop": "title|ids|sizes|flags|user|timestamp|tags",
        "rclimit": 500,
        "rcdir": "newer",
        "rcstart": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rcend": (end - dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format": "json",
        "formatversion": 2,
        "maxlag": 5,
    }
    rows: list[dict] = []
    while True:
        r = s.get(api(lang), params=params).json()
        if "error" in r:
            if r["error"].get("code") == "maxlag":
                time.sleep(5)
                continue
            raise RuntimeError(f"recentchanges {lang}: {r['error']}")
        for c in r["query"]["recentchanges"]:
            tags = set(c.get("tags", []))
            user = c.get("user", "")
            rows.append(
                {
                    "page_id": c["pageid"],
                    "ts": c["timestamp"],
                    "user": user,
                    "is_bot": bool(c.get("bot", False)),
                    "is_anon": bool(c.get("anon", False)) or user.startswith("~"),
                    "is_revert": bool(tags & REVERT_TAGS),
                    "was_reverted": "mw-reverted" in tags,
                    "bytes_diff": (c.get("newlen") or 0) - (c.get("oldlen") or 0),
                    "is_new": c["type"] == "new",
                }
            )
        if "continue" not in r:
            break
        params.update(r["continue"])
    schema = {
        "page_id": pl.Int64,
        "ts": pl.String,
        "user": pl.String,
        "is_bot": pl.Boolean,
        "is_anon": pl.Boolean,
        "is_revert": pl.Boolean,
        "was_reverted": pl.Boolean,
        "bytes_diff": pl.Int64,
        "is_new": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema)


def to_silver(raw: pl.DataFrame, page_ids: pl.Series) -> pl.DataFrame:
    """Our articles only, in the silver/edits schema (editor hashed exactly like ingest/edits.py)."""
    df = raw.filter(pl.col("page_id").is_in(page_ids.implode())).with_columns(
        pl.col("ts").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_unit="us")
    )
    con = duckdb.connect()
    con.register("df", df.to_arrow())
    out = con.sql("""
        SELECT page_id, ts, hash("user") AS editor, is_bot, is_anon, is_revert, was_reverted, bytes_diff,
               CASE WHEN is_new THEN ts END AS page_created
        FROM df ORDER BY page_id, ts
    """).pl()
    con.close()
    return out


def last_history_ts(lang: str) -> dt.datetime:
    """Newest edit in the history-dump files (the live files are named rc-*)."""
    con = duckdb.connect()
    ts = con.execute(
        f"SELECT max(ts) FROM read_parquet('{EDITS}/lang={lang}/*.parquet', filename = true) "
        "WHERE NOT regexp_matches(filename, '/rc-')"
    ).fetchall()[0][0]
    con.close()
    return ts


def update(through: dt.date, cfg: Scope | None = None, langs: tuple[str, ...] | None = None) -> dict[str, int]:
    """Fetch whole UTC days after the history dump (or after the last live file) through `through`.
    One file per language and day: edits/lang=xx/rc-YYYY-MM-DD.parquet. A day is fetched once, so
    `through` must be a finished UTC day."""
    cfg = cfg or scope()
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet")
    sess = session()
    oldest = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=RETENTION_DAYS - 1)
    counts = {}
    for lang in langs or tuple(cfg.languages):
        ids = ent.filter(pl.col("lang") == lang)["page_id"]
        # the history dump ends part-way into a day: that day's feed rows start after its last edit
        last = last_history_ts(lang)
        day = last.date()
        n = 0
        while day <= through:
            out = EDITS / f"lang={lang}" / f"rc-{day.isoformat()}.parquet"
            if not out.exists():
                # only a day still missing has to be inside the feed's 30 days
                if day < oldest:
                    raise RuntimeError(f"{lang}: edits for {day} are no longer in the recent-changes feed")
                start = dt.datetime.combine(day, dt.time())
                rows = to_silver(fetch(lang, start, start + dt.timedelta(days=1), sess), ids)
                tmp = out.with_suffix(".tmp")  # a crash must not leave a partial day that is then skipped
                rows.filter(pl.col("ts") > last).write_parquet(tmp, compression="zstd")
                tmp.rename(out)
                n += rows.height
            day += dt.timedelta(days=1)
        counts[lang] = n
        log.info("recent edits %s: %d rows written", lang, n)
    return counts


def compare(lang: str, day: dt.date) -> dict[str, float]:
    """Per-day totals from the feed vs the history dump, for one day both cover."""
    ent = pl.read_parquet(paths.ENTITIES / "entities.parquet").filter(pl.col("lang") == lang)
    start = dt.datetime.combine(day, dt.time())
    live = to_silver(fetch(lang, start, start + dt.timedelta(days=1)), ent["page_id"])
    hist = (
        pl.scan_parquet(str(EDITS / f"lang={lang}" / "2026-*.parquet"))
        .filter(pl.col("ts").is_between(start, start + dt.timedelta(days=1), closed="left"))
        .collect()
    )

    def stats(d: pl.DataFrame) -> dict[str, float]:
        h = d.filter(~pl.col("is_bot"))
        return {
            "edits": d.height,
            "human_edits": h.height,
            "editors": h["editor"].n_unique(),
            "pages": h["page_id"].n_unique(),
            "anon": int(h["is_anon"].sum()),
            "reverts": int(h["is_revert"].sum()),
            "bytes_abs": int(h["bytes_diff"].abs().sum()),
        }

    a, b = stats(live), stats(hist)
    return {f"{k}_feed": a[k] for k in a} | {f"{k}_dump": b[k] for k in b}
