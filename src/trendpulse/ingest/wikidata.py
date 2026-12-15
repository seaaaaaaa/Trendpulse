"""Wikidata: which en/th/ko articles are films / TV series (/ songs / video games), plus
metadata for the modelled domains.

Two sources, joined on the Wikidata ID (QID):
1. `page_props` dumps per wiki (enwiki/kowiki/thwiki): page_id -> QID for every page.
   This links articles to Wikidata without any title matching, so renames don't matter.
2. QLever SPARQL (fast Wikidata endpoint): the QIDs in each domain's class tree
   (P31/P279*), and static metadata. Queries are kept simple (no sitelink/title joins):
   QLever limits each client to 600 s of query time per hour, and title joins were slow.

LEAKAGE RULE: only facts that are known at or before the prediction date may become
features. We fetch release/start dates, genre, country, original language and broadcaster.
We deliberately do NOT fetch awards, box office, review scores, end dates, episode/season
counts or sitelink counts (they accumulate after the fact).
"""

from __future__ import annotations

import gzip
import io
import logging
import re
import shutil
import time
from collections.abc import Callable

import polars as pl
import requests

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.http import PoliteSession, user_agent

log = logging.getLogger(__name__)

ENDPOINT = "https://qlever.dev/api/wikidata"
PAGE_PROPS_URL = "https://dumps.wikimedia.org/{wiki}/latest/{wiki}-latest-page_props.sql.gz"

PREFIXES = """
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

# ------------------------------------------------------------------ page_props

_WIKIBASE_ROW = re.compile(rb"\((\d+),'wikibase_item','(Q\d+)'")


def parse_page_props(lines: io.BufferedIOBase | list[bytes]) -> pl.DataFrame:
    """Extract (page_id, qid) from the page_props SQL dump's INSERT statements."""
    ids: list[int] = []
    qids: list[str] = []
    # Row tuples may sit on the INSERT line itself or on the lines after it (newer dumps put
    # one tuple per line), so every line is scanned; the regex only matches page_props rows.
    for line in lines:
        if b"wikibase_item" not in line:
            continue
        for m in _WIKIBASE_ROW.finditer(line):
            ids.append(int(m.group(1)))
            qids.append(m.group(2).decode())
    return pl.DataFrame({"page_id": ids, "qid": qids}, schema={"page_id": pl.Int64, "qid": pl.String})


def fetch_page_props(lang: str) -> pl.DataFrame:
    out = paths.PAGE_PROPS / f"{lang}.parquet"
    if out.exists():
        return pl.read_parquet(out)
    wiki = f"{lang}wiki"
    raw = paths.DATA / "raw" / "page_props" / f"{wiki}-page_props.sql.gz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(PAGE_PROPS_URL.format(wiki=wiki), headers={"User-Agent": user_agent()}, stream=True) as r:
        r.raise_for_status()
        with open(raw, "wb") as f:
            shutil.copyfileobj(r.raw, f, 4 * 1024 * 1024)
    with gzip.open(raw, "rb") as f:
        df = parse_page_props(f)  # type: ignore[arg-type]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    raw.unlink()
    log.info("page_props %s: %d pages with a QID", lang, df.height)
    return df


# ------------------------------------------------------------------ SPARQL


def sparql_csv(session: PoliteSession, query: str, tries: int = 6) -> pl.DataFrame:
    """Run a query; when QLever's per-client time budget is used up, wait as long as it
    asks and retry."""
    for _ in range(tries):
        try:
            r = session.post(ENDPOINT, data={"query": PREFIXES + query}, headers={"Accept": "text/csv"}, timeout=900)
            return pl.read_csv(io.StringIO(r.text), infer_schema=False)
        except (
            requests.HTTPError,
            requests.exceptions.RetryError,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as e:
            resp = getattr(e, "response", None)
            text = resp.text if resp is not None else str(e)
            m = re.search(r"retry in (\d+)s", text)
            if not m and isinstance(e, requests.HTTPError) and "budget" not in text:
                raise
            # dropped connections / exhausted retries: wait for the budget window to free up
            wait = int(m.group(1)) + 5 if m else 300
            log.warning("QLever budget used up; waiting %d s", wait)
            time.sleep(wait)
    raise RuntimeError("QLever kept rejecting the query")


def _cached(name: str, make: Callable[[], pl.DataFrame]) -> pl.DataFrame:
    """Each query result is saved on its own, so a rerun only redoes what is missing."""
    f = paths.WIKIDATA / "parts" / f"{name}.parquet"
    if f.exists():
        return pl.read_parquet(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    df = make()
    df.write_parquet(f)
    log.info("%s: %d rows in %.0f s", name, df.height, time.monotonic() - t0)
    return df


def _values(classes: list[str]) -> str:
    return " ".join(f"wd:{c}" for c in classes)


def class_members_query(classes: list[str]) -> str:
    return f"SELECT DISTINCT ?item WHERE {{ VALUES ?cls {{ {_values(classes)} }} ?item wdt:P31/wdt:P279* ?cls . }}"


def property_query(classes: list[str], prop: str) -> str:
    return (
        f"SELECT DISTINCT ?item ?value WHERE {{ VALUES ?cls {{ {_values(classes)} }} "
        f"?item wdt:P31/wdt:P279* ?cls . ?item wdt:{prop} ?value . }}"
    )


def label_query(classes: list[str], lang: str) -> str:
    return (
        f"SELECT DISTINCT ?item ?value WHERE {{ VALUES ?cls {{ {_values(classes)} }} "
        f'?item wdt:P31/wdt:P279* ?cls . ?item rdfs:label ?value FILTER(LANG(?value) = "{lang}") }}'
    )


_QID = r"(Q\d+)$"


def fetch_domain_qids(cfg: Scope, session: PoliteSession) -> pl.DataFrame:
    """(qid, domain). An item in several domains keeps the first in config order."""
    frames = []
    for priority, (domain, spec) in enumerate(cfg.domains.items()):
        q = class_members_query(spec.classes)
        df = _cached(f"members_{domain}", lambda q=q: sparql_csv(session, q))
        frames.append(
            df.select(pl.col("item").str.extract(_QID).alias("qid")).with_columns(
                domain=pl.lit(domain), priority=pl.lit(priority)
            )
        )
    return (
        pl.concat(frames)
        .drop_nulls("qid")
        .sort("priority")
        .unique("qid", keep="first", maintain_order=True)
        .select("qid", "domain")
    )


def fetch_entities(cfg: Scope | None = None, session: PoliteSession | None = None) -> pl.DataFrame:
    """(lang, page_id, qid, domain) for every en/th/ko page whose Wikidata item is in a domain."""
    cfg = cfg or scope()
    session = session or PoliteSession()
    qids = fetch_domain_qids(cfg, session)
    frames = [fetch_page_props(lang).with_columns(lang=pl.lit(lang)) for lang in cfg.languages]
    ent = pl.concat(frames).join(qids, on="qid").select("lang", "page_id", "qid", "domain")
    log.info("entities:\n%s", ent.group_by("lang", "domain").len().sort("lang", "domain"))
    return ent


# Static metadata: one small query per property. Allowed properties only (module docstring).
METADATA_PROPS = {
    "publication_date": "P577",
    "start_date": "P580",
    "country": "P495",
    "original_language": "P364",
    "genre": "P136",
    "broadcaster": "P449",
}


def fetch_metadata(
    keep_qids: pl.Series, cfg: Scope | None = None, session: PoliteSession | None = None
) -> pl.DataFrame:
    """Static metadata for modelled-domain items, one row per qid: earliest date for dates,
    first value (sorted, so deterministic) for multi-valued properties."""
    cfg = cfg or scope()
    session = session or PoliteSession()
    classes = [c for d in cfg.model_domains for c in cfg.domains[d].classes]
    out = pl.DataFrame({"qid": keep_qids.unique()})
    columns: dict[str, str] = {k: property_query(classes, v) for k, v in METADATA_PROPS.items()}
    # display names come from the article titles in the dumps (native script per language)
    for col, q in columns.items():
        df = _cached(f"meta_{col}", lambda q=q: sparql_csv(session, q))
        df = df.with_columns(pl.col("item").str.extract(_QID).alias("qid")).join(out.select("qid"), on="qid")
        if col.endswith("_date"):
            df = df.with_columns(pl.col("value").str.slice(0, 10).str.to_date(strict=False))
            df = df.group_by("qid").agg(pl.col("value").min().alias(col))
        else:
            if not col.startswith("label_"):
                df = df.with_columns(pl.col("value").str.extract(_QID))
            df = df.sort("value").group_by("qid").agg(pl.col("value").first().alias(col))
        out = out.join(df, on="qid", how="left")
    return out


def build(cfg: Scope | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    cfg = cfg or scope()
    session = PoliteSession()
    paths.ENTITIES.mkdir(parents=True, exist_ok=True)
    ent = fetch_entities(cfg, session)
    ent.write_parquet(paths.ENTITIES / "entities.parquet")
    modelled = ent.filter(pl.col("domain").is_in(cfg.model_domains))["qid"]
    meta = fetch_metadata(modelled, cfg, session)
    paths.WIKIDATA.mkdir(parents=True, exist_ok=True)
    meta.write_parquet(paths.WIKIDATA / "metadata.parquet")
    return ent, meta


def fetch_follows(cfg: Scope | None = None, session: PoliteSession | None = None) -> pl.DataFrame:
    """(qid, prev_qid): film `qid` follows film `prev_qid` (P155), e.g. a sequel and the film
    before it. Used only by the difference-in-differences study, never as a model feature."""
    cfg = cfg or scope()
    session = session or PoliteSession()
    # items that are directly films (P31 = Q11424, most films) joined with P155: small and fast. The
    # class-tree join (P31/P279*) was too slow for QLever's time budget, and all P155 pairs too large.
    # The result is then filtered locally to our film list (both sides).
    q = "SELECT ?item ?value WHERE { ?item wdt:P31 wd:Q11424 . ?item wdt:P155 ?value . }"
    df = _cached("rel_follows_direct_film", lambda: sparql_csv(session, q))
    films = _cached("members_film", lambda: sparql_csv(session, class_members_query(cfg.domains["film"].classes)))
    film_qids = films.select(pl.col("item").str.extract(_QID).alias("qid")).drop_nulls()["qid"]
    pairs = df.select(
        pl.col("item").str.extract(_QID).alias("qid"), pl.col("value").str.extract(_QID).alias("prev_qid")
    ).drop_nulls()
    return pairs.filter(
        pl.col("qid").is_in(film_qids.implode()) & pl.col("prev_qid").is_in(film_qids.implode())
    ).unique()


# Countries whose release dates matter for our three Wikipedias (D32).
RELEASE_PLACES = {"Q30": "us", "Q884": "ko", "Q869": "th"}


def fetch_local_release(session: PoliteSession | None = None) -> pl.DataFrame:
    """(qid, place, release): publication dates (P577) qualified with a place of publication
    (P291) in the US, South Korea or Thailand, earliest per qid and place. One query per place
    and no class filter (a class join made QLever drop the connection); callers join to their
    own QIDs. Used as a model feature (features/extra.py, D32)."""
    session = session or PoliteSession()
    head = (
        "PREFIX p: <http://www.wikidata.org/prop/>\n"
        "PREFIX ps: <http://www.wikidata.org/prop/statement/>\n"
        "PREFIX pq: <http://www.wikidata.org/prop/qualifier/>\n"
    )
    parts = []
    for qid, place in RELEASE_PLACES.items():
        q = head + f"SELECT ?item ?date WHERE {{ ?st pq:P291 wd:{qid} . ?item p:P577 ?st . ?st ps:P577 ?date . }}"
        df = _cached(f"rel_release_{place}", lambda q=q: sparql_csv(session, q))
        parts.append(df.with_columns(pl.lit(place).alias("place")))
    return (
        pl.concat(parts)
        .select(
            pl.col("item").str.extract(_QID).alias("qid"),
            "place",
            pl.col("date").str.slice(0, 10).str.to_date(strict=False).alias("release"),
        )
        .drop_nulls()
        .group_by("qid", "place")
        .agg(pl.col("release").min())
        .sort("qid", "place")
    )
