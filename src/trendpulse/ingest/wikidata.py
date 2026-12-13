"""Wikidata: which en/th/ko articles are films / TV series (/ songs / video games), plus
metadata for the modelled domains.

Uses the QLever Wikidata endpoint (fast, no 60 s timeout) through the polite cached session.

LEAKAGE RULE: only facts that are known at or before the prediction date may become
features. We fetch release/start dates, genre, country, original language and broadcaster.
We deliberately do NOT fetch awards, box office, review scores, end dates, episode/season
counts or sitelink counts (they accumulate after the fact).
"""

from __future__ import annotations

import io
import logging
import re
import time
from collections.abc import Callable

import polars as pl
import requests

from trendpulse import paths
from trendpulse.config import Scope, scope
from trendpulse.http import PoliteSession

log = logging.getLogger(__name__)

ENDPOINT = "https://qlever.dev/api/wikidata"

PREFIXES = """
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX schema: <http://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""


def _wikis(langs: list[str]) -> str:
    return " ".join(f"<https://{lang}.wikipedia.org/>" for lang in langs)


def sparql_csv(session: PoliteSession, query: str, tries: int = 4) -> pl.DataFrame:
    """Run a query; QLever gives each client a query-time budget per hour, so when the
    budget is used up we wait the number of seconds it asks for and retry."""
    for _ in range(tries):
        try:
            r = session.post(ENDPOINT, data={"query": PREFIXES + query}, headers={"Accept": "text/csv"}, timeout=600)
            return pl.read_csv(io.StringIO(r.text), infer_schema=False)
        except (requests.HTTPError, requests.exceptions.RetryError) as e:
            # HTTPError carries the body; RetryError means urllib3 already retried 429/5xx.
            resp = getattr(e, "response", None)
            text = resp.text if resp is not None else str(e)
            m = re.search(r"retry in (\d+)s", text)
            if not m and isinstance(e, requests.HTTPError) and "budget" not in text:
                raise
            wait = int(m.group(1)) + 5 if m else 300
            log.warning("QLever budget used up; waiting %d s", wait)
            time.sleep(wait)
    raise RuntimeError("QLever kept rejecting the query")


def sitelinks_query(classes: list[str], langs: list[str]) -> str:
    values = " ".join(f"wd:{c}" for c in classes)
    return f"""
SELECT ?item ?wiki ?title WHERE {{
  VALUES ?cls {{ {values} }}
  ?item wdt:P31/wdt:P279* ?cls .
  ?article schema:about ?item ; schema:isPartOf ?wiki ; schema:name ?title .
  VALUES ?wiki {{ {_wikis(langs)} }}
}}"""


def fetch_entities(cfg: Scope | None = None, session: PoliteSession | None = None) -> pl.DataFrame:
    """One row per (lang, qid): title (underscored, as in the dumps) and domain.
    An item matching several domains keeps the first in config order (film before tv)."""
    cfg = cfg or scope()
    session = session or PoliteSession()
    frames = []
    for priority, (domain, spec) in enumerate(cfg.domains.items()):
        query = sitelinks_query(spec.classes, cfg.languages)
        df = _cached(f"sitelinks_{domain}", lambda q=query: sparql_csv(session, q))
        log.info("%s: %d sitelinks", domain, df.height)
        frames.append(df.with_columns(pl.lit(domain).alias("domain"), pl.lit(priority).alias("priority")))
    df = (
        pl.concat(frames)
        .with_columns(
            pl.col("item").str.extract(r"(Q\d+)$").alias("qid"),
            pl.col("wiki").str.extract(r"https://(\w+)\.wikipedia").alias("lang"),
            pl.col("title").str.replace_all(" ", "_").alias("title"),
        )
        .sort("priority")
        .unique(subset=["lang", "qid"], keep="first", maintain_order=True)
        .select("lang", "qid", "title", "domain")
        .sort("lang", "domain", "qid")
    )
    return df


# Static metadata: one small query per property (one big OPTIONAL/GROUP BY query blew
# through QLever's per-client time budget). Allowed properties only, see module docstring.
METADATA_PROPS = {
    "publication_date": "P577",
    "start_date": "P580",
    "country": "P495",
    "original_language": "P364",
    "genre": "P136",
    "broadcaster": "P449",
}


def property_query(classes: list[str], langs: list[str], prop: str) -> str:
    values = " ".join(f"wd:{c}" for c in classes)
    return f"""
SELECT DISTINCT ?item ?value WHERE {{
  VALUES ?cls {{ {values} }}
  ?item wdt:P31/wdt:P279* ?cls .
  ?a schema:about ?item ; schema:isPartOf ?w .
  VALUES ?w {{ {_wikis(langs)} }}
  ?item wdt:{prop} ?value .
}}"""


def label_query(classes: list[str], langs: list[str], label_lang: str) -> str:
    values = " ".join(f"wd:{c}" for c in classes)
    return f"""
SELECT DISTINCT ?item ?value WHERE {{
  VALUES ?cls {{ {values} }}
  ?item wdt:P31/wdt:P279* ?cls .
  ?a schema:about ?item ; schema:isPartOf ?w .
  VALUES ?w {{ {_wikis(langs)} }}
  ?item rdfs:label ?value FILTER(LANG(?value) = "{label_lang}")
}}"""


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


def fetch_metadata(cfg: Scope | None = None, session: PoliteSession | None = None) -> pl.DataFrame:
    """Static metadata for modelled domains, one row per qid (first value for multi-valued
    properties, earliest date for dates)."""
    cfg = cfg or scope()
    session = session or PoliteSession()
    classes = [c for d in cfg.model_domains for c in cfg.domains[d].classes]
    qid = r"(Q\d+)$"
    out: pl.DataFrame | None = None
    columns = {
        **{k: ("prop", v) for k, v in METADATA_PROPS.items()},
        **{f"label_{lang}": ("label", lang) for lang in cfg.languages},
    }
    for col, (kind, arg) in columns.items():
        q = property_query(classes, cfg.languages, arg) if kind == "prop" else label_query(classes, cfg.languages, arg)
        df = _cached(f"meta_{col}", lambda q=q: sparql_csv(session, q))
        df = df.with_columns(pl.col("item").str.extract(qid).alias("qid"))
        if col.endswith("_date"):
            df = df.with_columns(pl.col("value").str.slice(0, 10).str.to_date(strict=False))
            df = df.group_by("qid").agg(pl.col("value").min().alias(col))
        else:
            if kind == "prop":
                df = df.with_columns(pl.col("value").str.extract(qid))
            df = df.sort("value").group_by("qid").agg(pl.col("value").first().alias(col))
        out = df if out is None else out.join(df, on="qid", how="full", coalesce=True)
    assert out is not None
    return out


def build(cfg: Scope | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    cfg = cfg or scope()
    session = PoliteSession()
    paths.WIKIDATA.mkdir(parents=True, exist_ok=True)
    ent = fetch_entities(cfg, session)
    ent.write_parquet(paths.WIKIDATA / "sitelinks.parquet")
    meta = fetch_metadata(cfg, session)
    meta.write_parquet(paths.WIKIDATA / "metadata.parquet")
    return ent, meta
