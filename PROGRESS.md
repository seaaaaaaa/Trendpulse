# PROGRESS

_Last updated: 2026-12-14_

## Done
- Repo, uv + Python 3.12, ruff/pytest/mypy, CI on every push.
- `config/scope.yaml` (fast-track scope) with validation.
- Polite HTTP client: User-Agent with contact from `.env`, rate limit, retries, cache.
- **Pageview dumps:** resumable two-host download → en/th/ko Parquet archive → delete raw. Running since 2026-12-13, newest month first.
- **Wikidata:** `page_props` (page_id → QID) + QLever class lists and metadata.
  - Articles: en 183,828 films / 61,651 TV; ko 29,427 / 10,277; th 3,673 / 2,889.
  - Songs and games are stored too. 30,310 film/TV items have articles in 2+ languages.
- **Edit-history ingest** (mediawiki_history dumps). It runs after the pageview download.
- **Daily table and labels:**
  - daily film/TV views per page id, all titles counted (D18)
  - top-1,000 lists computed from the archive (D19)
  - causal bot-spike cleaning (D20)
  - eligibility, trend episodes, rise/fall targets
- **Features:** attention, trend history, top-1,000, editing, calendar + holidays, cross-language signals, Wikidata metadata, and first-week trend features.
- **Tests (31):**
  - leakage: the whole chain recomputed on data cut off at t must match, and a planted look-ahead is caught
  - an end-to-end run on synthetic data
  - decoding, label rules, bot rule, editing windows
- **Smoke test on the newest 14 months (D16, correctness only):** all steps run in seconds to minutes, with no infinite values and only expected missing values.
- **Quality check vs the official Pageviews API:** 26 of 30 single-title pages match exactly, and the total difference is 0.1%.

## Next (to Checkpoint 1: data ready)
- Pageview download finishes (expected ~10:30–11:30 on 2026-12-14), then the edit history (~3 h).
- Full rebuild: daily table → top-1,000 → labels → features.
- Threshold proposal from 2020–2021 → the user decides → freeze DEFINITIONS.md.
- Checkpoint 1 report: `reports/checkpoint1/`.

## Open questions
- Freeze the per-language thresholds (the user decides at Checkpoint 1).
- `TRENDPULSE_CONTACT` in `.env` for the weekly live job's API calls.
