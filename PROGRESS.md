# PROGRESS

_Last updated: 2026-12-14_

## Done
- Repo, uv + Python 3.12, ruff/pytest/mypy, CI workflow (`.github/workflows/tests.yml`).
- `config/scope.yaml` (fast-track scope) with validation (`src/trendpulse/config.py`).
- Polite HTTP client: User-Agent with contact from `.env`, rate limit, retries, cache (`http.py`).
- Monthly dump pipeline: resumable two-host download → en/th/ko Parquet archive → delete raw (`ingest/dumps.py`). Full run started 2026-12-13, newest month first.
- Wikidata: page_props (page_id → QID) + QLever class lists and metadata, cached per query (`ingest/wikidata.py`).
- Daily pageviews builder (`ingest/pageviews.py`), labels: eligibility, trend episodes, rise/fall targets (`labels/`).
- SPEC.md (fast track + scope update), DECISIONS.md (D1–D17), DEFINITIONS.md (draft).
- Features (`features/`): attention (levels, growth, acceleration, ratios to baseline and past peak, volatility), trend history, calendar + TH/KR/US holidays, cross-language signals for the same QID, Wikidata metadata with release timing only in knowable forms, and first-week trend features for fad vs lasting / survival.
- Leakage tests: the whole chain (views → state → episodes → features) recomputed on data cut off at t must match. A planted one-day look-ahead is caught. This found and fixed a real leak in the trend flag (bridged gap days; see DEFINITIONS.md §4).
- Tests: per-day decoding (Python + SQL), episode rules (gaps, censoring, frozen baseline), lasting label, eligibility, rise/fall targets, config validation, User-Agent.

## Next (to Checkpoint 1: data ready)
- Finish the 83-month download (expected ~14:00–15:00 on 2026-12-14).
- Build entities, the daily pageviews table, labels and features on all months (smoke test on the newest months first, D16).
- Data-quality checks: views vs. the Pageviews API for sample articles, match rates, bot-spike flags.
- Propose per-language thresholds from 2020–2022 data → freeze DEFINITIONS.md.

## Open questions
- Freeze the per-language thresholds (the user decides at Checkpoint 1).
- `TRENDPULSE_CONTACT` in `.env` still needs filling in by the user. It's only needed for API calls (top-1,000 lists, the live job), not for dumps.
