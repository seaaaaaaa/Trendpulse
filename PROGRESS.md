# PROGRESS

_Last updated: 2026-12-13_

## Done
- Repo, uv + Python 3.12, ruff/pytest/mypy, CI workflow (`.github/workflows/tests.yml`).
- `config/scope.yaml` (fast-track scope) with validation (`src/trendpulse/config.py`).
- Polite HTTP client: User-Agent with contact from `.env`, rate limit, retries, cache (`http.py`).
- Monthly dump pipeline: resumable two-host download → en/th/ko Parquet archive → delete raw (`ingest/dumps.py`). Full run started 2026-12-13, newest month first.
- Wikidata sitelinks + metadata via QLever, cached per query (`ingest/wikidata.py`).
- Daily pageviews builder (`ingest/pageviews.py`), labels: eligibility, trend episodes, rise/fall targets (`labels/`).
- SPEC.md (fast track + scope update), DECISIONS.md (D1–D15), DEFINITIONS.md (draft).
- Tests: per-day decoding (Python + SQL), episode rules (gaps, censoring, frozen baseline), lasting label, eligibility, rise/fall targets, config validation, User-Agent.

## Next (to Checkpoint 1: data ready)
- Finish the 83-month download (~10–12 h).
- Build entities (title → page id), the daily pageviews table and labels on all months.
- Data-quality checks: views vs. the Pageviews API for sample articles, match rates, bot-spike flags.
- Propose per-language thresholds from 2020–2022 data → freeze DEFINITIONS.md.

## Open questions
- Freeze the per-language thresholds (the user decides at Checkpoint 1).
- `TRENDPULSE_CONTACT` in `.env` still needs filling in by the user. It's only needed for API calls (top-1,000 lists, the live job), not for dumps.
