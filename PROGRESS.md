# PROGRESS

_Last updated: 2026-12-14 (Checkpoint 2 done)_

## Done
- Repo, uv + Python 3.12, ruff/pytest/mypy, CI on every push.
- `config/scope.yaml` (fast-track scope) with validation.
- Polite HTTP client: User-Agent with contact from `.env`, rate limit, retries, cache.
- **Pageview dumps:** resumable two-host download → en/th/ko Parquet archive → delete raw. Running since 2026-12-13, newest month first.
- **Wikidata:** `page_props` (page_id → QID) + QLever class lists and metadata.
  - Articles: en 183,828 films / 61,651 TV; ko 29,427 / 10,277; th 3,673 / 2,889.
  - Songs and games are stored too. 30,310 film/TV items have articles in 2+ languages.
- **Edit history: complete** (97 files, two hosts). 22.1M en / 1.0M ko / 0.22M th edits on our articles, 2020-01..2026-11; >99% of film/TV articles have at least one edit.
- **Daily table and labels:**
  - daily film/TV views per page id, all titles counted (D18)
  - top-1,000 lists computed from the archive (D19)
  - causal bot-spike cleaning (D20)
  - eligibility, trend episodes, rise/fall targets
- **Features:** attention, trend history, top-1,000, editing, calendar + holidays, cross-language signals, Wikidata metadata, and first-week trend features.
- **Tests (45):**
  - leakage: the whole chain recomputed on data cut off at t must match, and a planted look-ahead is caught
  - an end-to-end run on synthetic data
  - decoding, label rules, bot rule, editing windows
- **Smoke test on the newest 14 months (D16, correctness only):** all steps run in seconds to minutes, with no infinite values and only expected missing values.
- **Quality check vs the official Pageviews API:** 26 of 30 single-title pages match exactly, and the total difference is 0.1%.

## Checkpoint 1: complete (2026-12-14)
- All 83 pageview months, all 97 edit-history files; full rebuild in about 8 minutes.
- Thresholds frozen (D21): trending English 1,000 / Korean 150 / Thai 175; eligibility 20 / 5 / 5.
- Report: `reports/checkpoint1/README.md`.

## Checkpoint 2: complete (2026-12-14)
- Language-wide traffic features (D24); backtest harness, test years 2022–2026 with a 30-day purge; 6 baselines; block-bootstrap metrics (D22, D23).
- Bar to beat, rise/fall 7 days, PR-AUC: English 0.053, Korean 0.127, Thai 0.130. Fad vs lasting: 0.53 / 0.61 / 0.59.
- Report: `reports/checkpoint2/README.md`; recap: `reports/checkpoint2/RECAP.md`.

## Next (Checkpoint 3: final models + findings)
- LightGBM rise/fall (classifier + regressor, 7 and 30 days) and fad vs lasting; fold-fitted category encoding; SHAP; calibration; error analysis.
- Survival: Kaplan–Meier by language and film/TV with median duration CIs; Cox on first-week features with a PH check; consistency with fad vs lasting.
- Findings: language lead–lag, fad vs lasting signals, one difference-in-differences case with a placebo.

## Open questions
- `TRENDPULSE_CONTACT` in `.env` for the weekly live job's API calls.
