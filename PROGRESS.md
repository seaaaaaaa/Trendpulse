# PROGRESS

_Last updated: 2026-12-16 (Checkpoint 4 done: all four checkpoints complete)_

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

## Checkpoint 3: complete (2026-12-15)
- LightGBM per task and fold (D25), compared with the best baseline by paired bootstrap (D26); SHAP, calibration, error analysis.
- PR-AUC, LightGBM (in use) vs best baseline: rise 7 days English 0.121 vs 0.053, Korean 0.212 vs 0.127, Thai 0.187 vs 0.130; fad vs lasting 0.79 / 0.82 / 0.73 vs 0.53 / 0.61 / 0.59. All paired CIs exclude zero.
- Survival (D27): median trend 7 days (film) / 10–12 (TV); Cox C-index 0.767 on 2022–2026; agrees with LightGBM (rank correlation 0.72–0.82).
- Findings (D28): titles trend first in their home language; growth at day 7 and TV predict lasting; a sequel's trend doubles views of the earlier film for ~4 weeks (English +106%, placebo +12%).
- Film/TV (D29, D30): watch-lists ranked within film and within TV; shared, separate and blend models routed by use case (`usecase_choice.csv`); "both agree" badge (English TV 7-day picks: 91% right vs 59–65%).
- Improvement (D31): new features (last year's change, mobile share, sequel/prequel) + tuning chosen on 2021; rise/fall PR-AUC up in every language (refitted English 7 days 0.106 → 0.121, 30 days 0.143 → 0.167), adopted; fad model unchanged.
- Round 2 (D32): LambdaRank, 3 seeds, TV weekly rhythm, local release dates; nothing passed the stricter rule. Training made reproducible. All Checkpoint 3 tables and figures refitted with the adopted setup (`models/setup.py`).
- Report: `reports/checkpoint3/README.md`; recap: `reports/checkpoint3/RECAP.md`.

## Checkpoint 4: complete (2026-12-16)
- Final models (D33): 3 tasks × shared / film / TV, fitted as `Fold(2027)` (training rows to 2026-12-01), frozen in `data/models/`.
- Live data (D34): daily pageview dumps (identical to the monthly dump on 2026-11-30, incl. the top-1,000 lists) and the recent-changes API for edits (within 1–2% of the history dump; English reverts +10%). Contact for Wikimedia's User-Agent: the repo URL.
- Weekly job (D35): `trendpulse weekly` → data, labels and features in `data/live/gold`, predictions for the newest Monday, scores for matured predictions → `data/live/out`. GitHub Actions every Tuesday; data carried in a `state` release, outputs in a `live` release (predictions as release assets, not commits: a change to SPEC §9).
- Dashboard: `dashboard/app.py` (watch-lists with SHAP reasons and badges, live trends with P(lasting) and survival curves, track record, findings).
- Project README; 68 tests.
- First live predictions: Monday 2026-12-14. First 7-day results: 2026-12-22; first 30-day results: 2027-01-19.
- Report: `reports/checkpoint4/README.md`; recap: `reports/checkpoint4/RECAP.md`.

## To do by the user (one time)
- `gh auth login`, then `scripts/bootstrap_state.sh` (creates the `state` and `live` releases).
- `gh secret set TRENDPULSE_CONTACT` with the repo URL.
- Deploy `dashboard/app.py` on Streamlit Community Cloud.
