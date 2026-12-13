# TrendPulse — Data Science Portfolio Project

> **How to use this file:** this is `SPEC.md`, the source of truth for the project. Part A is the design (fast-track version, 2026-12-13); Part B is the original working prompt for Claude Code, with the overrides listed above it. Every change to a settled decision is logged in `DECISIONS.md`; frozen definitions live in `DEFINITIONS.md`.

---

# PART A — Project report (fast track)

## 1. One-line pitch

**TrendPulse: predicting what the world will care about next.** Using Wikipedia pageviews plus free Wikimedia data for English, Thai and Korean Wikipedia, predict which films and TV series will rise or fall in attention over the next week and month, whether a new trend will be a short fad or last, how long it will survive, and which language's readers notice first.

## 2. Why it stands out

- Relatable ("Is this a fad?") but technically deep: large-scale data engineering, time series, leak-free feature engineering, classification + regression, survival analysis, a causal case study, rigorous backtesting, explainability.
- Unique angle: Thai and Korean Wikipedia vs English, linked by Wikidata ID (e.g. do K-dramas trend on Korean Wikipedia first?).
- Live, dated weekly predictions → verifiable track record.

## 3. Scope (settled)

| Choice | Scope |
|---|---|
| Languages | English, Thai, Korean (`en`, `th`, `ko`), linked across languages by Wikidata QID |
| Domains modelled | Films, TV series (incl. TV seasons) — from Wikidata "instance of" (P31/P279*) |
| Domains stored, not modelled | Songs, video games — kept behind a config flag so they never need a re-download |
| Article universe | **Every** en/th/ko article that Wikidata labels as one of the domains above (no popularity filter) |
| Time window | January 2020 → latest complete month (2026-11 at setup) |
| Granularity | Daily views; weekly (Monday) snapshots for rise/fall |

## 4. Data sources

| Source | What it gives | Notes |
|---|---|---|
| Wikimedia `pageview_complete` monthly dumps (agent = user) | Daily human views per article, split by access (desktop / mobile) | Bulk history. ~282 GB for 83 months; processed one month at a time. |
| Wikimedia Pageviews API | Daily top-1,000 lists per language; recent days for the live job | Top-1,000 is **a feature only**, never a filter. |
| Wikidata (QLever SPARQL endpoint) | Domain, release/start date, country, original language, genre, broadcaster, cross-language links | Only facts known before *t* (see §6). |
| MediaWiki history / revisions | Edits and unique editors per article per day | Editing-activity features. |

## 5. Data pipeline

1. **Dumps, one month at a time:** download (resumable, split across two hosts) → keep en/th/ko Wikipedia rows → Parquet archive → delete raw → mark month done. Newest months first, so development can start on the latest 3 months while the rest downloads.
2. **Entities:** Wikidata → (lang, QID, title, domain); titles → page ids via the dumps (page ids survive renames).
3. **Daily pageviews table:** decode the archive for entity page ids → `silver/pageviews` (lang, page_id, date, access, views).
4. **Cleaning:** sum access types for "human views"; flag desktop-only absurd single-day spikes as likely automated; mark seasonal articles.
5. **Storage:** Parquet partitioned by language/month; DuckDB views over the Parquet files.

**Leak fix — eligibility (replaces "ever in a top-1,000 list"):** on each day *t*, an article is eligible only if it already existed by *t* AND its median daily views over the 28 days ending *t* ≥ a per-language minimum (start: en 20, ko 5, th 5). Exact rules in `DEFINITIONS.md`.

## 6. Features (all computable at time *t* — no future info)

- **Attention:** views over the last 1/7/28 days, growth rates, acceleration, ratio to 90-day baseline, peak so far, days since last trend, top-1,000 membership/rank.
- **Editing:** edits and unique editors over the last 7/28 days, article age.
- **Cross-language:** does the same QID have an article in the other languages yet; is it already trending in another language; views ratio across languages.
- **Wikidata metadata:** domain, TV vs film, country, original language, genre, broadcaster, days since release/start (only when release ≤ *t*), days to release (only within 365 days ahead).
- **Calendar:** day of week, month, Thai / Korean / US public holidays.

⚠️ **Never used as features:** awards, box office, review scores, end dates, episode/season counts, number of language sitelinks (all accumulate after the fact). Thresholds, normalisation and encoders are fit on training folds only.

## 7. Prediction tasks and analyses

### T1. Rise / fall (horizons 7 and 30 days)
- Prediction points: every eligible article on each **Monday** snapshot.
- Target: `change_h = log(mean views t+1..t+h / mean views t-6..t)` (with +1 smoothing, see `DEFINITIONS.md`). Classes: **RISE** ≥ log 1.5, **FALL** ≤ −log 1.5, else **STABLE**. Raw change kept as a regression target.
- Model: LightGBM per horizon (classifier + regressor) + SHAP.
- Baselines: "no change" (predict STABLE / change 0) and momentum (last week's change continues).

### T2. Fad vs lasting
- Event: trending onset (frozen definition: 7-day average ≥ 3× the 90-day baseline AND ≥ per-language minimum).
- Lasting = trending ≥ 30 days in a row after onset (gaps ≤ 2 days); else fad. Predicted from the first 7 days after onset.
- Model: LightGBM + SHAP + calibration. Baselines: momentum, simple decay curve fit on the first 7 days.

### T3. Survival: how long does a trend last?
- Duration: onset → first day it stops trending (below threshold for more than 2 days). Trends still running at the end of the data are **right-censored**, not dropped.
- Kaplan–Meier curves by language and film vs TV; median duration with confidence intervals.
- Cox proportional hazards model on features from the first 7 days after onset; check the proportional-hazards assumption (Schoenfeld residuals) and fix violations (stratify / time-varying terms).
- Consistency with T2: P(lasting) from the classifier vs survival probability at day 30, on the same trends.

### Findings
1. **Which language trends first?** For QIDs trending in more than one language, compare onset dates (e.g. K-dramas: ko before en/th?), with bootstrap CIs.
2. **Fad vs lasting signals:** what in the first 7 days separates them (SHAP, survival covariates).
3. **One small difference-in-differences case study** (e.g. a new season → views of earlier seasons / related titles vs similar untreated articles) with a placebo check.

## 8. Evaluation

- **Yearly rolling-origin backtest** (train ≤ year Y, test on year Y+1, several Y). Mean and spread across folds.
- **30-day purge gap** between the end of training data and the start of each test period (labels look up to 30 days ahead). Enforced by a test.
- **Leakage test:** features for day *t* computed from data truncated at *t* must equal features computed from the full data.
- Metrics, all broken down by language and film vs TV, with bootstrap CIs:
  - T1: macro-F1, PR-AUC for RISE, precision@10 for top predicted risers, MAE for the change, calibration.
  - T2: PR-AUC, precision@10, Brier score + reliability plot.
  - T3: median durations with CIs, concordance (C-index), PH-assumption checks.
- Must beat baselines; report plainly if not. Error analysis: false alarms vs misses by language and film vs TV.
- **Live test:** a weekly job publishes dated predictions every Monday and scores past ones automatically.

## 9. Outputs

- **Streamlit dashboard:** en / th / ko side by side — attention history, 7- and 30-day rise/fall outlook, fad-vs-lasting probability, expected trend duration, top reasons (SHAP).
- **Weekly dated predictions** (auto-generated, committed to the repo) + scoring of past weeks.
- **README:** question → data → method → results → limitations → future work.

## 10. Tech stack

Python 3.12, `uv`, DuckDB, Polars, PyArrow/Parquet, `requests` with retries + cache, QLever SPARQL for Wikidata, indexed_bzip2 (multi-core decompression), LightGBM, SHAP, scikit-learn (metrics, calibration), lifelines (Kaplan–Meier, Cox), statsmodels (DiD), Streamlit, pytest, ruff, mypy, GitHub Actions (tests + weekly prediction job).

## 11. Risks & rules

- Wikimedia etiquette: descriptive User-Agent (contact from `.env`, never committed), low request rates, dumps for bulk.
- Pageview spikes can be bots or news → cleaning step + documented filters.
- Wikidata snapshot is current: articles deleted before the snapshot are missing (small survivorship bias, documented).
- Wikipedia data is CC-licensed; credit Wikimedia.
- Raw data stays out of git (`data/` is gitignored); small samples in `data_samples/`.

## 12. Checkpoints (the only planned stops)

| # | Checkpoint | Contents |
|---|---|---|
| 1 | **Data ready** | All months archived; daily film/TV table; entities + metadata; eligibility; trending episodes; proposed per-language thresholds → freeze `DEFINITIONS.md` |
| 2 | **Baseline backtest** | Rolling backtest harness with 30-day purge + leakage tests; baselines for T1 (no change, momentum; 7 and 30 days) and T2 (momentum, decay curve) |
| 3 | **Final models + findings** | LightGBM T1 (7, 30 days) and T2 + SHAP + calibration; T3 survival (KM, Cox, PH checks, consistency with T2); findings 1–3 |
| 4 | **Dashboard + README** | Streamlit dashboard, weekly dated predictions job, README |

At each checkpoint: what was built, key numbers, how to run it, leakage risks, and 3 likely interview questions with short answers. No stops in between unless a decision is genuinely the user's.

## 13. Future work (cut from the fast track)

Songs and video games as modelled domains (data already stored), Wikipedia clickstream (referral mix), link-network features, text embeddings of lead paragraphs, a full lead–lag study (cross-correlation, Granger causality per entity), a full synthetic-control study, more languages (e.g. Japanese).

---

# PART B — Prompt for Claude Code

> **Fast-track overrides (2026-12-13):** the 4 checkpoints in Part A §12 replace items 1–3 below (phase-by-phase stops, tiny scope, approval after Phase 5). DEFINITIONS.md covers the definitions in Part A §7. Everything else in Part B still applies.

Paste this as your first message in Claude Code (with this file saved as `SPEC.md` in the repo root):

```
You are my senior data scientist pair for a portfolio project. Read SPEC.md fully before doing anything. It is the source of truth; Part A contains decisions that are already settled.

Context about me: computer engineering student at Chulalongkorn University building a standout data science portfolio. I want rigorous, honest analysis and clear communication more than fancy models.

How to work:
1. Work phase by phase using the milestone table in SPEC.md §12. Start with Phase 0 at the TINY scope (English Wikipedia, films only, 2 years). Do not scale up until I approve Phase 5.
2. At the end of each phase, stop, summarise what you built and found, show how to run it, and wait for my go-ahead.
3. Before each phase, propose a short plan and ask me only about decisions that are genuinely mine. Use sensible defaults for everything else and state them.
4. Keep PROGRESS.md (done / next / open questions), DECISIONS.md (choices with reasons) and DEFINITIONS.md (spike, breakout, fad vs lasting — frozen before modelling).
5. Leakage is the #1 risk. Every feature must be computable at prediction time t using only data available then. Fit cleaning thresholds, normalisation and any clustering on training data only. Never use Wikidata facts that become known later (awards, box office) as features for earlier dates. Add tests that check for leakage where possible.
6. Evaluation: rolling-origin backtests only, never random splits. Always compare to baselines (persistence, simple decay). Report uncertainty (bootstrap CIs). If a model doesn't beat a baseline, say so plainly.
7. Data handling: use Wikimedia dumps for bulk history and the API only for recent/live data. Set a descriptive User-Agent with a contact placeholder I will fill in, cache responses, add retries with backoff, keep request rates low. Store data as Parquet in a gitignored data/ folder; query with DuckDB.
8. Code standards: Python 3.11+, uv, type hints, pytest, ruff. Analysis in small, reproducible scripts or notebooks that call library code in src/ (no logic hidden only in notebooks).
9. Communication: each analysis phase ends with a short markdown findings note with charts. Charts must have clear titles, labelled axes and a one-line takeaway.
10. When something in SPEC.md looks wrong or infeasible, tell me and suggest an alternative instead of silently changing it.

Start now with Phase 0: propose the repo structure, config for scope, data layout (Parquet partitions, DuckDB views) and tooling, then wait for my approval before writing code.
```

## Repo layout (current)

```
Trendpulse/
├── SPEC.md  PROGRESS.md  DECISIONS.md  DEFINITIONS.md  README.md
├── pyproject.toml  uv.lock  .python-version
├── config/scope.yaml          # languages, domains, period, thresholds
├── src/trendpulse/
│   ├── config.py  paths.py  http.py  db.py  cli.py
│   ├── ingest/                # dumps.py, wikidata.py, pageviews.py, toplists.py, revisions.py
│   ├── clean/                 # bots.py, seasonal.py
│   ├── labels/                # eligibility.py, trending.py, risefall.py
│   ├── features/              # attention.py, editing.py, crosslang.py, metadata.py, calendar.py
│   ├── models/                # baselines.py, risefall.py, fad.py, survival.py
│   ├── evaluation/            # backtest.py, metrics.py, calibration.py
│   └── analysis/              # language_lead.py, did.py
├── notebooks/  reports/  app/  tests/  data_samples/
├── data/                      # gitignored
└── .github/workflows/         # tests + weekly predictions
```
