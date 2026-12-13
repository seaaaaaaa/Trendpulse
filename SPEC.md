# TrendPulse — Data Science Portfolio Project

> **How to use this file:** this is `SPEC.md`, the source of truth for the project. Part A is the full design report; Part B is the working prompt for Claude Code. Changes to settled decisions are logged in `DECISIONS.md`.

---

# PART A — Project report

## 1. One-line pitch

**TrendPulse: predicting what the world will care about next.** Using Wikipedia pageviews plus related free Wikimedia data, predict which movies, series, songs and games will rise or fall in attention over the next week and month, whether a new trend will be a short fad or last, how long it will survive, how attention spreads across languages/countries, and what *causes* renewed attention.

## 2. Why it stands out

- Relatable to anyone ("Is this a fad?") but technically deep.
- Covers the full data-science skill set: large-scale data engineering, time series, feature engineering, classification/regression, **causal inference**, rigorous leakage-free backtesting, explainability, and communication.
- Live, dated predictions (7-day forecasts published weekly by an automated job, plus a monthly report) → verifiable track record.
- Unique angle: Thai and Korean/Japanese Wikipedia vs English (cross-language spread).

## 3. Scope (settled — start small, then scale)

| Choice | Scope |
|---|---|
| Languages | English, Thai, Korean (+ Japanese optional) |
| Domains | Films, TV series, songs, video games (via Wikidata "instance of") |
| Article universe | Articles that ever appeared in a daily top-1,000 list for those languages (~30k–80k) |
| Years | 2016–2025 for training/testing; live data afterwards |
| Granularity | Daily; also weekly aggregates |
| Expected size | ~100–300M rows → Parquet + DuckDB on a laptop |

**Start tiny:** English only, films only, 2 years → build the whole pipeline end to end → then scale up.

## 4. Data sources (all free / official)

| Source | What it gives | Notes |
|---|---|---|
| Wikimedia Pageviews API | Daily views per article (since July 2015), daily top-1,000 per language, top-by-country (privacy-bucketed) | Filter agent = `user` to exclude bots. Set a descriptive User-Agent; rate limits apply. |
| Wikimedia pageview dump files | Bulk historical pageviews | Use for history instead of millions of API calls. |
| Wikidata (SPARQL / dumps) | Type, genre, release/publication date, country, original language, cast, studio/network/platform, franchise/sequel, IMDb ID, language sitelinks | Automatic labels + event dates. |
| MediaWiki API (revisions) | Edit counts, unique editors, article creation date, length growth, talk-page activity | Editors often react before the public. |
| Language links + creation dates | When each language version of an article appeared | Cross-language spread signal. |
| Wikipedia Clickstream (monthly dumps) | Where readers came from (search, internal links, external) | Available only for some languages — check coverage. |
| Link graph (pagelinks) | Incoming links, trending neighbours | Network features. |
| Optional joins via Wikidata IDs | IMDb non-commercial datasets (ratings, votes), Netflix official Top 10 (weekly, since mid-2021) | Event/outcome enrichment. |

## 5. Data pipeline

1. **Universe building:** pull daily top-1,000 lists per language → candidate articles.
2. **History:** per-article daily views from dumps (bulk) + API (recent/live).
3. **Entity resolution:** map titles → Wikidata QIDs (handles renames/redirects and links languages).
4. **Labelling:** Wikidata "instance of" → domain; release dates → event anchors.
5. **Cleaning:**
   - Remove Main Page, special pages, obvious bot/automated spikes (e.g. desktop-only spikes, single-day absurd peaks).
   - Handle redirects and page moves.
   - Mark recurring seasonal articles.
6. **Storage:** Parquet partitioned by language/month; DuckDB for queries.

## 6. Features (all must be computable at time *t* — no future info)

- **Attention shape:** views last 1/7/28 days, growth rates, acceleration, peak-so-far, days since first spike.
- **Editing activity:** edits and unique editors last 7 days, article age, length growth, talk-page edits.
- **Cross-language:** number of language versions, new versions this week, which languages rose first.
- **Referral mix (clickstream):** share from search vs internal vs external.
- **Network:** incoming links, number of trending linked articles.
- **Metadata (Wikidata):** domain, genre, country, original language, platform, franchise/sequel, days to/since release.
- **Text:** embedding of the article's lead paragraph.
- **Calendar:** day of week, holidays, seasonality indicators.

⚠️ **Leakage traps:** Wikidata facts that only become known later (awards, box office, end dates) must NOT be used as features for earlier dates. Topic/cluster definitions and normalisation statistics must be fit on training-period data only.

## 7. Research questions & methods

### Q1. Core prediction models (three linked tasks)

Shared definitions (frozen in `DEFINITIONS.md` before modelling):
- **Normal level:** an article's trailing 28-day median daily views (computed only from data up to *t*), scaled to the horizon length.
- **Spike / trend onset:** e.g. 7-day views ≥ 5× its 90-day baseline and ≥ N views.
- All models: gradient boosting (LightGBM) + SHAP explanations.
- Report results separately for **scheduled** trends (release date known in Wikidata before *t*) and **unscheduled** trends (deaths, viral news). The second group is expected to be far harder.

#### Q1a. Rise or fall (all articles, scored daily)
- Every article, every day *t*: will its views rise or fall over the next *h* days?
- Horizons: **h = 7 days** and **h = 30 days** (one model per horizon).
- Target: `log(views over next h days / normal level × h)`; labels **rise** (≥ 2×), **fall** (≤ 0.5×), **flat** otherwise. Thresholds are frozen in `DEFINITIONS.md`.
- Evaluated as a ranking: precision@k for top risers and top fallers, PR-AUC per class.
- Baselines: persistence ("next h days = last h days"), seasonal-naive (same period last year), mean reversion ("after a spike, it falls back to normal"). Mean reversion will be strong after spikes; the model must beat it, not just persistence.

#### Q1b. Fad vs lasting (triggered at spike onset)
- Using the first 7 days after spike onset, predict:
  - Total views over the next 30/90 days (regression, log scale).
  - Peak size.
  - **Fad vs lasting** (classification), e.g. lasting = views at day 90 still ≥ X% of peak. Define and freeze the rule before modelling.
- Baselines: persistence, simple decay curve fit on early days.

#### Q1c. Trend survival: how long will it last?
- For each active trend, on each day it is still alive: predict the full survival curve → median remaining duration and P(still trending at day 7 / 30 / 90).
- Trend **end** event: views stay below 2× the normal level for 7 consecutive days (exact rule frozen in `DEFINITIONS.md`).
- Model: **discrete-time hazard model with LightGBM**: one row per trend-day, predicting P(trend ends today | still alive); chaining the daily hazards gives the survival curve.
- Baselines: Kaplan–Meier per domain; Weibull AFT (lifelines).
- Trends still running at a fold's cut-off are **right-censored**, never dropped (dropping them biases durations short).
- Cross-check with Q1b: P(lasting) from the classifier should agree with P(survive to day 90) from the survival model; report large disagreements.
- Descriptive add-on: attention decay ("attention half-life"), comparing exponential vs power-law decay per domain.

### Q2. Which domains hold attention longest?
- Compare half-life distributions across films / series / songs / games; survival analysis (time until attention falls below threshold), Kaplan–Meier + Cox model.

### Q3. Cross-language spread
- Does interest rise on Korean/Japanese/Thai Wikipedia before English (or vice versa)?
- Lead–lag: cross-correlation, Granger causality per entity; distribution of lead times.
- Predict "will this go global?" from early single-language attention.

### Q4. Causal: the "Stranger Things effect"
- Does a new release (film/series/season) cause renewed attention to related older articles (songs, actors, source books, earlier films)?
- Related articles via Wikidata links; **synthetic control** / difference-in-differences against similar unaffected articles.
- Report effect size with uncertainty (placebo tests, permutation inference).

### Q5. Real trends vs normal cycles
- Seasonal decomposition (STL) to separate recurring patterns (Christmas songs, Halloween films) from genuine trends; change-point detection (`ruptures`) for lifecycle stages (emerging → growing → peaking → declining).

## 8. Evaluation

- **Rolling-origin backtest** (train ≤ year Y, test on year Y+1, for several Y). Report mean and spread across folds.
- **Purge gap:** leave a gap of *h* days (7 or 30, matching the horizon; 90 for Q1b's day-90 label) between the end of training and the start of testing. Otherwise training labels read views from the test period. Enforced by a pytest leakage test.
- Metrics:
  - Rise/fall ranking (Q1a): precision@10, recall@10 for risers and fallers, PR-AUC per class (rare positives — don't use accuracy).
  - Regression: MAE / MAPE on log views, peak error.
  - Fad vs lasting (Q1b): PR-AUC + **calibration** (Brier score, reliability plot).
  - Survival (Q1c): concordance index (C-index), integrated Brier score, calibration of P(alive) at day 7/30/90, MAE on median duration for trends that have ended.
  - **Lead time:** how many days before the peak the model first flagged it.
- Must beat baselines; report honestly if it doesn't.
- Bootstrap confidence intervals for key metrics.
- Error analysis: false alarms vs misses, by domain and language.
- **Live test:**
  - **Weekly, automated and silent:** a GitHub Action runs every Monday, publishes dated 7-day rise/fall forecasts to the repo, and scores the previous week's forecasts. No human reading needed.
  - **Monthly report (the human-facing one):** 30-day risers and fallers, new trends with fad/lasting probability and expected duration, and a scorecard of that month's weekly forecasts.

## 9. Outputs

- **Streamlit dashboard:** search any topic → attention history, rise/fall outlook for 7 and 30 days with uncertainty, fad-vs-lasting score, expected-duration survival curve, top reasons (SHAP), cross-language timeline.
- **Monthly "radar" report** (auto-generated markdown): 30-day risers and fallers, new trends with fad/lasting and expected duration, scorecard of the weekly 7-day forecasts.
- **Written findings / blog post** with 1–2 headline results (e.g. "Songs hold attention 2× longer than films", "Korean Wikipedia leads English by ~N days for K-dramas").
- Clear README: question → data → method → results → limitations.

## 10. Tech stack (suggested)

Python 3.11+, `uv`, DuckDB, Polars/pandas, PyArrow/Parquet, `requests` with retries + caching, `SPARQLWrapper` for Wikidata, statsmodels, LightGBM, SHAP, lifelines (survival models), scikit-survival (C-index, integrated Brier score), ruptures (change points), a synthetic-control package (e.g. `pysyncon`) or own implementation, sentence-transformers (text embeddings), Streamlit, pytest, GitHub Actions (weekly live-prediction job + monthly report).

## 11. Risks & rules

- Respect Wikimedia API etiquette: descriptive User-Agent with contact, low request rate, use dumps for bulk.
- Pageview spikes can be bots or Google doodles/news → cleaning step + documented filters.
- Wikipedia data is CC-licensed; IMDb data is non-commercial only (fine for a portfolio, must credit).
- Keep raw data out of git (gitignored `data/`); commit small samples for reproducibility.

## 12. Milestones

| Phase | Goal | Done when |
|---|---|---|
| 0 | Repo, tooling, config, tiny scope (EN, films, 2 yrs) | Tests pass; config defines scope |
| 1 | Ingestion: top lists + per-article history → Parquet | Tiny dataset queryable in DuckDB |
| 2 | Wikidata mapping + labels + cleaning | Each article has QID, domain, release date; bot spikes flagged |
| 3 | EDA + definitions frozen (normal level, spike, rise/fall thresholds, fad vs lasting, trend end) | `DEFINITIONS.md` written before modelling |
| 4 | Features (leak-free) + baselines | Baseline backtest report |
| 5a | Rise/fall models, 7-day and 30-day (Q1a) + SHAP | Beats baselines (incl. mean reversion) or documents why not; stop for approval |
| 5b | Fad vs lasting model (Q1b) + calibration | Beats baselines, calibrated; stop for approval |
| 5c | Survival/duration model (Q1c) + Q1b cross-check | Beats Kaplan–Meier / Weibull baselines on C-index & IBS; stop for approval |
| 6 | Scale up: Thai + Korean, 4 domains, 2016–2025 | Full dataset pipeline reproducible |
| 7 | Q2 survival, Q3 lead–lag, Q5 seasonality/lifecycles | Findings notebook + charts |
| 8 | Q4 causal (synthetic control + placebo tests) | Effect estimates with uncertainty |
| 9 | Dashboard + weekly silent job + monthly report | 7-day forecasts auto-published & scored weekly; monthly report auto-generated |
| 10 | README, blog post, demo video | Portfolio-ready |

---

# PART B — Prompt for Claude Code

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

## Suggested repo layout (Claude Code may refine)

```
trendpulse/
├── SPEC.md  PROGRESS.md  DECISIONS.md  DEFINITIONS.md  README.md
├── config/scope.yaml          # languages, domains, years
├── src/trendpulse/
│   ├── ingest/                # pageviews_api.py, dumps.py, top_lists.py, wikidata.py, revisions.py, clickstream.py
│   ├── clean/                 # bots.py, redirects.py, seasonal.py
│   ├── features/              # attention.py, editing.py, crosslang.py, metadata.py, text.py, calendar.py
│   ├── models/                # baselines.py, rise_fall.py, fad_vs_lasting.py, survival.py, decay.py
│   ├── analysis/              # survival.py, leadlag.py, causal_synth.py, lifecycle.py
│   └── evaluation/            # backtest.py, metrics.py, calibration.py
├── notebooks/                 # EDA + findings (call src/)
├── reports/                   # findings notes, monthly radar, weekly forecast logs
├── app/                       # Streamlit dashboard
├── tests/
├── data/                      # gitignored
└── .github/workflows/         # tests + weekly live prediction + monthly report
```
