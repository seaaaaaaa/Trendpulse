# Recap after Checkpoint 1

_2026-12-14_

## Where we are

| # | Checkpoint | Status |
|---|---|---|
| 1 | **Data ready** | ✅ Done (2026-12-14) |
| 2 | Baseline backtest: rise/fall and fad vs lasting baselines | Next |
| 3 | Final models (LightGBM, SHAP, calibration), survival analysis, findings | |
| 4 | Streamlit dashboard, weekly predictions job, README | |

## What TrendPulse predicts (unchanged since the scope update)

Film and TV attention on English, Korean and Thai Wikipedia:
1. **Rise or fall:** will an article's views rise ≥ 1.5×, fall, or stay stable over the next 7 and 30 days? Predicted every Monday.
2. **Fad or lasting:** after a trend's first 7 days, will it last 30+ days?
3. **Survival:** how long does a trend last? Measured with Kaplan–Meier curves and a Cox model.

Plus three findings: which language trends first, what separates fads from lasting trends, and one difference-in-differences case study with a placebo check.

## Decisions you've made so far

| When | Decision |
|---|---|
| Fast-track plan | en/th/ko only; films and TV only; 2020-01 to 2026-11; 4 checkpoints |
| Fast-track plan | No top-1,000 article list: every Wikidata film/TV article, eligibility from the past 28 days only (prevents a leak) |
| Scope update | Rise/fall at 7 and 30 days and survival analysis back in; 30-day gap between training and test data |
| **Checkpoint 1** | **Thresholds frozen:** trending minimum English 1,000 / Korean 150 / Thai 175; eligibility minimum 20 / 5 / 5 |

Decisions I made along the way and recorded in DECISIONS.md:
- **D18:** an article's views count every title it was viewed under.
- **D19:** the top-1,000 lists come from our own data, not the API.
- **D20:** bot cleaning uses only past days.

## What Checkpoint 1 delivered

- **All the data:** 83 months of pageviews (282 GB downloaded, 65 GB kept) and the full edit history, covering 245k English, 40k Korean and 6.5k Thai film/TV articles.
- **One command rebuilds everything** in about 8 minutes: `uv run trendpulse rebuild`.
- **Model-ready tables:** 27.6M rise/fall rows and 92,256 trends, with 50 features each, all tested for leakage.
- **A data check:** 26 of 30 sampled articles match Wikimedia's official numbers exactly.
- **Report:** `reports/checkpoint1/README.md`, covering numbers, charts, how to run, leakage risks and interview questions.

## What we learned from the data

- **Most trends are fads:** the median trend lasts 7–12 days. **TV trends are 2.8–4.5× more likely to last** than film trends.
- **Korean views nearly doubled in August 2023** and fell back in mid-2025. The rise is real, spread across most articles and on mobile web, not bots. It also doubled the number of new Korean trends, so Checkpoint 2 adds a language-wide traffic feature.
- **Views fell in 2026:** Korean and Thai by about a quarter, English by 7%. The 2026 test year will show whether the models cope.
- **Korean and Thai groups are small:** for example, Thai has 76 lasting film trends over seven years. Their results will have wide confidence intervals.

## Problems hit and fixed

- **Wikidata query limits:** the article lookup was changed to cheaper queries.
- **A real leak, caught by a test:** the "currently trending" flag on quiet days inside a trend depended on whether the trend resumed later. Fixed with the "trend open" window.
- **A broken line in Wikimedia's May 2020 file** stopped the download. Fixed: broken lines are skipped.
- **Slow edit-history download:** fixed by downloading from two servers.

## Still open

- **`TRENDPULSE_CONTACT` in `.env`:** needed before the weekly live job calls the Wikimedia API (Checkpoint 4).

## Next: Checkpoint 2 (baseline backtest)

- A language-wide traffic feature, for the Korean shift.
- A backtest that trains on years up to Y and tests on Y+1, for test years 2022–2026, with the 30-day gap.
- **Rise/fall baselines:** "no change" and momentum, at 7 and 30 days.
- **Fad vs lasting baselines:** momentum and decay curve.
- **Scores:** macro-F1, PR-AUC, precision@10, MAE and calibration, with bootstrap confidence intervals, broken down by language and film vs TV.
