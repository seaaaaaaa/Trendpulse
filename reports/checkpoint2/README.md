# Checkpoint 2 — Baseline backtest

_2026-12-14 · TrendPulse · status: **complete**_

## What was built

- **Language-wide traffic features** (`features/market.py`): the language's own film/TV trend, plus each article's growth relative to it. The feature is for the Korean August 2023 shift found in Checkpoint 1, and it picks it up. In the week of 2023-07-17, 31% of Korean articles rose ≥ 1.5× (normally about 8%), and `mkt_ratio_base` climbs from 0 to 0.7.
- **Backtest harness** (`models/backtest.py`):
  - test years 2022, 2023, 2024, 2025 and 2026 (to November)
  - each fold trains on all earlier years
  - training rows within 30 days of the test year are purged
- **Scoring** (`models/metrics.py`):
  - PR-AUC, precision@10, macro-F1, MAE, Brier and calibration error (ECE)
  - 95% intervals from a bootstrap that resamples whole weeks (rise/fall) or months (trends), because one news event moves many articles at once
- **Baselines** (`models/baselines.py`), each fitted per language on its fold's training years only:

  | Task | Baseline | What it does |
  |---|---|---|
  | Rise/fall | No change | Predicts no change; the RISE score is constant, so it ranks at chance |
  | Rise/fall | Momentum | Last week's change continues: `change = growth_7` |
  | Rise/fall | Momentum (fitted) | Logistic + linear regression on the article's own momentum: growth over 7 and 28 days, ratio to its 28-day average and to its baseline |
  | Fad vs lasting | Base rate | Training share of lasting trends for the same language and film/TV |
  | Fad vs lasting | Momentum | Still growing at day 7? (`ep_growth_since_onset`) |
  | Fad vs lasting | Decay curve (fitted) | Logistic regression on how far the trend has fallen from its peak by day 7 |

- **Size:** 20.5M rise/fall test predictions per horizon and 69,145 test trends. The whole backtest runs in about 1.5 minutes.
- **Tests:** 45 in total, 10 of them new for the backtest:
  - the purge keeps every training label out of the test year
  - fitted baselines give identical predictions when the test labels are shuffled, so they never see them
  - the fast binned PR-AUC matches the exact value within 0.005
  - the market features don't use the future

## Key numbers

All numbers are pooled over test years 2022–2026. PR-AUC at chance equals the share of positives.

![Rise/fall baselines](figures/risefall_pr_auc.png)

**Rise/fall, next 7 days**

| | Share that rise | No change PR-AUC | Momentum | **Momentum (fitted)** | Fitted precision@10 | Fitted macro-F1 (no change) |
|---|---|---|---|---|---|---|
| English | 4.6% | 0.046 | 0.049 | **0.053** [0.052, 0.054] | 0.07 | 0.40 (0.32) |
| Korean | 8.6% | 0.086 | 0.072 | **0.127** [0.122, 0.132] | 0.15 | 0.35 (0.29) |
| Thai | 8.1% | 0.081 | 0.066 | **0.130** [0.124, 0.136] | 0.17 | 0.37 (0.30) |

**Rise/fall, next 30 days:** fitted momentum PR-AUC is 0.073 for English, 0.153 for Korean and 0.174 for Thai. The chance levels are 0.064, 0.104 and 0.100.

![Fad vs lasting baselines](figures/fad_pr_auc.png)

**Fad vs lasting (at day 7 of a trend)**

| | Share lasting | Base rate | **Momentum** | **Decay curve** | Best precision@10 |
|---|---|---|---|---|---|
| English | 12.9% | 0.20 | 0.52 [0.50, 0.53] | 0.53 [0.52, 0.54] | 0.93 |
| Korean | 18.5% | 0.27 | 0.61 [0.57, 0.65] | 0.56 [0.53, 0.60] | 0.54 |
| Thai | 15.4% | 0.21 | 0.53 [0.46, 0.59] | 0.59 [0.52, 0.66] | 0.31 |

**What the baselines show**

1. **Attention reverts.** Raw momentum ranks rises *below* chance in every language and horizon. An article that grew last week is usually coming off a spike: half of all trends are over within 7–12 days. Any model has to learn this.
2. **English rises are hard to call from momentum alone:** only 1.15× chance. Korean and Thai are 1.5–1.7×, because their small view counts swing more predictably. This is the bar the LightGBM models must clear in Checkpoint 3.
3. **Lasting trends show early.** Whether a trend is still growing at day 7 ranks lasting trends 3–4× better than chance. In English, 93% of each month's top-10 picks lasted 30+ days. Film vs TV alone reaches only about 1.5× chance.
4. **Results are stable across years:**
   - English fitted momentum stays at 1.12–1.19× chance every year from 2022 to 2026, including the 2026 decline.
   - Korean dips from 1.64× (2022) to about 1.4–1.5× from 2023 on, after the traffic shift.
5. **Film is easier than TV for rise/fall.** Fitted precision@10 at 7 days is 0.09 vs 0.04 in English, and 0.23 vs 0.13 in Thai. Film releases bring sharp, predictable bumps.
6. **Calibration:**
   - Fitted rise/fall probabilities are well calibrated overall: ECE 0.002–0.016.
   - They are over-confident at the extremes. Articles given ≥ 20% chance of a rise in English actually rose 6–12% of the time. Those bins hold under 1% of the rows.
   - The decay-curve model is under-calibrated for TV (ECE 0.06–0.08), because it is fitted on film and TV together.
   - Checkpoint 3 calibrates explicitly.

## How to run

```bash
uv run trendpulse features              # adds the language-wide traffic features (~3 min)
uv run trendpulse backtest-baselines    # all folds, baselines, metrics -> tables/ (~1.5 min)
uv run pytest                           # 45 tests
```

Tables in `tables/`:
- `risefall_metrics.csv`: every metric with 95% CI, by horizon, model, language and film/TV/all
- `risefall_by_year.csv`: point estimates per test year
- `fad_metrics.csv`: the same as `risefall_metrics.csv`, for fad vs lasting
- `*_calibration.csv`: reliability tables

## Leakage risks and how each is handled

| Risk | Guard |
|---|---|
| Training labels reading test-year views | 30-day purge before each test year. **Test:** the latest training row plus 30 days is before January 1 of the test year, for every fold |
| Fitted baselines seeing test labels | Fits use only the fold's training rows. **Test:** shuffling the test labels changes no prediction |
| Thresholds or settings tuned on test years | Thresholds frozen at Checkpoint 1 from 2020–2021. No baseline hyperparameters were tuned |
| Ties giving a constant-score model an unfair precision@10 | Ties are broken at random, with a fixed seed. "No change" scores exactly the base rate |
| Over-tight confidence intervals | The bootstrap resamples whole weeks or months, not rows |
| Censoring at the end of the data | Trends still running on 2026-11-30 with under 30 days observed have an unknown label and are left out. That removes 233 trends (0.3% of test trends), almost all from late 2026: a small bias toward fads in the last test year |

## Interview questions

**1. Why is "last week's growth continues" worse than guessing?**
Most attention spikes are short: the median trend lasts 7–12 days. An article whose views just jumped is usually at or near its peak, so next week it is more likely to fall than rise. Momentum in attention data mostly signals *mean reversion*. The fitted version learns this from the training years and beats chance.

**2. Why bootstrap by week instead of by row?**
Rows aren't independent. A big release, an award show or a holiday moves thousands of articles in the same week. Resampling single rows treats 20M predictions as 20M independent tests and gives intervals that are far too narrow. Resampling whole weeks keeps that shared shock together, so the interval reflects how much the result would change in a different set of weeks.

**3. Why PR-AUC and precision@10 rather than accuracy or ROC-AUC?**
Only 5–10% of article-weeks rise ≥ 1.5×. A model that always says "no rise" is over 90% accurate and useless, and ROC-AUC can look good while the top of the list is mostly wrong. PR-AUC measures how clean the high-scoring predictions are. Precision@10 matches how the dashboard will be used: of the 10 titles flagged each week, how many actually rose?
