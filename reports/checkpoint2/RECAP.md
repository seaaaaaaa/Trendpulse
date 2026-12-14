# Recap after Checkpoint 2

_2026-12-14_

## Where we are

| # | Checkpoint | Status |
|---|---|---|
| 1 | Data ready | ✅ Done |
| 2 | **Baseline backtest** | ✅ Done (2026-12-14) |
| 3 | Final models (LightGBM, SHAP, calibration), survival analysis, findings | Next |
| 4 | Streamlit dashboard, weekly predictions job, README | |

## Your decisions so far

| When | Decision |
|---|---|
| Fast-track plan | en/th/ko; films and TV; 2020-01 to 2026-11; 4 checkpoints; every Wikidata film/TV article, not a top-1,000 list |
| Scope update | Rise/fall at 7 and 30 days, fad vs lasting, survival analysis; 30-day purge |
| Checkpoint 1 | Thresholds frozen: trending English 1,000 / Korean 150 / Thai 175; eligibility 20 / 5 / 5 |
| Checkpoint 2 | You commit and push the code yourself. I give you commit messages and don't run git |

Added by me this checkpoint, recorded in DECISIONS.md:
- **D22:** the baseline set, including two fitted baselines beyond the plan's list.
- **D23:** how scores and intervals are computed.

## What Checkpoint 2 delivered

- **A language-wide traffic feature** that captures the Korean August 2023 shift.
- **A backtest for test years 2022–2026:** each year is tested with models trained only on earlier years, with a 30-day purge. Tests prove no label or fit sees the test year.
- **Six baselines, all scored** with 95% intervals by language and film/TV. The full run takes about 1.5 minutes.

## What we learned

- **Attention reverts.** "Last week's growth continues" is worse than guessing. A model has to learn that spikes fade.
- **The bar for Checkpoint 3:**

  | | Rise/fall, 7 days | Fad vs lasting |
  |---|---|---|
  | English | PR-AUC 0.053 (chance 0.046) | 0.53 (chance 0.13) |
  | Korean | 0.127 (chance 0.086) | 0.61 (chance 0.19) |
  | Thai | 0.130 (chance 0.081) | 0.59 (chance 0.15) |

- **English rises are the hardest:** momentum gets only 1.15× chance. Cross-language, editing, release-date and market features have to carry it.
- **Lasting trends are visible at day 7:** still growing means likely to last. The open question for Checkpoint 3 is whether LightGBM can add to that.
- **The results hold every year from 2022 to 2026,** including the 2026 decline.

## Still open

- `TRENDPULSE_CONTACT` in `.env`, needed by Checkpoint 4.

## Next: Checkpoint 3

- **LightGBM:**
  - rise/fall classifier and regressor, at 7 and 30 days
  - a fad vs lasting classifier
  - categories encoded inside each fold
  - SHAP explanations and probability calibration
  - error analysis by language and film vs TV
- **Survival analysis:**
  - Kaplan–Meier curves with median durations and CIs, by language and film/TV
  - a Cox model on first-week features, with a proportional-hazards check
  - a check that it agrees with fad vs lasting
- **Findings:**
  - which language trends first
  - what separates fads from lasting trends
  - one difference-in-differences case study with a placebo check
