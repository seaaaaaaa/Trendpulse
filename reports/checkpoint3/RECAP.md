# Recap after Checkpoint 3

_2026-12-15_

## Where we are

| # | Checkpoint | Status |
|---|---|---|
| 1 | Data ready | ✅ Done (2026-12-14) |
| 2 | Baseline backtest | ✅ Done (2026-12-14) |
| 3 | **Final models (LightGBM, SHAP, calibration), survival analysis, findings** | ✅ Done (2026-12-15) |
| 4 | Streamlit dashboard, weekly predictions job, README | Next |

## Your decisions so far

| When | Decision |
|---|---|
| Fast-track plan | en/th/ko; films and TV; 2020-01 to 2026-11; 4 checkpoints; every Wikidata film/TV article, not a top-1,000 list |
| Scope update | Rise/fall at 7 and 30 days, fad vs lasting, survival analysis; 30-day purge |
| Checkpoint 1 | Thresholds frozen: trending English 1,000 / Korean 150 / Thai 175; eligibility 20 / 5 / 5 |
| Checkpoint 2 | You commit and push the code yourself. I give you commit messages and don't run git |

Added by me this checkpoint, recorded in DECISIONS.md:
- **D25:** LightGBM setup: one model per task and fold, English sampled, validation window for early stopping, calibration and class weights.
- **D26:** comparisons with baselines are paired (same rows, same resamples).
- **D27:** Cox with a piecewise fix for the proportional-hazards failure.
- **D28:** designs for the lead–lag and sequel difference-in-differences findings.
- **D29, D30 (your decisions):** film and TV watch-lists ranked separately; shared, separate and blend models each serve the list they suit; a "both agree" badge.
- **D31 (your request):** an improved rise/fall model (new features + tuning), adopted after one honest 2022–2026 test; the fad model stays.
- **D32 (your request):** round 2 (LambdaRank, seed averaging, TV weekly rhythm, local release dates). Nothing passed the stricter second-look rule. Training made fully reproducible; everything refitted once with the adopted setup.

## What Checkpoint 3 delivered

- **LightGBM models** for rise/fall (7 and 30 days, class + change, plus a binary ranking score) and fad vs lasting, with SHAP, calibration and an error analysis. Full backtest in ~100 minutes with the tuned setup.
- **Survival analysis:** Kaplan–Meier curves, a Cox model validated on unseen years, and a consistency check with LightGBM.
- **Three findings,** each with confidence intervals; the sequel study also has a placebo.
- **12 figures and 42 tables** in `reports/checkpoint3/`. `trendpulse checkpoint3-findings` rebuilds everything after the backtest in ~10 seconds.
- **57 tests** (12 new): fold internals, label isolation for LightGBM, the DiD recovering a planted effect with a null placebo, the variant rules (choice, blend, agreement badge), that the new features see nothing after t, the weekly-rhythm detector, and a reproducible category encoder.

## What we learned

- **LightGBM clears the Checkpoint 2 bar everywhere:**

  | PR-AUC | Rise, 7 days | Fad vs lasting |
  |---|---|---|
  | English | 0.121 (baseline 0.053, chance 0.046) | 0.79 (0.53, chance 0.13) |
  | Korean | 0.212 (0.127, 0.086) | 0.82 (0.61, 0.19) |
  | Thai | 0.187 (0.130, 0.081) | 0.73 (0.59, 0.15) |

- **The weekly top 10 is mostly right** (precision@10: English 0.95, Korean 0.62, Thai 0.49). That is the core of the Checkpoint 4 dashboard.
- **Rises are mostly "already started":** the top signal is day t's views against the 7-day average. The model also learns that high past peaks revert, that spiky articles spike again, and (since D31) what the same article did in the same weeks last year.
- **Whether a trend lasts is mostly decided in week one:** still growing at day 7, TV, more editors. These signals predict surviving the first month, not how long a lasting trend goes on (the piecewise Cox fit).
- **Titles trend first in their home language;** for Korean titles, Korean and English start together.
- **A sequel roughly doubles attention to the earlier film** for about a month. The first two designs failed their placebo checks (regression to the mean, then non-comparable controls). The fixed design and the remaining small placebo effect are both in the report.
- **Film and TV are now ranked separately,** and each list uses its best model (shared, separate or blend; the differences are small).
- **The "both agree" badge is a strong confidence signal:** English TV 7-day picks both models make are right 91% of the time, vs 59–65% for picks only one model makes.
- **Tuning and new features improved rise/fall** in every language (refitted English PR-AUC 0.106 → 0.121 at 7 days, 0.143 → 0.167 at 30 days). Features and tuning each gave about half. The same approach didn't help fad vs lasting, so that model stays.
- **Round 2 found nothing more that is clearly real.** LambdaRank and local release dates didn't help. Seed averaging adds ~0.001. The TV weekly rhythm improved lasting in every language (Thai +0.013) but within noise: the best lead for later.
- **Small differences need care:** row order alone moved PR-AUC by up to 0.007 before the reproducibility fix.

## Still open

- `TRENDPULSE_CONTACT` in `.env`, needed by Checkpoint 4's weekly job.

## Next: Checkpoint 4


- **Streamlit dashboard:**
  - this week's watch-lists: all titles, top films and top TV series per language, each from its chosen model, with the "both agree" badge and SHAP reasons
  - live trends with P(lasting) and a survival curve
  - the three findings as interactive charts
- **Weekly predictions job** (GitHub Actions): fetch the newest pageviews, rebuild features, publish dated predictions every Monday, and score the previous ones automatically.
- **Project README:** what it does, headline results, how to run it, limitations.
