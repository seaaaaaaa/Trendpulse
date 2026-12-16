# Checkpoint 3 — Final models and findings

_2026-12-15, refitted 2026-12-16 with the improved rise/fall model (D31)_

> **Which model these numbers describe.** Sections 1–8 show the models **in use**: the improved rise/fall model (D31, section 9) and the original fad vs lasting model. Where the first rise/fall model differed, its number is given in brackets as "first model". Rows are now loaded in a fixed order (D32), which on its own moves PR-AUC by up to ~0.007, so differences smaller than that aren't meaningful.

## What was built

- **LightGBM models**, one per task and test year (2022–2026), trained only on earlier years with the 30-day purge (D25):
  - rise/fall at 7 and 30 days: a 3-class classifier (FALL / STABLE / RISE), a regressor for the raw change, and a binary "rise or not" model whose score ranks the watch-list (D31). It adds last year's change, mobile share and sequel/prequel features, and is trained on 4M English rows with tuned settings.
  - fad vs lasting at day 7 of a trend
  - inside each fold: categories encoded from training rows only, early stopping, isotonic calibration and class weights fitted on a validation window (the last 182 days of training, purged)
- **Paired comparison with the best baseline:** the same rows and the same bootstrap resamples, so the CI is for the difference itself (D26).
- **SHAP** (TreeSHAP from LightGBM) per language, **calibration** tables, and **error analysis**: false alarms vs misses by language and film/TV, results per test year and per traffic tier.
- **Survival analysis** (D27):
  - Kaplan–Meier by language × film/TV
  - a Cox model on trends still running at day 7, with a Schoenfeld proportional-hazards test and a piecewise fix
  - a check that it agrees with the LightGBM fad vs lasting model
- **Three findings** (D28): which language trends first; what separates fads from lasting trends; a difference-in-differences case (does a sequel lift the earlier film?) with a placebo.

## Key numbers

### 1. LightGBM vs the best baseline (test years 2022–2026, 95% CIs)

![PR-AUC](figures/lgbm_pr_auc.png)

| PR-AUC | Rise, 7 days | Rise, 30 days | Fad vs lasting |
|---|---|---|---|
| English | **0.121** vs 0.053 (chance 0.046; first model 0.106) | **0.167** vs 0.073 (0.064; first 0.143) | **0.79** vs 0.53 (0.13) |
| Korean | **0.212** vs 0.127 (0.086; first 0.208) | **0.262** vs 0.153 (0.104; first 0.250) | **0.82** vs 0.61 (0.19) |
| Thai | **0.187** vs 0.130 (0.081; first 0.186) | **0.220** vs 0.174 (0.100; first 0.212) | **0.73** vs 0.59 (0.15) |

- **Every gain is significant.** The paired 95% CI of LightGBM minus the baseline excludes zero for every language, horizon and film/TV split (`tables/*_vs_baseline.csv`).
- **The top 10 per week are mostly right:**

  | Precision@10 (7 days) | LightGBM | First model | Fitted momentum |
  |---|---|---|---|
  | English | 0.95 | 0.94 | 0.07 |
  | Korean | 0.62 | 0.60 | 0.15 |
  | Thai | 0.49 | 0.48 | 0.17 |

- **Other rise/fall metrics:** macro-F1 rises by 0.13–0.17 over the baseline, and the regressor's MAE for the change falls by 0.019–0.025 (log units).
- **Stable over time:** the lead holds in every test year (`tables/risefall_by_year.csv`), including the 2026 decline in views. The improved model is at least as good as the first model in all 30 year × language × horizon cells.
- **Not inflated by easy cases:** fad vs lasting scores the same on trends still open at day 7 (English 0.794 on all trends and on open ones). The 18% of trends that already ended are ranked last by every model.

### 2. What drives the predictions (SHAP)

![SHAP](figures/shap_top_features.png)

- **Rises** (the binary score model): views on day t against the 7-day average, i.e. a rise already starting. Next come the distance from the article's past peak and its long-run level (high levels revert), 28-day volatility (spiky articles spike again), and film vs TV.
- **The new features are used:** "next week last year vs now" is in the top 10 in every language at 7 days, and last year's 30-day change is a top-5 feature at 30 days in English and Korean. Seasonal titles (Christmas films, award-season films) are what the first model was missing.
- **Lasting:** growth since onset, the current level, and how close the day-7 level is to the first-week peak.
- **The same top features in all three languages.** The ranks differ: language-wide traffic and top-1,000 rank matter more in Korean and Thai.

### 3. Calibration and errors

![Calibration](figures/calibration.png)

- **Calibrated:** ECE is 0.001–0.012 for rise/fall and 0.004–0.035 for lasting. Isotonic calibration roughly halves rise/fall ECE for Korean and Thai at 30 days (Thai 0.029 → 0.012). For lasting it changes little (Thai 0.031 → 0.035, a small sample).
- **Rise/fall errors** (`tables/risefall_errors.csv`):
  - 72–84% of predicted RISE rows don't reach +50%, but only 3–10% of those actually fall. Most false alarms grow, just by less than 50%.
  - English misses 78–87% of rises at the macro-F1 cut-off, so the class prediction is conservative there. Ranking (PR-AUC, precision@10) is the better use of the score.
- **Fad vs lasting errors** (`tables/fad_errors.csv`): lasting films are missed more often than lasting TV (English miss rate 45% vs 27%). TV runs longer, so its lasting signal is clearer.
- **By traffic tier** (`tables/risefall_by_traffic.csv`): English skill is highest for the most-viewed quarter of articles. For Korean and Thai it is highest at both ends.

### 4. Survival: how long trends last

![Kaplan–Meier](figures/survival_km.png)

| Median days (95% CI) | Film | TV |
|---|---|---|
| English | 7 (7–7) | 10 (10–10) |
| Korean | 7 (7–7) | 12 (11–13) |
| Thai | 7 (7–7) | 10 (9–11) |

- **Lasting 30+ days:** 6–9% of film trends and 24–29% of TV trends. The Kaplan–Meier estimate matches the fad vs lasting label share within 0.002 in every group, so the two definitions agree.
- **Cox model:** C-index 0.767 on 2022–2026 trends when fitted on 2020–2021, so it ranks durations well on unseen years.
- **Agreement with LightGBM:** on the same test trends, Cox P(lasting) and LightGBM P(lasting) have rank correlation 0.72–0.82. Their mean predictions are 0.198 and 0.206, against 0.202 observed. LightGBM ranks better (PR-AUC 0.79 vs 0.62).

### 5. Finding: fad vs lasting signals

![Cox hazard ratios](figures/survival_cox_hr.png)

- **Still growing at day 7:** the strongest signal. The hazard of ending is 0.74× per SD of growth since onset (0.55× in days 7–30).
- **TV:** 0.65× (0.58× in days 7–30).
- **Other signals of lasting:** more editors in the first week (0.85×), a high first-week peak relative to baseline (0.77×), and a high baseline (0.87×).
- **Proportional hazards fails** for most covariates (Schoenfeld p < 0.05; `tables/survival_ph_test.csv`), and the piecewise fit shows why:
  - Most effects shrink toward 1 after day 30: growth since onset goes from 0.55× to 0.97×.
  - A recent release flips from protective (0.76×) to risky (1.28×): release-driven trends last a few weeks, then drop off.
  - Early signals predict *whether* a trend survives the first month, not how long a lasting trend goes on.

### 6. Finding: which language trends first

![Lead–lag](figures/leadlag.png)

- **Titles trend first in their home language:**
  - US / English titles: English first in 79% of shared trends, about 5 days ahead of Korean (median 5, CI 4–6) and Thai (median 4, CI 3–5).
  - Thai titles: Thai first in 65%, median 2 days ahead of English. Only 20 shared trends, so the CI is wide.
  - Korean titles: Korean and English start together (median 0 days; Korean first 42%, English first 38%).
- **Caveat:** the US lead partly reflects later release dates in Korea and Thailand, so "trends first" includes "released first". This is a description, not a causal claim.

### 7. Finding: does a sequel lift the earlier film? (difference-in-differences)

![Difference-in-differences](figures/did_event_study.png)

**Design** (D28):
- **Event:** the first trend onset of a sequel's article in a language (Wikidata P155 "follows").
- **Outcome:** weekly log views of the earlier film.
- **Controls:** 5 per event, drawn from other franchise films (in any P155 pair) with no franchise event within 26 weeks. They are matched on views in the reference weeks (−12..−9) and on their long-run level (weeks −64..−13).
- **Placebo:** the same design with the event moved one year earlier.

| Earlier film's views vs controls (95% CI) | English (716 events) | Korean (80) | Thai (47) |
|---|---|---|---|
| Pre-trend check, weeks −8..−5 | +7% (4–9%) | +19% (9–31%) | +5% (−6–14%) |
| Build-up, weeks −4..−1 | +26% | +72% | +53% |
| **Effect, weeks 0..3** | **+106% (94–118%)** | **+244% (176–337%)** | **+202% (134–281%)** |
| Later, weeks 4..11 | +30% | +52% | +35% |
| Placebo effect, weeks 0..3 | +12% (4–22%) | +16% (4–31%) | +24% (−7–73%) |
| Placebo-adjusted effect, weeks 0..3 | +83% | +196% | +144% |

- **A sequel roughly doubles attention to the earlier film** for about a month, and a third of the lift is still there 2–3 months later.
- **The lift is larger in Korean and Thai,** where the earlier film's article usually has few baseline views.
- **The build-up before week 0** fits trailers and marketing, not a broken design: in the placebo the same weeks are flat.

**How the design got here** (recorded because the first versions failed their checks):
1. Controls matched on the reference weeks only → placebo +29%. Picking controls on a short-lived high makes them revert afterwards (regression to the mean).
2. Adding the long-run level → placebo +17%.
3. Using other franchise films as controls → placebo +12%, with a flat placebo pre-trend.

The remaining +12% is reported, not hidden: franchise films still get a little more attention over time than matched controls. Even the placebo-adjusted effect (+83% in English) is large.

### 8. Addendum: film and TV watch-lists, three model variants (D29, D30)

**Both models are kept,** and each watch-list uses the one that suits it:

| Variant | What it is |
|---|---|
| Shared | one LightGBM model for film and TV together ("is it TV?" is an input) |
| Separate | a film-only and a TV-only LightGBM model, trained on the same rows |
| Blend | the average of the two (ranking score and calibrated probability) |

| Use case (watch-list) | Ranked within | Default model | Badge |
|---|---|---|---|
| All titles | language | Shared | — |
| Top films | language × film | Separate (film) | "Both agree" |
| Top TV series | language × TV | Separate (TV) | "Both agree" |

**Rule for the blend, set before looking at the results:**
- The blend replaces a list's default only if its paired PR-AUC gain on 2022–2023 has a 95% CI above zero.
- The choice is then checked on 2024–2026.
- The resulting setup (task × list × language → model) is in `tables/usecase_choice.csv`. `models.variants.load_choices()` reads it for the dashboard.

![Use cases](figures/use_cases.png)

- **All three variants score almost the same.** Separate vs shared differs by at most ±0.01 PR-AUC in every language × film/TV group, and top-10 precision by about ±1 point.
- **The blend:**
  - It is chosen for 16 of 27 task × list × language combinations. On 2024–2026, 13 of those gains held (CI above zero) and none reversed.
  - The gains are small (median +0.002 PR-AUC; the largest, Thai film lasting, +0.025 has a wide CI). It costs nothing, though, because both models run anyway for the badge.
- **The rest:** the separate model stays for 7 lists and the shared model for 4.
- **Only two film/TV groups passed the "separate" rule** on 2022–2023 (Korean and Thai film, 30 days); Thai film held on 2024–2026 (+0.004), Korean film didn't (−0.002).

![Agreement](figures/agreement.png)

**The agreement badge is the most useful result.** A title in the top 10 of both the shared and the separate model is marked "both agree". Those picks come true far more often:

| Top-10 picks that came true, rise in 7 days | Both agree | Shared only | Separate only |
|---|---|---|---|
| English · film | **85%** | 63% | 64% |
| English · TV | **91%** | 65% | 59% |
| Korean · film | **51%** | 40% | 39% |
| Korean · TV | **60%** | 37% | 39% |
| Thai · film | **47%** | 39% | 34% |
| Thai · TV | **42%** | 28% | 29% |

- **How many picks carry the badge:** 7.0–8.9 of each weekly top 10 for rise/fall.
- **Same pattern at 30 days:** for example, Korean TV 87% vs 56–58%. Also for lasting: Korean TV 66% vs 29%.
- **Reading it:** two models that learn differently agreeing is a good confidence signal. The dashboard will show it as a badge, not as a separate score.
- **A caveat for lasting:** Korean and Thai have only a few trends per month, so "one model only" picks are rare there (fewer than 1 per list) and their intervals are wide.

**Watch-lists ranked within film and TV** (shared model, 7 days, top 10 that rose):

| | Film list | TV list |
|---|---|---|
| English | 8.1 / 10 | 8.7 / 10 |
| Korean | 4.8 / 10 | 5.3 / 10 |
| Thai | 4.5 / 10 | 3.8 / 10 |

Tables: `domain_*.csv` (shared vs separate), `usecase_*.csv` (lists × variants, blend rule), `agreement.csv`. Predictions of both variants are saved in `data/gold/variants/`, so `uv run trendpulse domain-split --no-retrain` re-scores everything in about a minute.

### 9. Addendum: tuning and new features (D31)

**Question:** can tuning and new features beat the LightGBM model above?

**Three new feature groups** (`features/extra.py`). All use only data up to day t; a test checks that a big spike after t changes none of them.

| Group | Features | Idea |
|---|---|---|
| Seasonal | the article's change over the next 7 / 30 days, measured one year earlier (t − 364 days) | Christmas films, award seasons, anniversaries repeat |
| Access | share of views from mobile over 7 and 28 days, and the shift | a broad audience arrives on phones |
| Franchise | how linked sequels / prequels (Wikidata P155) are doing at t, and their release dates | the sequel study (section 7) shows a strong spill-over |

**How choices were made:**
- **Screening on 2021 only.** Every choice was made on the 2022 fold's validation window (Jun–Nov 2021, before every test year), in four steps:
  - which feature groups to add
  - a separate binary "rise or not" score vs the multiclass P(RISE)
  - English training rows: 1.5M vs 4M
  - 12 random hyperparameter settings
- **One honest test.** The final setup was then backtested once on 2022–2026 against the current model, on the same rows.
- **Adoption rule, set before the test:** the new model is adopted for a task if its PR-AUC gain is clearly above zero (95% CI) in at least 2 of 3 languages and clearly below zero in none.

![Improvement](figures/improve.png)

**Rise/fall: adopted.** The gain holds in all three languages, both horizons, and every one of the 30 year × language checks.

| PR-AUC, 2022–2026 | Current | Improved | Gain (95% CI) | Precision@10 |
|---|---|---|---|---|
| Rise 7 days · English | 0.106 | **0.122** | +0.015 (0.014 to 0.017) | 0.94 → 0.95 |
| Rise 7 days · Korean | 0.208 | **0.212** | +0.003 (0.002 to 0.005) | 0.60 → 0.63 |
| Rise 7 days · Thai | 0.186 | **0.189** | +0.003 (0.002 to 0.005) | 0.48 → 0.49 |
| Rise 30 days · English | 0.143 | **0.168** | +0.025 (0.023 to 0.028) | 0.98 → 0.99 |
| Rise 30 days · Korean | 0.250 | **0.262** | +0.012 (0.011 to 0.015) | 0.88 → 0.89 |
| Rise 30 days · Thai | 0.213 | **0.223** | +0.010 (0.008 to 0.013) | 0.61 → 0.63 |

- **The new setup:**
  - all three feature groups
  - a binary rise score
  - 4M English rows
  - learning rate 0.03, 255 leaves, at least 50 rows per leaf, 60% of features per tree
- **Where the gain came from** (validation, mean over languages and horizons, 0.198 → 0.207):
  - features +0.004
  - tuning +0.004
  - more English rows +0.001
  - binary score +0.0003
- **Calibration is unchanged** (Brier slightly lower, ECE about the same).
- **The cost:** a full backtest now takes about 95 minutes instead of 16.

**Lasting vs fad: not adopted.** Nothing beat the current model on validation beyond noise. The setup the rule produced was worse on the test years: English −0.005 (CI −0.007 to −0.002), Korean −0.011 (CI −0.023 to −0.000), Thai −0.011 (CI −0.030 to +0.009). The current fad model stays. With about 7,000 trends per validation window, small differences can't be told apart reliably.

**Scope:** sections 1–8 were refitted with this model (after round 2, D32), so the numbers there are the ones in use.

Tables: `improve_screen.csv` (every screening fit), `improve_choice.json` (the chosen setups), `improve_metrics.csv`, `improve_diff.csv` (paired gains, overall and per year), `improve_adopt.csv`.

### 10. Addendum: round 2 — model structure and real-life patterns (D32)

**What I tried:**
- **Model structure:**
  - a LambdaRank score model, trained directly on each Monday × language's top 10 (what the dashboard shows)
  - averaging 3 models with different random seeds
- **Real-life patterns:**
  - **TV weekly rhythm:** Korean and Thai series air weekly, leaving a 7-day cycle in pageviews. Features: cycle strength, days to the next weekly peak, and lag-7 autocorrelation.
  - **Local release dates:** the release in the US / Korea / Thailand, not the earliest worldwide date (often a festival premiere).

**Screening (2021 validation, same as round 1):**

| Candidate | Rise/fall | Lasting |
|---|---|---|
| Weekly rhythm | no gain | **+0.027** (Korean +0.025, Thai +0.056) |
| Local release dates | no gain | worse |
| LambdaRank | PR-AUC −0.008, top 10 mixed | — |
| 3 seeds | +0.001 | — |

- **Why local release dates failed:** Wikidata has a country-specific date for only 3% of English, 2% of Korean and 1% of Thai titles.
- **Why LambdaRank failed:**
  - English: LightGBM needs small queries, so each week's ~150,000 articles were cut into random 5,000-row slices, and "top 10 of a slice" isn't the real top 10.
  - Korean and Thai: each week fits in one query, and the top 10 still went up in two cases and down in two.

**Test on 2022–2026.** This was the second look at the test years, so the rule was stricter: a clear gain in **all three** languages.

![Round 2](figures/improve2.png)

- **3 seeds vs round 1:** +0.000 to +0.002 PR-AUC; clear in 2 of 3 languages at 7 days and 1 of 3 at 30 days. **Not adopted.** The cost would also be three times the score-model training time.
- **Lasting + weekly rhythm:** better in every language (English +0.001, Korean +0.004, Thai +0.013) and in 14 of 15 language-years, but every 95% CI includes zero. **Not adopted.** It is the clearest lead for future work: more trend history (or pooling folds) could settle it.

**Reproducibility fix.** The same model scored 0.711 and 0.702 in two screening runs. Two causes:
- A join reordered rows, and bagging samples rows by position.
- Tied categories got arbitrary codes.

Rows are now sorted after loading and ties are broken by value. Two runs are now identical, and a test covers the encoder.

**In use from here on:** the round-1 rise/fall setup (D31) and the original fad model. Sections 1–8 were refitted with them.

Tables: `improve2_screen.csv`, `improve2_choice.json`, `improve2_metrics.csv`, `improve2_diff.csv`, `improve2_adopt.csv`.

## How to run

```bash
uv run trendpulse backtest-lgbm          # LightGBM with the adopted setup, SHAP, calibration, errors (~100 min)
uv run trendpulse domain-split           # film-only / TV-only models, blend, use cases, badge (~90 min)
uv run trendpulse improve all            # round 1: new features, screening on 2021, backtest (~2 h)
uv run trendpulse improve screen2        # round 2 screening (~15 min); then: improve backtest2 (~2 h)
uv run trendpulse checkpoint3-findings   # survival, lead–lag, sequel DiD, all figures (~10 s)
uv run trendpulse ablation               # feature report: each model without each feature group, 2021 validation (~40 min)
uv run pytest                            # 60 tests
```

Tables in `tables/`:
- `risefall_*.csv` / `fad_*.csv`: `metrics` (with 95% CIs), `vs_baseline` (paired differences), `by_year`, `by_traffic`, `calibration`, `shap`, `errors`; `fad_open_subset.csv`
- `survival_*.csv`: Kaplan–Meier medians and curves, Cox hazard ratios (overall and piecewise), PH test, fit, consistency
- `leadlag*.csv`, `did_*.csv`: findings
- `feature_ablation.csv`: the removal test behind `reports/TrendPulse-feature-report.pdf` (validation PR-AUC with each feature group removed, and the change from the all-features run)

## Leakage risks and how each is handled

| Risk | Guard |
|---|---|
| Early stopping, calibration or class weights fitted on test years | All three use a validation window inside training (the last 182 days), purged 30 days from the fit rows. **Test:** validation starts after fit rows + 30 days |
| Category encoding learning from test rows | The top-30 vocabulary comes from fit rows only; unseen values map to "other". **Test:** an unseen value gets the "other" code |
| A model reading test labels | **Test:** shuffling test labels changes no LightGBM prediction |
| Features from the future | All features use days ≤ t (truncation tests from Checkpoint 1). Top features checked by hand: `log_v1` is the view count on day t itself; `ep_*` use onset..t only. **Re-audit on real data (2026-12-16):** for 300 real articles per language, cutting the data at 3 dates (2021-03, 2023-06, 2025-10) and rebuilding changes no value at or before the cut: daily state, trending flag, base and extra features, 50 columns |
| Wikidata release dates edited after release (delays) | Static fact taken from today's Wikidata. A small risk for `days_since_release`/`days_to_release`; neither is a top feature for rises |
| Survival validation on seen years | Cox is fitted on onsets before 2022 and scored on 2022–2026 |
| Sequel links used as a feature (D31) | Wikidata links come from today's snapshot, so a related film only counts once its article had views in the 28 days before t: a sequel not yet announced (no article) can't leak in |
| Seasonal and access features reading the future | Last year's change ends at t − 334 days at the latest; mobile shares end at t. **Test:** a spike after t changes no extra feature, and `ly_change_7` equals last year's label exactly |
| Tuning on test years | All D31 and D32 choices were made on the 2021 validation window. 2022–2026 was then looked at twice: once for D31 (adopted) and once for D32 (nothing adopted, under a stricter rule because it was a second look). The film/TV list choice (D30) used 2022–2023 and was confirmed on 2024–2026 |
| Training rows whose labels reach into the test year | **Re-audit on real rows:** in every fold the last training label day is Dec 25–31 for rises and Dec 24 for lasting, before the test year starts on Jan 1 |
| A feature that is the label in disguise | **Re-audit:** no label column (`change_*`, `class_*`, `duration`, `lasting`, `last_day`, `censored`) is in any feature list. The best single feature on 2024 scores PR-AUC 0.066 for 7-day rises (model 0.12) and 0.52 for lasting (model 0.79), so no feature carries the answer alone |
| Today's Wikidata snapshot (film vs TV, genre, country, broadcaster) | Mostly fixed facts about a title. A title classified only after the fact could still enter early; a small, accepted risk, as is the article list itself (articles that exist today) |
| DiD controls picked on post-event views | Controls are matched only on reference weeks −12..−9; weeks −8..−5 are a genuine pre-trend check |

## Interview questions

**1. English precision@10 is 0.95 but PR-AUC is only 0.121. How can both be true?**
They measure different parts of the ranking. Precision@10 looks at the 10 highest-scoring articles out of ~150,000 each Monday. Those are the obvious cases: views already jumping on Sunday, or a Christmas film just before Christmas. PR-AUC averages precision over the whole ranking, down to the thousands of rises that only become visible later. So the model is very good at the top of the list and only modestly better than chance deeper down. That matches how the dashboard will be used: a short weekly watch-list.

**2. The proportional-hazards test failed. Is the Cox model useless?**
No. With ~60,000 trends almost any drift is "significant", so I looked at the size and shape of the violation. A piecewise fit (days 7–30 vs after day 30) shows the effects shrink over time: early growth strongly predicts surviving the first month, but hardly matters once a trend is already lasting. A recent release even flips sign. So the single-number hazard ratios are averages over a changing effect, and the piecewise table is the honest summary. For ranking which trends will last, the Cox C-index on unseen years (0.767) shows it still works, and it agrees with LightGBM (rank correlation 0.72–0.82).

**3. How do you know the sequel effect isn't just a coincidence of timing?**
Three checks. (1) **Pre-trends:** controls are matched only on weeks −12..−9, so weeks −8..−5 are a real test. They are close to zero for English and Thai; Korean shows +19%, consistent with early marketing. (2) **Placebo:** the identical design one year earlier gives +12% in English vs +106% for the real event; the real effect is 9× the placebo. (3) **The design history:** my first control group (standalone films matched on 4 weeks of views) gave a +29% placebo, which showed regression to the mean and non-comparable controls. I fixed the design rather than the result, and report the remaining placebo and a placebo-adjusted estimate (+83%). The honest claim: a sequel's trend at least roughly doubles near-term attention to the earlier film. The exact size depends on the control group.

## Limitations

- **English training rows are sampled** by article: 1.5M per fold in sections 1–8, 4M in the improved model (D31). Korean and Thai use every row.
- **Tuning used one validation window** (2021) and 12 random settings. A wider search might add a little more, at a high compute cost.
- **SHAP for rise/fall** comes from the 2026 fold (30,000 rows per language); fad vs lasting SHAP averages all folds.
- **Lead–lag is descriptive.** Release dates differ by country, and smaller-language Wikipedias often create articles later (only titles whose articles existed 30 days before the first onset are compared).
