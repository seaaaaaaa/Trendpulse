# DECISIONS

Choices that change or refine SPEC.md, with reasons. Newest first. Status: **active**, **superseded**, or **cut**.

---

## 2026-12-16 — Live system (Claude, Checkpoint 4)

### D33. Final models, frozen — active
- **Decision:** the setup in use (D31 rise/fall, original fad model) is fitted once more with the backtest's own protocol as a sixth fold, `Fold(2027)`: training rows up to 2026-12-01 (31 Dec 2026 minus the 30-day purge), early stopping and calibration on the last 182 days. Per task, three models: shared, film-only and TV-only, so every watch-list uses the variant chosen in `usecase_choice.csv` (D30). Saved to `data/models/`, then frozen.
- **Why:** frozen models make the live track record a fair test of exactly what the backtest measured. Retuning on live results would turn the track record into another validation set.

### D34. Live data: daily dumps and the recent-changes feed — active
- **Pageviews:** the daily `pageview_complete` files (published the next day). On 2026-11-30 they match the monthly dump exactly for every en/ko/th page and access type, and the top-1,000 list computed from one day matches the monthly-built list exactly in all three languages. Live months are therefore built from daily files only, packed into the monthly archive format so every later step runs unchanged. Each day keeps only our pages (~7 MB) and its top-1,000 list.
- **Edits:** the MediaWiki recent-changes API (kept 30 days), mapped to the edit-history schema: the bot flag, IP or temporary account, revert tags (undo / rollback / manual revert), size change; editor names hashed exactly like the history dump. The day the history dump ends on is fetched only after its last edit, so nothing is counted twice.
- **Contact:** Wikimedia's 2026 API limits allow 200 requests a minute to clients with contact details in the User-Agent and about 10 without. The user chose the public repository URL as contact (2026-12-16). Requests stay at 150 a minute.
- **Why not the monthly edit dump:** it appears once a month, too late for a weekly job.

### D35. Weekly job, separate live gold, predictions as release assets — active
- **Decision:**
  - `trendpulse weekly` rebuilds labels and features with the same code as the backtest, the period extended to the newest day, into `data/live/gold` (`TRENDPULSE_GOLD`). The Checkpoint 3 files are never overwritten.
  - It predicts for the newest Monday, stores every prediction when it is made, and scores it once the outcome is known (7 / 30 days later; fad vs lasting when the trend resolves). Only trends predicted within a week of their day 7 enter the lasting track record.
  - GitHub Actions runs it every Tuesday. The ~4 GB it needs between runs is carried as assets of a `state` release (a fixed base up to 2026-11 plus a delta replaced each week); the predictions go to a `live` release, which the dashboard reads.
- **Memory on a 16 GB runner:** the workflow caps DuckDB at 4 GB and 4 threads and builds labels in batches of
  2,000 articles; the live run reads labels only from its first row and gives the extra features 500 days of history
  (their deepest look-back is 364 + 28 days). Peak 13.9 GB → 8.4 GB, with features checked identical.
- **Live track record for fad vs lasting:** a trend counts only if first predicted within 7 days of its day 7 while
  still running.
- **Change to SPEC §9:** predictions are published as release assets, not committed to the repository. Weekly bot commits would collide with the user's own pushes (the user commits and pushes by hand) and add ~3 MB of Parquet to the git history every week.

---

## 2026-12-15 — Final models and findings (Claude, Checkpoint 3)

### D32. Round 2: more model structure and real-life patterns — nothing adopted
- **Requested by:** the user (try more complex LightGBM structures and real-life patterns, then refit once).
- **What was tried** (screened on the same 2021 window):
  - **TV weekly rhythm:** strength of the 7-day cycle, days to the next weekly peak, and lag-7 autocorrelation.
  - **Local release dates:** Wikidata P577 with a US / Korea / Thailand place qualifier.
  - **A LambdaRank score model:** trained on each Monday × language's top 10.
  - **Averaging 3 seeds.**
- **Screening result:**
  - Weekly rhythm and local release dates didn't help rise/fall. Local dates cover only 1–3% of titles.
  - LambdaRank was worse on PR-AUC, and its top 10 was mixed.
  - Seeds helped slightly. Weekly rhythm helped lasting (validation +0.027).
- **Rule:** the second look at the test years needed a stricter bar: a 95% CI above zero in all 3 languages.
- **Test (2022–2026):**
  - 3 seeds vs round 1: +0.000 to +0.002 PR-AUC, clear in 2 of 3 languages (7 days) and 1 of 3 (30 days). Not adopted.
  - Lasting + weekly rhythm: better in all 3 languages and in 14 of 15 language-years (Thai +0.013, Korean +0.004, English +0.001), but every CI includes zero. Not adopted, and recorded as the most promising next step.
- **Also fixed:** training was not reproducible. A join reordered rows (bagging samples by position) and tied categories had arbitrary codes. Rows are now sorted after loading, ties are broken by value, and a test covers the encoder.
- **In use after D32:** the D31 rise/fall setup and the original fad model. The Checkpoint 3 tables were refitted with them.

### D31. Improved rise/fall model: new features + tuning — active
- **Requested by:** the user ("can we improve our model? tuning and feature engineering?").
- **What was tried:**
  - three feature groups: last year's change, mobile share, and sequel/prequel signals
  - a binary rise score
  - 4M English rows
  - 12 random hyperparameter settings
- **How choices were made:** only on the 2022 fold's validation window (2021). Then one 2022–2026 backtest against the current model.
- **Adoption rule (set in advance):** paired PR-AUC gain CI > 0 in at least 2 of 3 languages, and CI < 0 in none.
- **Result:**
  - Rise/fall is **adopted**: better in all 3 languages at both horizons (English +0.015 at 7 days, +0.025 at 30) and in all 30 year × language checks.
  - Lasting is **not adopted** (−0.005 to −0.011); the current fad model stays.
- **Setup:** all three groups, binary score, 4M English rows, learning rate 0.03, 255 leaves, at least 50 rows per leaf, feature fraction 0.6, max_bin 511. Stored in `reports/checkpoint3/tables/improve_choice.json`.
- **Cost:** a rise/fall backtest takes ~95 min instead of ~16.
- **Leakage guards:**
  - Related films count only if their article had views in the 28 days before t.
  - A test checks that no extra feature changes when views after t change.

### D30. Three model variants routed by use case, with an agreement badge — active
- **Decision (user):** keep both the shared and the separate film/TV models, and serve each use case with the right one:
  - The "all titles" list uses the shared model; "top films" and "top TV series" use the matching separate model.
  - The blend (average of both) replaces a list's model only if its paired PR-AUC gain on 2022–2023 has CI > 0. The choice is checked on 2024–2026 and stored in `usecase_choice.csv`.
  - Film and TV lists show a "both agree" badge for titles in both models' top 10.
- **Result:**
  - The blend was chosen for 16 of 27 lists; 12 gains held on 2024–2026 and none reversed (13 after the refit). All gains are small.
  - Badged picks come true far more often (e.g. English TV 7-day rise: 91% vs 53–55%; after the D31/D32 refit 91% vs 59–65%).
- **Why:** each list answers a different question. The second model costs only training time, and makes the agreement badge possible, which is a strong confidence signal.

### D29. Film and TV watch-lists ranked separately — active (model part superseded by D30)
- **Decision:** watch-lists are ranked within language × film/TV, so a series is compared with other series.
- **Why:** in a mixed list films crowd TV out (3× more articles, rising more often).
- The first version of this decision also kept one shared model only, because separate models gave no gain (PR-AUC within about ±0.01). D30 replaces that part.
- **Requested by:** the user.

### D25. LightGBM setup — active
- **Decision:**
  - One model per task and fold, all three languages together (`lang` is a feature). English training rows are sampled by article to ~1.5M per fold; every Korean and Thai row is kept.
  - Inside each fold: the last 182 days of training are the validation set, with a 30-day purge before it. Validation is used for early stopping, isotonic calibration, and the rise/fall class weights (argmax of p × w, chosen for macro-F1).
  - Categorical columns: the top 30 values on the fit rows, everything else "other". Hyperparameters fixed, not tuned on any test year.
  - Ranking metrics use the raw model score; Brier and ECE use the calibrated probability (isotonic steps create ties).
- **Why:**
  - Sampling English keeps a fold under ~2 minutes and stops English from swamping the smaller languages.
  - Calibration and class weights fitted on test years would leak.

### D26. Comparison with baselines is paired — active
- **Decision:** LightGBM minus the best baseline is computed on the same rows with the same block-bootstrap resamples (`metrics.compare`), so the 95% CI is for the difference itself.
- **Why:** the two models' separate intervals overlap more than the uncertainty of their difference.

### D27. Survival: Cox with a piecewise fix — active
- **Decision:** Cox on trends still running at day 7, stratified by language, covariates per 1 SD (TV and recent release as yes/no). The Schoenfeld test rejects proportional hazards, so hazard ratios are also reported separately for days 7–30 and after day 30.
- **Why:** with ~60k trends any drift is "significant"; the piecewise fit shows which effects fade, which is the finding itself.

### D28. Findings designs — active
- **Lead–lag:** same Wikidata item trending in two languages with onsets ≤ 30 days apart; both articles must have existed for 30 days before the first onset. CIs by bootstrapping titles.
- **Difference-in-differences:** event = the first trend onset of a sequel's article (Wikidata P155 "follows") in a language; outcome = weekly log views of the earlier film; 5 controls per event = films with no sequel link, same language, nearest on reference-week views (weeks −12..−9). Pre-trend check on weeks −8..−5; placebo = the same design one year earlier. CIs by bootstrapping events.
- **Why:**
  - A sequel's trend onset is a sharp, per-language event time; a Wikidata release date is often only a year, or a festival premiere.
  - Matching only on the reference weeks keeps the pre-trend check honest.
  - The P155 link is used only here, never as a model feature.

---

## 2026-12-14 (2) — Baseline backtest (Claude, Checkpoint 2)

### D22. Baseline set — active
- **Decision:**
  - Rise/fall: no change, raw momentum, fitted momentum.
  - Fad vs lasting: base rate by language × film/TV, momentum (`ep_growth_since_onset`), decay curve.
  - "Fitted momentum" and "decay curve" are logistic or linear regressions on 4 features, fitted per language on each fold's training years.
- **Why:** The plan's baselines are "no change", momentum and decay curve. Raw momentum turns out to rank *below* chance (attention reverts), so on its own it would make LightGBM look better than it is. The fitted version is the honest bar.
- **Alternatives rejected:** Tuning baseline thresholds: nothing to tune without touching test years.

### D23. How scores and intervals are computed — active
- **Decision:**
  - 95% intervals from 1,000 block-bootstrap resamples. Blocks are Mondays for rise/fall and months of `t` for fad vs lasting.
  - PR-AUC is average precision over 1,000 score-quantile bins. It's tested to match the exact value within 0.005.
  - Precision@10: the top 10 per Monday and language (rise/fall), or per month and language (trends), with ties broken at random using a fixed seed.
- **Why:** Rows in the same week share shocks, so row-level intervals would be far too narrow. The binned statistics make 1,000 resamples over 20M rows take seconds.

### D24. Language-wide traffic features — active
- **Decision:** Add `mkt_log_avg7`, `mkt_growth_7`, `mkt_ratio_base`, `rel_growth_7` and `rel_ratio_base`, computed from all film/TV views of the language, with windows ending at `t`.
- **Why:** The Korean level shift in August 2023 (Checkpoint 1). Models need to tell "everything rose" from "this title rose".

## 2026-12-14 — Thresholds frozen (user, Checkpoint 1)

### D21. Per-language thresholds frozen — active
- **Decision:**
  - Trending minimum (7-day average views): English 1,000 / Korean 150 / Thai 175.
  - Eligibility minimum (28-day median daily views): 20 / 5 / 5.
  - Everything else stays at its start value: ratio 3×, 90-day baseline, lasting ≥ 30 days, gaps ≤ 2 days.
- **Why:** Korean and Thai at these minimums give the same rate of new trends per eligible article as English at 1,000. That's about 180 per 1,000 eligible articles a year, measured on 2020-04 to 2021-12 only.
- **Alternatives rejected:**
  - Traffic scaling (Korean 17 / Thai 22): small-count noise; every eligible article would trend about twice a year.
  - Quantile matching (Korean 56 / Thai 86): 3× English's trend rate.
  - The start values (Korean 200 / Thai 100): unequal rates, 134 and 386 per 1,000.
  - Lower eligibility minimums: they add articles with 1–2 views a day, whose rise/fall labels are noise.
- **Effect:** DEFINITIONS.md is frozen. Any later change needs an entry here and a full re-run.

## 2026-12-13 (4) — Data-handling refinements (Claude, during Checkpoint 1)

### D16. Early months are for smoke tests only — active
- **Decision:** While the download runs, code is developed on the newest archived months (2026), but only correctness is checked there: row counts, nulls, date alignment, run time and memory. No model scores are read and nothing is tuned on them.
- **Why:** 2026 is inside the last backtest test year. Tuning on it would be snooping on the test set, a quiet form of leakage. All real results are re-run from scratch on the full data.

### D17. Article ↔ Wikidata link via `page_props` dumps — active, supersedes the title-matching part of D10
- **Decision:** Wikimedia's `page_props` dumps (enwiki/kowiki/thwiki) give page_id → QID directly. QLever is only asked for the QIDs in each class tree and for metadata, with no sitelink or title joins.
- **Why:**
  - Joining article titles on QLever was slow (26 min for films, then a timeout for TV) and kept exhausting its 600 s/hour per-client budget.
  - `page_props` links articles to Wikidata exactly, with no title matching and no losses from renames, at a cost of about 0.5 GB of download.

### D18. Views counted per page id, across all titles — active
- **Decision:** An article's daily views are the sum of every dump row with its page id, whatever the title: the main title, old titles or redirects, and the "-" placeholder.
- **Why:** This is attention to the work, whatever title readers used. Measured for Nov 2026 film/TV:
  - other titles add 1.6% of views (en), 1.0% (ko) and 4.0% (th)
  - "-" rows add ≤ 0.6%
- **Check:** on single-title pages, 26 of 30 sampled articles match the official Pageviews API exactly, and the total difference is 0.1%. Where they differ, the dump is always slightly lower, by at most 1.7%. Possibly it applies stricter late bot filtering; unconfirmed.

### D19. Top-1,000 lists computed from the dump archive, not the API — active
- **Decision:** Rank each day's views among all pages that have a Wikidata item, per language.
- **Why:** The result is exact and costs no API calls. It's consistent with the rest of the data, uses the same human-views definition, and can be recomputed for any period.

### D20. Bot-spike cleaning is causal — active
- **Decision:** A desktop-only spike is flagged using only day `t` and earlier (DEFINITIONS.md §1).
- **Why:** A "the spike vanishes the next day" rule would need day `t+1`. Using it in features or labels would leak.

## 2026-12-13 (3) — Scope update: rise/fall and survival back in (user)

### D13. Rise/fall at 7 and 30 days on weekly snapshots — active
- **Decision:**
  - Every eligible article is scored each Monday with `change_h = log(mean views next h days / mean views last 7 days)`, using +1 smoothing.
  - Classes: RISE (≥ log 1.5), FALL (≤ −log 1.5), otherwise STABLE. The raw change is also kept as a regression target.
  - One LightGBM model per horizon.
  - Baselines: "no change" and momentum.
- **Why:**
  - Weekly snapshots keep the table manageable: about 1/7 of the daily rows, and neighbouring days would be near-duplicates anyway.
  - A ±50% band is wide enough that STABLE isn't just noise.
- **Effect on T-A:** the "starts trending in the next 7 days" task, which Claude added on 2026-12-13 (D8), is merged into this one. Ranking the top predicted risers (precision@10) covers the same question. Whether those risers actually became trending is reported as an extra slice.

### D14. Survival analysis restored — active
- **Decision:**
  - Duration is measured from onset until the trend stops (more than 2 days below the threshold).
  - Trends still running at the end of the data are right-censored, not dropped.
  - Kaplan–Meier curves by language and film vs TV.
  - A Cox model on features from the first 7 days, with checks of the proportional-hazards assumption.
  - A consistency check against the fad vs lasting classifier.
- **Why:** user request. Using Cox instead of a LightGBM hazard model (the earlier D3) makes the analysis interpretable, and duration is a findings question here, not a live-prediction one.

### D15. 30-day purge gap and a leakage test — active
- **Decision:**
  - In the yearly backtest, drop training rows with `t` in the last 30 days before the test period.
  - Add a test that features computed on data cut off at `t` equal features computed on the full data.
- **Why:** labels look up to 30 days ahead, and fad vs lasting needs 25 days after `t`. One uniform 30-day gap covers every task.

---

## 2026-12-13 (2) — Fast-track plan (user)

### D7. Fast-track scope — active
- **Decision:**
  - Languages en/th/ko, linked by Wikidata QID.
  - Films and TV series only.
  - Jan 2020 → latest complete month (2026-11).
  - Songs and video games are stored but not modelled (config flag).
  - Clickstream, link network, text embeddings, full lead–lag and full synthetic control move to Future work.
- **Why:** delivers a complete, portfolio-ready project quickly. The cross-language angle is kept, since it's the most distinctive part.

### D8. Leak-free article universe — active
- **Decision:** include every en/th/ko article Wikidata labels as film or TV. On day `t`, an article is eligible only if it existed by `t` and its 28-day median views ≥ a per-language minimum. Top-1,000 membership is a feature, never a filter.
- **Why:** "ever in a top-1,000 list" selects articles using their future popularity, which inflates every score.
- **Implementation:** "existed by t" = first day with views in the dumps ≤ `t`. The dumps record every viewed page, so no creation-date API calls are needed.

### D9. Bulk dumps, one month at a time, with an en/th/ko archive — active
- **Decision:**
  - Download the monthly `pageview_complete` user dumps, newest first, from two hosts in parallel (Wikimedia + an official mirror).
  - Keep every en/th/ko Wikipedia row with a page id in a Parquet archive (still in compact per-day form), then delete the raw file.
  - The next month downloads while the current one is processed, so at most 2 raw files (~12 GB) sit on disk.
- **Why:**
  - 283 GB at ~4 MB/s from one host would take ~18 h; two hosts cut that to ~10 h.
  - Keeping all en/th/ko rows, not just film/TV, means a changed article list, more domains, or a bug fix never needs a re-download.

### D10. Titles → page ids via the dumps, Wikidata via QLever — active
- **Decision:**
  - Wikidata sitelinks give current titles. Those are matched to page ids in the latest dump month, and all months are then filtered by page id.
  - Wikidata queries go to the QLever endpoint.
- **Why:**
  - Page ids survive renames, and titles don't.
  - QLever answers class-closure queries (P31/P279*) over 180k+ films in seconds, without the 60 s timeout of the main endpoint.

### D11. Contact address kept out of the public repo — active
- **Decision:** the User-Agent contact comes from `TRENDPULSE_CONTACT` in `.env`, which is gitignored.
- **Why:** the repository is public.

### D12. Four checkpoints replace phase-by-phase stops — active
- **Decision:** 1 data ready, 2 baseline backtest, 3 final models + findings, 4 dashboard + README. Each checkpoint report includes key numbers, how to run it, leakage risks, and 3 interview questions.
- **Why:** user request. This supersedes D6.

---

## 2026-12-13 (1) — Core prediction redesign (user)

- **D1. Rise vs fall for every article** — *superseded by D13* (now on weekly snapshots, with a ±50% band).
- **D2. Horizons 7 and 30 days** — *active again via D13* (briefly cut in the fast-track plan).
- **D3. Survival via a LightGBM discrete-time hazard model** — *superseded by D14* (Kaplan–Meier + Cox instead). Fad vs lasting is kept, with a new definition (DEFINITIONS.md §4).
- **D4. Purge gap equal to the label horizon** — *superseded by D15* (a uniform 30-day gap).
- **D5. Weekly silent job + monthly human report** — *superseded:* weekly dated predictions only; the monthly report is dropped.
- **D6. Phase 5 split into 5a/5b/5c** — *superseded by D12.*
