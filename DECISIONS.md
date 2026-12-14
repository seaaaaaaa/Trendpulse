# DECISIONS

Choices that change or refine SPEC.md, with reasons. Newest first. Status: **active**, **superseded**, or **cut**.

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
