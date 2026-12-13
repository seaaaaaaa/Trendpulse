# DECISIONS

Choices that change or refine SPEC.md, with reasons. Newest first.

---

## 2026-12-13 — Core prediction redesign (approved by user)

### D1. Predict rise vs fall for every article, not only breakouts (Q1a)
- **Decision:** For every article on every day *t*, predict whether views over the next *h* days will rise (≥ 2× normal level), fall (≤ 0.5×) or stay flat.
- **Why:** The original Q1 only kicked in after a spike. Rise-or-fall covers every article, gives far more training rows, and is exactly what a "radar" of risers and fallers needs. Fad vs lasting becomes the special case "falls after a spike".
- **Watch out:** After a spike, a fall is almost certain, so a mean-reversion baseline will be strong. Labels are relative to each article's normal level, and the model is judged on ranking (precision@k for risers and fallers), not raw accuracy.

### D2. Two horizons: 7 days and 30 days
- **Decision:** One model per horizon.
- **Why:** 7 days catches fast-moving attention, which is how most Wikipedia spikes behave. 30 days captures bigger, more meaningful trends (releases, new seasons, slow builds) and matches the monthly report.

### D3. Keep fad vs lasting (Q1b) and add trend survival/duration (Q1c)
- **Decision:** Fad vs lasting stays as in the original spec. Add a survival model predicting how long each active trend will last: the full survival curve, median remaining days, and P(alive at day 7/30/90).
- **Model choice:** a discrete-time hazard model with LightGBM, one row per trend-day predicting P(trend ends today | still alive).
  - It reuses LightGBM and the same leak-free features as the other tasks.
  - It handles censoring naturally and gives a full curve rather than a single number.
  - Baselines: Kaplan–Meier per domain and Weibull AFT (lifelines).
- **Why:** The user wants to know how long each trend will survive, not only whether it lasts.
  - Fad vs lasting is a thresholded version of duration, so the two models can cross-check each other: P(lasting) ≈ P(survive to day 90).
  - Trends still active at a fold cut-off are right-censored, never dropped, because dropping them would bias durations short.

### D4. Purge gap between training and test periods
- **Decision:** In rolling-origin backtests, leave a gap equal to the label horizon (7 or 30 days, and 90 for day-90 labels) between training end and test start. A pytest test enforces it.
- **Why:** A training row dated near the cut-off has a label built from views inside the test period. Without the gap that is leakage, and the scores would look better than they really are.

### D5. Cadence: weekly silent job, monthly human report
- **Decision:**
  - A GitHub Action runs every Monday, publishes dated 7-day forecasts and scores the previous week's forecasts. No one needs to read it.
  - A monthly report is the one meant to be read: 30-day risers and fallers, new trends with fad/lasting and expected duration, and a scorecard of the month's weekly forecasts.
- **Why:** The user finds weekly too frequent to read. A seasonal (3-month) cadence was rejected:
  - It gives only ~4 scored forecasts a year, too few for a credible live track record.
  - Most attention cycles are shorter than a season.
  
  Seasonality is studied as analysis instead (Q5).

### D6. Phase 5 split into 5a / 5b / 5c
- **Decision:** 5a rise/fall, 5b fad vs lasting, 5c survival, each ending with a stop for approval. Scale-up (Phase 6) still waits for approval of all of Phase 5.
- **Why:** Three prediction tasks is about 3× the modelling work. Splitting keeps each step reviewable.
