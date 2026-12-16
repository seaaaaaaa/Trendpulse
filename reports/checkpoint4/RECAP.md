# Recap after Checkpoint 4 — the whole project

_2026-12-16_

## Where we are

| # | Checkpoint | Status |
|---|---|---|
| 1 | Data ready | ✅ Done (2026-12-14) |
| 2 | Baseline backtest | ✅ Done (2026-12-14) |
| 3 | Final models (LightGBM, SHAP, calibration), survival analysis, findings | ✅ Done (2026-12-15) |
| 4 | **Live system: weekly predictions job, dashboard, project README** | ✅ Done (2026-12-16) |

All four checkpoints are complete. What is left is running it: the one-time GitHub setup (below), then the job
runs every Tuesday and the track record builds up by itself.

## What Checkpoint 4 delivered

- **9 frozen final models** (rise in 7 days, rise in 30 days, fad vs lasting × shared / film / TV), trained with
  the backtest's own protocol on everything up to 2026-12-01.
- **Live data that matches the training data:** daily pageview files equal the monthly dumps exactly (every page,
  and the top-1,000 lists); the recent-changes feed matches the edit-history dump within 1–2%.
- **`trendpulse weekly`:** new data → the same labels and features as the backtest → this Monday's watch-lists and
  live trends → scores for earlier predictions. The first real run (data through 2026-12-15, predictions for
  Monday 2026-12-14) took 6.7 minutes once the data was in, with a peak of 8.4 GB.
- **The dashboard:** watch-lists with chance, views, change, "both agree" badge, top SHAP reasons and a views chart;
  live trends with the chance of lasting and a typical length; track record against the backtest; findings.
- **GitHub Actions** every Tuesday, carrying its data in a `state` release and publishing to a `live` release.
- **Project README** and this checkpoint's report; **68 tests**.
- **Fixes found on the way** (each now covered by a test or a check):
  - a corrupted download, now size-checked and fetched again
  - an edits bug that would have stopped the job once the edit-history dump was 30 days old
  - a backwards filter that let the first run "score" 4,403 old trends in the lasting track record
  - the "-" placeholder shown as a title for 95 watch-list articles
  - peak memory, cut from 13.9 to 8.4 GB so the job fits a 16 GB runner, with identical features

## Your decisions so far

| When | Decision |
|---|---|
| Fast-track plan | en/th/ko; films and TV; 2020-01 to 2026-11; 4 checkpoints; every Wikidata film/TV article, not a top-1,000 list |
| Scope update | Rise/fall at 7 and 30 days, fad vs lasting, survival analysis; 30-day purge |
| Checkpoint 1 | Thresholds frozen: trending English 1,000 / Korean 150 / Thai 175; eligibility 20 / 5 / 5 |
| Checkpoint 2 | You commit and push the code yourself; I give you commit messages and don't run git |
| Checkpoint 3 | Film and TV watch-lists ranked separately; shared / separate / blend models per list with a "both agree" badge (D29, D30); the improved rise/fall model (D31); round 2 tried, nothing adopted (D32) |
| Checkpoint 4 | The repo URL is the contact in Wikimedia's User-Agent (D34) |

Added by me this checkpoint, recorded in DECISIONS.md:
- **D33:** final models fitted as a sixth fold, then frozen.
- **D34:** live data from daily dumps and the recent-changes API.
- **D35:** the weekly job writes to a separate live gold folder; predictions are published as **release assets
  instead of commits**. This changes SPEC §9: weekly bot commits would collide with your own pushes and grow the git
  history by ~3 MB a week. Say if you'd rather have commits.

## The whole project in one page

**Question.** Which films and TV series are about to get much more attention on English, Korean and Thai
Wikipedia, and will that attention last?

**Data (Checkpoint 1).** Every Wikidata film and TV article in the three languages (≈ 245k English, 40k Korean,
6.5k Thai), daily pageviews from Wikimedia's dumps 2020-01 to 2026-11 (83 months, downloaded once and kept as a
compact archive), the full edit history, and Wikidata metadata. Articles are linked across languages by Wikidata
item. Key care: articles enter only when they exist and get enough views on day t, never because they were
popular later (D8); bot spikes are cleaned using only past days (D20).

**Targets.** Each Monday, every eligible article: does it rise ≥ 1.5× over the next 7 / 30 days? Each trend
(7-day views ≥ 3× the usual level): at day 7, will it last 30+ days or fade?

**Baselines (Checkpoint 2).** Yearly backtest 2022–2026 with a 30-day purge and block-bootstrap intervals. The
honest bar: a fitted momentum model (raw momentum ranks *below* chance because attention reverts).

**Models (Checkpoint 3).** LightGBM per task, with calibration and SHAP. PR-AUC on five unseen years:

| | Rise, 7 days | Rise, 30 days | Fad vs lasting |
|---|---|---|---|
| English | **0.121** (baseline 0.053, chance 0.046) | **0.167** (0.073) | **0.79** (0.53) |
| Korean | **0.212** (0.127, 0.086) | **0.262** (0.153) | **0.82** (0.61) |
| Thai | **0.187** (0.130, 0.081) | **0.220** (0.174) | **0.73** (0.59) |

The weekly top 10 is right 95% of the time in English, 62% in Korean, 49% in Thai (5–9% of articles rise).

**Findings.**
- Rises are mostly "already started"; the model also knows that high past peaks revert and what the same
  title did in the same weeks last year.
- Whether a trend lasts is mostly decided in its first week: still growing at day 7, and TV rather than film.
  Median trend: 7 days for films, 10–12 for TV.
- Titles trend first in their home language: US titles reach English ~5 days before Korean or Thai.
- A sequel's trend roughly doubles views of the earlier film for about four weeks (English +106%, placebo +12%).

**Live (Checkpoint 4).** The same pipeline runs every week on fresh data with frozen models, and every prediction
is scored later. That makes the track record a real out-of-sample test.

## What we learned overall

- **Leakage is the main danger, and it is quiet.** The fixes that mattered most were structural: a leak-free
  article universe, causal bot cleaning, a purge gap, recomputing features on cut-off data in tests.
- **The honest baseline matters.** Raw momentum would have made LightGBM look much better than it is.
- **Small differences need care:** row order alone moved PR-AUC by up to 0.007 until training was made
  reproducible, so the adoption rules were set before looking at the test years.
- **Failed checks are results too:** two sequel designs failed their placebo before the third passed, and round 2's
  ideas didn't pass the stricter rule. Both are in the reports.
- **Production needs its own checks:** the live sources had to be proven equal to the training sources, and the
  job had to be made safe against corrupted downloads and the edits feed's 30-day window.

## What you need to do (once)

1. `gh auth login`, then `scripts/bootstrap_state.sh`: uploads ~4 GB of data and creates the `state` and `live`
   releases (takes a while on home upload speeds).
2. `gh secret set TRENDPULSE_CONTACT --body "https://github.com/seaaaaaaa/Trendpulse"`.
3. Deploy the dashboard on Streamlit Community Cloud: main file `dashboard/app.py`.
4. Next Tuesday (2026-12-22), check the first Actions run in the repo's Actions tab. It is also the first test on a
  GitHub runner.

## Future work

Songs and video games (data already stored), Wikipedia clickstream, link-network features, text embeddings of the
lead paragraph, more languages (e.g. Japanese), a Granger-causality lead–lag study, synthetic control for the
sequel effect, a monthly Wikidata refresh in the weekly job, and the TV weekly-rhythm features for fad vs lasting
(the most promising lead from round 2).
