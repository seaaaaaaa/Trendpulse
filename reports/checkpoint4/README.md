# Checkpoint 4 — The live system: weekly predictions and a dashboard

_2026-12-16_

TrendPulse now runs forward in time. Every week it fetches the newest Wikipedia pageviews and edits, rebuilds the
features with the backtest's own code, scores every eligible film and TV article with frozen models, publishes a
dated watch-list, and later scores each prediction against what actually happened. A Streamlit dashboard shows
the watch-lists, the live trends, the track record and the findings.

## What was built

- **Final models (D33):** the setup in use after Checkpoint 3, fitted once more as a sixth fold (`Fold(2027)`,
  training rows up to 2026-12-01, the same purge, early stopping and calibration). Three tasks (rise in 7 days,
  rise in 30 days, fad vs lasting) × three variants (shared, film-only, TV-only) = 9 models, 320 MB compressed,
  then frozen. Each watch-list uses the variant `usecase_choice.csv` chose for it (D30).
- **Live data (D34):**
  - **Pageviews** from Wikimedia's *daily* `pageview_complete` files, published the next day. Each day keeps only
    the ~395k articles with a Wikidata film, TV, song or game item (~7 MB) plus that day's top-1,000 list, then the 500 MB download is deleted. The days
    are packed into the monthly archive format, so every later step runs unchanged.
  - **Edits** from the MediaWiki recent-changes API (30 days kept), mapped to the edit-history schema, with editor
    names hashed the same way. The day the history dump ends on is fetched only after its last edit.
- **The weekly job (D35):** `trendpulse weekly` = new data → labels and features (same code as the backtest, into a
  separate `data/live/gold`) → predictions for the newest Monday → scores for every earlier prediction whose outcome
  is now known → `data/live/out/`. Predictions are stored when made and never changed.
- **The dashboard** (`dashboard/app.py`), five tabs:
  - **Watch-list:** per language, horizon and list (all titles / top films / top TV), the top 20 with the
    calibrated chance of rising, current views, last week's change, the "both agree" badge, the top 3 SHAP reasons
    and a 180-day views chart with trending days marked.
  - **Live trends:** trends past day 7 with the chance they last 30+ days and the typical total length of similar
    trends (Kaplan–Meier median, conditional on the days already survived), plus the survival curves.
  - **Track record:** live precision@10 per list against the backtest's level, and every scored pick.
  - **Findings** and **How it works.**
- **GitHub Actions** (`.github/workflows/weekly.yml`): every Tuesday 09:00 UTC. The ~4 GB of data the job needs
  between runs lives in a `state` release (a fixed base up to 2026-11 plus a weekly delta, in parts under 2 GB);
  the outputs go to a `live` release, which the deployed dashboard reads. `scripts/bootstrap_state.sh` creates both.
- **Tests:** 68, 8 of them new for the live system: the daily → monthly packing reproduces the monthly encoding, the state split, the
  recent-changes mapping and editor hashing, the variant routing and badge, that saved edit days older than the
  feed's 30 days don't stop the job (and a real gap does), that the lasting track record keeps only trends
  predicted while still running, and that 500 days of history give the same extra features as all of it.

## Key numbers

### 1. The live data matches the training data

**Pageviews: daily files vs the monthly dump, 2026-11-30** (`tables/daily_vs_monthly.csv`)

| | page × access rows | views (monthly) | views (daily) | rows identical | top-1,000 identical |
|---|---|---|---|---|---|
| English | 9,781,415 | 182,248,154 | 182,248,154 | 100% | 1,000 / 1,000 |
| Korean | 329,344 | 1,309,803 | 1,309,803 | 100% | 1,000 / 1,000 |
| Thai | 133,146 | 682,511 | 682,511 | 100% | 1,000 / 1,000 |

The daily files are the same data as the monthly dumps the models were trained on, so live months need no
adjustment.

**Edits: recent-changes feed vs the history dump, 2026-11-20, our pages** (`tables/edits_feed_vs_dump.csv`)

| | edits | editors | anonymous | reverts | bytes changed |
|---|---|---|---|---|---|
| English | 6,531 vs 6,577 | 1,838 vs 1,839 | 1,143 vs 1,146 | **432 vs 391** | 1.48M vs 1.47M |
| Korean | 211 vs 213 | 39 vs 39 | 80 vs 80 | 3 vs 3 | identical |
| Thai | 133 vs 136 | 22 vs 22 | 8 vs 8 | 1 vs 1 | identical |

Counts agree within 1–2% (a few edits are later deleted or suppressed, so the feed has them and the dump doesn't,
or the reverse). Unique editors are identical. The one real difference: the feed's revert **tags** find 10%
more reverts in English than the dump's revert flag. The revert count is one of the least used features (SHAP rank
51–62 of 62–66 in every task and language), so this is a small distribution shift, noted under limitations.

### 2. The weekly run

First real run, 2026-12-16: data through Tuesday 2026-12-15, predictions for Monday 2026-12-14.

| | |
|---|---|
| December data | 15 daily dumps (about 2–6 min each to download and filter); 0.69–0.86M rows of our pages a day |
| Edits fetched | 158k English, 3.7k Korean, 1.0k Thai edits on our pages for Dec 1–15 (English ~4 min a day at 150 requests/min) |
| Rebuild (labels + features, rows from 2026-08-16) | 6.2 min |
| Predictions | 76,369 articles scored for rises (× 2 horizons × 3 variants); 4,826 trends past day 7, 433 still running |
| Whole run, data already present | 6.7 min, peak memory 8.4 GB |

**Fitting a 16 GB GitHub runner took several changes, each checked to give identical features.** Probing each step
showed DuckDB keeps whatever memory it is allowed, and the main features step holds a whole batch of daily history:

| Change | Peak memory | Run time |
|---|---|---|
| DuckDB capped at 8 GB, 4 threads (by default it takes 80% of RAM; beyond the cap it spills to disk) | 13.9 GB | 10.3 min |
| + extra features read only the last 500 days of history (deepest look-back: 364 + 28 days); DuckDB 5 GB | 12.0 GB | 6.9 min |
| + DuckDB 4 GB; labels read only from the first live row | 12.0 GB | 7.0 min |
| + batches of 2,000 articles instead of 4,000 | **8.4 GB** | 6.7 min |

The batch size doesn't change results (articles are processed independently), and the 500-day cut is covered by
a test that fails with 300 days. Features that look over all history (past peak, days since the last trend) still
read everything. The workflow sets the same limits. The GitHub runner has 4 CPUs instead of 15, so expect a
longer run there; the download of a week of dumps and edits adds roughly 30–60 minutes.

### 3. The first live watch-list (Monday 2026-12-14)

The top 5 of the 7-day "all titles" list in each language:

| # | English | Korean | Thai |
|---|---|---|---|
| 1 | Frisco King (TV) 94% · 4,115/day | 커넥션 (드라마) 59% · 4/day | Avengers: Doomsday 81% · 109/day |
| 2 | Avengers: Doomsday 94% · 121,477/day | 닥터 후 52% · 4/day | Dune: Part Three 68% · 47/day |
| 3 | King (2026 Indian film) 88% · 16,372/day | 명성황후 (드라마) 53% · 20/day | The Flintstones (TV) 67% · 3/day |
| 4 | Angry Birds Movie 3 75% · 5,302/day | THE K2 50% · 3/day | Naresuan 4 55% · 2/day |
| 5 | Carol for Another Christmas 75% · 241/day | 길모어 걸스 44% · 4/day | Aquaman and the Lost Kingdom 55% · 2/day |

- **English** looks like the week: *Avengers: Doomsday* opens on December 18, and Christmas films (*Carol for Another
  Christmas*, *The Bells of St. Mary's*) follow last year's pattern ("next week last year vs now" is among their
  top reasons).
- **Korean and Thai** are led by small articles (2–20 views a day) in a temporary dip, which usually bounce back.
  The model learned this mean reversion in the backtest. It is also why precision@10 is lower there (0.62 and 0.49
  vs 0.95), and why the dashboard shows each article's views next to its chance.
- The "both agree" badge marks 11–19 titles per task and language across the film and TV lists.

![Watch-list](figures/dashboard_watchlist.png)

![Live trends](figures/dashboard_trends.png)

### 4. Track record: when the first results arrive

| Predictions for 2026-12-14 | Outcome window | Scored by the run on |
|---|---|---|
| Rise in 7 days | Dec 15–21 | Tue 2026-12-22 |
| Rise in 30 days | Dec 15 – Jan 13 | Tue 2027-01-19 |
| Fad vs lasting | until each trend resolves (30 days or ends) | as they resolve |

The bar is the backtest: weekly precision@10 for the 7-day rise list of 0.95 (English), 0.62 (Korean) and 0.49
(Thai). The dashboard draws each list's live line against its backtest level. One week is noisy (10 picks per
list), so the comparison means something after about 8 weeks.

## How to run

```bash
uv run trendpulse train-final          # once: 9 final models -> data/models (~90 min)
uv run trendpulse weekly               # Tuesdays or later: data -> features -> predictions -> data/live/out
uv run trendpulse weekly --skip-data   # rebuild and predict from the data already here
uv run --group dashboard streamlit run dashboard/app.py
```

The dashboard reads `TRENDPULSE_LIVE_SOURCE` if set, otherwise the local `data/live/out`, otherwise the `live`
release on GitHub.

**One-time setup for the GitHub Actions job** (`gh auth login` first):

```bash
scripts/bootstrap_state.sh                                      # creates the `state` and `live` releases
gh secret set TRENDPULSE_CONTACT --body "https://github.com/seaaaaaaa/Trendpulse"
```

Then deploy the dashboard on Streamlit Community Cloud with main file `dashboard/app.py`
(its requirements are in `dashboard/requirements.txt`).

## Leakage risks and how each is handled

| Risk | How it is handled |
|---|---|
| Features see data after the prediction day | The live job runs the same feature code as the backtest, whose leakage tests recompute everything on data cut off at t. Data through Tuesday is downloaded, but features use days up to Monday only. |
| The model is tuned on live results | Models are frozen (D33). Any retraining needs a new decision entry and a new fold, never a tweak against the live track record. |
| Predictions are revised after the fact | Each week's predictions are written once to a dated file and uploaded as-is. Scoring reads those stored files. Re-running the same week rebuilds identical rows, because the daily dumps are not revised. |
| Live data differs from training data | Daily files equal the monthly dumps exactly. The edits feed differs slightly (English reverts +10%): a small shift, not a leak. |
| Easy lasting predictions | A trend enters the lasting track record only if it was first predicted within 7 days of its day 7 **and was still running then**. The first run would otherwise have "scored" 4,403 old English trends (a bug the first real run exposed, now fixed and tested). |
| The live run overwrites the backtest files | Live labels and features go to `data/live/gold`; the job refuses to run unless that folder is the one in use. |

## Interview questions

**1. How do you know the live track record is honest?**
Three things make it out-of-sample by construction. The models are frozen before the first live prediction, so
nothing is fitted to live outcomes. Each prediction is written to a dated file when it is made and never changed,
and scoring reads those files. And outcomes come from later daily dumps, which Wikimedia doesn't revise. The
remaining judgement call is the lasting track record: a trend first seen at day 40 would be an easy call, so only
trends predicted within a week of their day 7 count.

**2. Why daily dump files rather than the Pageviews API?**
Consistency with the training data. The models learned from the monthly dumps, and the daily files are the same
data: on 2026-11-30 they matched for every page and access type, and the top-1,000 lists matched exactly. The API
differs slightly from the dumps (26 of 30 articles matched exactly in Checkpoint 1) and would need one call per
article and week, ~300k for English alone. One daily file is 500 MB, but it holds every page, and only 7 MB is kept.

**3. How would you notice the model degrading in production, and what would you do?**
The track-record tab plots each list's weekly precision@10 against its backtest level. With 10 picks a week, a
single bad week means little, so I'd watch the 8-week average against the backtest's interval and also the base
rate (the share of articles that rise), since a shift in it, like the 2026 drop in Wikipedia views, changes what
precision is possible. If the live line stays below the band, the fix is a new training fold with the newer data,
recorded as a decision, then a fresh track record, not a quiet retune.

## Limitations

- **No live results yet.** The first 7-day results arrive on 2026-12-22, the first 30-day results on 2027-01-19.
- **The GitHub runner is untested until the first scheduled run.** Locally the run peaks at 8.4 GB with the
  workflow's settings (DuckDB 4 GB, 4 threads, 2,000-article batches); the runner has 16 GB, 4 CPUs and a 4 GB
  swap file. Its first run is on Tuesday 2026-12-22.
- **Korean and Thai watch-lists favour small articles bouncing back** from a dip (see the first watch-list). This is
  what the backtest rewarded; a minimum-views filter would make the lists more interesting, at some cost in
  precision, and would need its own backtest.
- **GitHub pauses scheduled workflows after 60 days without repository activity** (public repos). A commit, or
  re-enabling the workflow in the Actions tab, restarts it; a pause longer than ~4 weeks also runs into the next
  point.
- **The recent-changes feed keeps 30 days.** If the job stops for more than ~4 weeks, the edits gap can't be filled
  from the feed; the job stops with a clear error, and the next monthly edit-history dump fills it.
- **Frozen models don't adapt** to shifts like the 2026 decline in views. Retraining is a deliberate step.
- **The Wikidata snapshot is fixed** (Dec 2026): new films and series join only when it is refreshed.
- **Predictions are release assets, not commits** (a change to SPEC §9, D35): the history is public in the `live`
  release, but not in git.
