# Checkpoint 1 — Data ready

_2026-12-14 · TrendPulse · status: **complete. DEFINITIONS.md frozen on 2026-12-14 (D21)**_

## What was built

- **Article list (Wikidata, leak-free):** every en/ko/th Wikipedia article whose Wikidata item is a film or TV series (D8, D10, D17). Songs and games are stored but off by default.

  | | Films | TV series | Items in 2+ languages |
  |---|---|---|---|
  | English | 183,828 | 61,651 | |
  | Korean | 29,427 | 10,277 | 30,310 film/TV items |
  | Thai | 3,673 | 2,889 | |

  99.98% of these articles have views in the data.
- **Pageviews:** all 83 monthly dumps, January 2020 – November 2026 (282 GB downloaded, 64.7 GB kept). Human views per article per day, every title counted (D18).
- **Edit history:** 97 files. Edits on our articles: 22.1M English, 1.0M Korean and 0.22M Thai, with bot, anonymous and revert flags.
- **Daily table → labels → model tables:**
  - bot-spike cleaning (D20)
  - eligibility, trend episodes, rise/fall targets (DEFINITIONS.md)
  - **27.6M** Monday rise/fall rows and **92,256** trend rows (fad vs lasting and survival)
  - 50 features per row, plus 7 first-week features for trend rows, all checked for leakage
- **Data quality:** against the official Pageviews API, 26 of 30 sampled single-title articles match exactly, and the total difference is 0.1% (D18).
- **Rebuild time:** about 8 minutes for everything after the downloads (`trendpulse rebuild`).

## Key numbers

![Monthly views](figures/monthly_views.png)

![Eligible articles](figures/eligible.png)

| | English | Korean | Thai |
|---|---|---|---|
| Film & TV human views per month (2020–2025 mean) | ~700M | ~3.3M | ~1.9M |
| Eligible articles per day (start minimums 20 / 5 / 5) | 71,700 | 3,700 | 2,100 |
| Rise/fall rows (Mondays × eligible) | 25.8M | 1.10M | 0.69M |
| 7-day RISE / FALL share | 4.6% / 4.7% | 8.3% / 12.4% | 8.1% / 10.0% |
| 30-day RISE / FALL share | 6.3% / 6.3% | 9.9% / 13.7% | 10.3% / 10.8% |

Table versions of every chart are in `tables/`.

**Data findings that matter for modelling:**
- **Korean level shift, August 2023.** Korean film/TV views jumped about 1.9× in a month and stayed there until mid-2025. Three checks:
  - mobile-web views rose 2.2×; desktop 1.4×
  - the median article rose 1.5×, so the shift is broad
  - the number of viewed pages didn't change

  It looks like a change in where readers come from, not bots. A language-wide traffic feature is added in Checkpoint 2, so rise/fall models can tell "everything rose" from "this title rose".
- **2026 decline.** Monthly views are down about a quarter in Korean and Thai and 7% in English, compared with 2025. The 2026 test fold will show whether the models cope.
- **Korean and Thai are more volatile.** RISE and FALL are twice as common as in English, because small view counts move more. The thresholds below correct for this.

## Thresholds: proposed from data, chosen by the user, frozen (D21)

Proposed from **2020-04 to 2021-12 only**. The first backtest test year is 2022, so no test year influences these values. Three methods compared:

| Method | Korean trending minimum | Thai trending minimum |
|---|---|---|
| Traffic scale: the 1,000th most-viewed page is 1.7% (Korean) and 2.2% (Thai) of English | 17 | 22 |
| Same share of eligible article-days above the minimum as English | 56 | 86 |
| **Same rate of new trends per eligible article as English (176 per 1,000 per year)** | **150** | **175** |

| Trending minimum | Onsets per year | Per 1,000 eligible articles per year |
|---|---|---|
| English 1,000 | 12,620 | 176 |
| Korean 50 / 100 / **150** / 200 | 2,167 / 1,083 / **678** / 495 | 585 / 293 / **183** / 134 |
| Thai 50 / 100 / **175** / 200 | 1,594 / 807 / **381** / 325 | 762 / 386 / **182** / 155 |

**Chosen on 2026-12-14 (the recommendation):**
- **Trending minimum: English 1,000 / Korean 150 / Thai 175.** These make "trending" equally rare per article in every language. The first two methods let small-count noise through: at Korean 17, every eligible article would "trend" about twice a year.
- **Eligibility minimum: keep English 20 / Korean 5 / Thai 5.** Traffic-scaled values come out below 1 view a day, which is pure noise for rise/fall labels. At 5, Korean and Thai keep 3,700 and 2,100 articles a day.
- Unchanged: ratio 3×, 90-day baseline, lasting ≥ 30 days, gaps ≤ 2 days.

## Trends under the frozen definitions

![Trend onsets per month](figures/onsets.png)

| | Trends | Median days | Lasting (≥ 30 days) | Censored |
|---|---|---|---|---|
| English film | 63,978 | 7 | 8.9% | 1.0% |
| English TV | 22,213 | 10 | 24.7% | 1.2% |
| Korean film | 1,865 | 7 | 6.5% | 0.1% |
| Korean TV | 2,254 | 12 | 29.3% | 0.6% |
| Thai film | 1,189 | 7 | 6.4% | 0.1% |
| Thai TV | 913 | 10 | 23.5% | 0.3% |

- **Fad vs lasting is imbalanced:** most trends are fads. TV trends are 2.8–4.5× more likely to last than film trends in every language, so *film vs TV* will be a strong baseline feature.
- **Small classes:** Over seven years, Korean has 122 lasting film trends and 658 lasting TV trends; Thai has 76 and 214. Their results get wide bootstrap intervals and are reported with them.
- **Korean onsets rose from about 40 to 90 a month in August 2023,** the same level shift as in views. That's another reason for the language-wide traffic feature in Checkpoint 2.

## How to run

```bash
uv sync                                  # Python 3.12 env (brew install libomp for LightGBM)
uv run trendpulse wikidata               # article list: page_props + QLever class lists, metadata
uv run trendpulse dumps                  # 83 monthly pageview dumps -> en/th/ko archive (resumable, ~10 h)
uv run trendpulse edits                  # 97 edit-history files -> per-edit table (resumable, ~4 h)
uv run trendpulse rebuild                # daily views -> top-1,000 -> labels -> features -> DuckDB views
uv run trendpulse checkpoint1-tables     # the tables in this report (reports/checkpoint1/tables/)
uv run pytest                            # 32 tests, incl. leakage tests
```

Everything under `data/` is rebuilt from public sources; nothing in it is committed.

## Leakage risks and how each is handled

| Risk | Where it could leak | Guard |
|---|---|---|
| Choosing articles by future popularity | An article set like "the top 1,000 of 2026" knows which titles become big | All Wikidata film/TV articles; eligibility uses only `t-27..t` (D8). Top-1,000 is a feature only |
| Rolling windows that look ahead | Centered or forward windows in features | Every feature uses days ≤ t. **Test:** features computed on data cut at t equal the full-data features at 5 cut days. A planted `shift(-1)` is caught |
| Trend flag on bridged gaps | A quiet day is only known to be "inside a trend" once the trend resumes | The feature uses the "trend open" window: onset .. last + 2 days. Its own test checks future independence |
| Bot cleaning that peeks ahead | "The spike disappears tomorrow" needs t+1 | The rule uses only day t and earlier (D20) |
| Edit features | Edits after t | Windows end at t; leakage test truncates edits at t. The page creation date is a fixed fact at t |
| Labels overlapping the test year | A December training row's 30-day label reads January views | 30-day purge before each test year (D15) |
| Threshold tuning on test years | Picking thresholds that look good on test data | Proposed from 2020–2021 only, then frozen; 2022 is the first test year (D16) |
| Category encodings | Top-k categories counted over all years | Fitted inside each backtest fold, on its training years only |
| Wikidata metadata | Release dates or genres added after t | Fields that are only useful once known (release date) are used only when release ≤ t or ≤ 365 days ahead. **Remaining risk:** Wikidata is today's snapshot, so a genre or country added later is visible for 2020 rows. Small, documented, and the same for every model |

## Interview questions

**1. Why not just take the top 1,000 articles and predict which ones trend?**
That picks articles by how popular they turned out to be, which is information from the future. An article in the top 1,000 later in the year is already known to have become big, so the model would look much better in a backtest than it could live. Using every article Wikidata labels as a film or TV series, and deciding eligibility from the last 28 days only, makes the backtest see exactly what a live system would see on day t.

**2. How do you know your features don't leak?**
There is a test for it rather than an argument. For several cut days t, the whole feature chain is recomputed on data truncated at t, and the rows for days ≤ t must equal the rows computed on the full data. I checked the test works by planting a one-day look-ahead, which it caught. It also found a real leak: the "currently trending" flag on bridged quiet days depended on whether the trend resumed later.

**3. Why are the thresholds different per language, and how did you pick them?**
Korean and Thai Wikipedia get roughly 1–1.5% of English's traffic. One absolute threshold would make almost nothing trend in Thai, or everything trend in English. Proposed values come from the 2020–2021 data only: scale by the traffic of the 1,000th most-viewed page, check against a quantile match, and show how many trends each candidate gives per year. Then they are frozen before any modelling, so the test years 2022–2026 never influence them.
