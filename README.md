# TrendPulse

**Which films and TV series are about to get much more attention on Wikipedia, and will the attention last?**

TrendPulse predicts attention to films and TV series on **English, Korean and Thai Wikipedia** from daily
pageviews (2020 to now). Every week it publishes a dated watch-list and scores its earlier predictions, so the
track record is public and out-of-sample.

![TrendPulse dashboard: the English 30-day films watch-list for Monday 2026-12-14](reports/figures/dashboard.png)

- **Live dashboard:** [open the dashboard](https://vrxue2gwtaf5xg5rvk5w6x.streamlit.app/), updated every week. To run it
  locally: `uv run --group dashboard streamlit run dashboard/app.py` (deployment: see [below](#run-it))
- **Full project report (PDF, 18 pages):** [TrendPulse-project-report.pdf](reports/TrendPulse-project-report.pdf):
  data, leakage safeguards, backtest, results, survival, findings and the live system in one place
- **Reports:** [Checkpoint 1](reports/checkpoint1/README.md) (data) · [2](reports/checkpoint2/README.md)
  (baselines) · [3](reports/checkpoint3/README.md) (models and findings) · [4](reports/checkpoint4/README.md)
  (live system) · [feature report (PDF)](reports/TrendPulse-feature-report.pdf)

## The questions

1. **Rise:** will an article's average daily views over the next 7 (or 30) days be at least 1.5× its last 7 days?
2. **Fad or lasting:** once a title starts trending (7-day views at least 3× its usual level), will the trend
   last 30 days or more?
3. **How long** do trends last, and **what** makes them last?
4. Three findings: which language trends first, what signals a lasting trend, and whether a sequel revives the
   earlier film.

## Data

| Source | Used for |
|---|---|
| Wikimedia `pageview_complete` dumps (human traffic only), monthly for 2020-01..2026-11 and daily since | Daily views per article and access type (desktop / mobile) |
| Wikidata (QLever SPARQL) | Which articles are films / TV series, links between languages, genre, country, release date, sequels |
| `mediawiki_history` dumps + the recent-changes API | Edit activity |

Coverage: about 184k English, 29k Korean and 4k Thai film articles plus 62k / 10k / 3k TV articles. Bot spikes are
removed with a causal rule (only past days are used). Definitions are frozen in [DEFINITIONS.md](DEFINITIONS.md).

## Method

- **No look-ahead.** Every feature for day *t* uses data up to *t* only. A test recomputes the whole chain on data
  cut off at *t* and checks that nothing changes.
- **Backtest:** five test years (2022–2026). Each year's models are trained only on earlier data, with a 30-day gap.
  English training rows are sampled; Korean and Thai use all rows.
- **Models:** LightGBM for both questions, calibrated with isotonic regression. Every result is compared with
  simple baselines using paired block-bootstrap confidence intervals.
- **74 features** in 12 groups: the article's own views, trend history, top-1,000 rank, edits, language-wide traffic,
  calendar and holidays, the same title in the other languages, Wikidata facts, last year's views, mobile share,
  sequels, and (for fad vs lasting) the first week of the trend.
- **Survival analysis** (Kaplan–Meier, Cox) for how long trends last. **Difference-in-differences** with a placebo
  for the sequel effect.
- **Live system:** final models trained once on data up to 1 December 2026 and frozen. A weekly GitHub Actions job
  rebuilds the features with the same code and publishes predictions.

## Results (test years 2022–2026)

| | English | Korean | Thai |
|---|---|---|---|
| Rise in 7 days, PR-AUC: model vs best baseline (rise rate) | **0.121** vs 0.053 (0.046) | **0.212** vs 0.127 (0.086) | **0.187** vs 0.130 (0.081) |
| Weekly top 10 that rose (7 days) | **95%** | **62%** | **49%** |
| Rise in 30 days, PR-AUC | **0.167** vs 0.073 | **0.262** vs 0.153 | **0.220** vs 0.174 |
| Fad vs lasting, PR-AUC | **0.79** vs 0.53 | **0.82** vs 0.61 | **0.73** vs 0.59 |

Every gain has a paired 95% CI above zero, and the lead holds in each test year. PR-AUC scores the whole ranking;
random guessing scores the rise rate.

**Findings**
- **Trends are short:** the median trend lasts 7 days for films and 10–12 for TV. 6–9% of film trends and 24–29% of
  TV trends last 30+ days.
- **Still growing at day 7** and **being a TV series** are the strongest signs that a trend will last.
- **Titles trend first in their home language:** English first for US titles (about 5 days ahead of Korean), Thai
  first for Thai titles, Korean and English together for Korean titles.
- **A sequel roughly doubles attention to the earlier film** for about a month (English +106%, placebo +12%).

## Run it

```bash
uv sync                                   # Python 3.12 via uv
cp .env.example .env                      # add a contact (email or URL) for Wikimedia's User-Agent
uv run trendpulse --help                  # every step; the reports list the order and run times
uv run pytest                             # tests, incl. leakage checks
```

**Weekly job and dashboard**

```bash
uv run trendpulse train-final             # final models -> data/models (~90 min, once)
uv run trendpulse weekly                  # new data -> features -> predictions -> data/live/out
uv run --group dashboard streamlit run dashboard/app.py
```

The GitHub Actions workflow [`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) runs `weekly` every
Tuesday. It carries its data between runs as assets of a `state` release and publishes predictions to a `live`
release, which the dashboard reads. One-time setup: `scripts/bootstrap_state.sh`, then add the
`TRENDPULSE_CONTACT` repository secret. To deploy the dashboard on Streamlit Community Cloud, set the main file to
`dashboard/app.py` (dependencies in `dashboard/requirements.txt`).

## Limitations

- **Wikipedia attention is not box office or ratings,** and Korean and Thai have far fewer articles, so their numbers
  are noisier.
- **The Wikidata snapshot (Dec 2026) is fixed:** films and series that get a Wikidata item or an article later are
  not covered until it is refreshed. Articles deleted before the snapshot are missing.
- **"Trends first" is descriptive:** release dates differ by country.
- **Live edits** come from the recent-changes API, whose flags are close to, but not identical to, the history dump's.
- **Tuning** used one validation window (2021).

## Future work

Songs and video games (data already stored), Wikipedia clickstream, link-network features, text embeddings of
lead paragraphs, more languages (e.g. Japanese), a full lead–lag study (Granger causality), synthetic control for
the sequel effect, a monthly Wikidata refresh in the weekly job, and the TV weekly-rhythm features for fad vs
lasting (the most promising lead from round 2).

## Repository

```
config/scope.yaml       languages, domains, period, thresholds
src/trendpulse/         ingest/ clean/ labels/ features/ models/ analysis/ live/  (CLI: cli.py)
dashboard/app.py        Streamlit dashboard
reports/checkpointN/    reports with figures and tables
tests/                  pytest
DECISIONS.md            every design decision, dated
```
