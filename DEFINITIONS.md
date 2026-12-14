# DEFINITIONS

> **Status: FROZEN on 2026-12-14** (Checkpoint 1, D21). The per-language numbers were proposed from 2020-04 to 2021-12 data only (the first backtest test year is 2022, so no test year influenced them) and chosen by the user. Any change from here needs a dated entry in `DECISIONS.md` and a full re-run of all results.

Notation: `v(d)` = human views of an article on day `d`. Day `t` is the prediction day; everything about day `t` itself is known at `t`.

## 1. Views

- **Human views:** dump rows with agent = `user` (excludes known spiders and automated traffic), summed over access types (desktop + mobile-web + mobile-app).
- A day with no row in the dump has `v(d) = 0`.
- Views are counted on the article's own page id (renames keep the page id). Views of redirect pages are not added.
- **Bot-spike cleaning (causal, uses only day t and earlier):** day `t` is flagged when all of these hold:
  - views ≥ 10 × the median of days `t-28 .. t-1`
  - views ≥ the language's trending minimum
  - ≥ 90% of the day's views are desktop
  - the article's usual desktop share over `t-28 .. t-1` is < 60%
  
  A flagged day's views are replaced by that past median. All later definitions use the cleaned views. A rule like "the spike vanishes the next day" is not used, because it would need day `t+1`.
- **7-day average:** `avg7(t) = mean v(t-6 .. t)`.

## 2. Eligibility (which articles count on day t)

An article is eligible on day `t` if both hold:
1. **It existed by t:** its first day with ≥ 1 view in the data is ≤ `t`. Articles already viewed in January 2020 count as existing from the start.
2. **It has enough traffic:** `median v(t-27 .. t)` ≥ the per-language minimum.

| | en | ko | th |
|---|---|---|---|
| Minimum median daily views | 20 | 5 | 5 |

Top-1,000 membership is a feature only, never part of eligibility.

## 3. Trending

- **Baseline:** `B(t) = median v(t-96 .. t-7)`, the 90 days before the current 7-day window. The window is left out so a spike can't raise its own baseline. `B(t)` is floored at 1 view.
- **Trending on day t:** `avg7(t) ≥ 3 × B(t)` AND `avg7(t) ≥` the per-language minimum.

| | en | ko | th |
|---|---|---|---|
| Minimum 7-day average views | 1,000 | 150 | 175 |

These give the same rate of new trends per eligible article in each language: about 180 per 1,000 eligible articles a year in 2020–2021 (`reports/checkpoint1/`).

- **Baseline frozen during a trend:** from onset until the trend ends, the baseline stays at `B(onset)`. Without this, a long trend would slowly raise its own baseline and appear to "end" early.
- A minimum of 90 days of history is needed to compute `B`, so trends can only be detected from April 2020 onward.

## 4. Trend episodes, fad vs lasting, survival

- **Onset:** the first trending day after at least 3 non-trending days.
- **Gaps:** non-trending runs of ≤ 2 days inside a trend are bridged.
- **End:** the first day of a non-trending run longer than 2 days. **Duration** = last trending day − onset + 1, in days.
- **Trend open on day t (used as a feature):** from onset until last trending day + 2. Inside that window at most 2 quiet days have passed, so on day `t` nobody can know yet whether the trend has ended. Marking only onset..last would leak: a day inside a bridged gap is only known to belong to the trend once the trend resumes. A test checks that this flag never depends on days after `t`.
- **Lasting** if duration ≥ 30 days, otherwise **fad**.
- **Prediction time for fad vs lasting:** `t = onset + 6`, using the first 7 days (onset .. onset+6). Trends that already ended inside those 7 days are included (they're fads, and "already ended" is legitimately known at `t`).
- **Censoring:** a trend still running on the last day of data is right-censored at that day.
  - In survival analysis it's kept as censored.
  - For fad vs lasting it is labelled *lasting* if its observed duration is already ≥ 30 days, otherwise it's excluded (label unknown).

## 5. Rise / fall

- **Prediction points:** every article eligible on a **Monday** `t`.
- **Change for horizon h ∈ {7, 30}:**
  `change_h(t) = log( (mean v(t+1 .. t+h) + 1) / (mean v(t-6 .. t) + 1) )`.
  The +1 keeps the log finite on days with zero views. Eligibility makes such days rare.
- **Classes:** RISE if `change_h ≥ log 1.5`, FALL if `change_h ≤ −log 1.5`, otherwise STABLE.
- The raw `change_h` is also a regression target.

## 6. Backtest and leakage rules

- **Yearly rolling origin:** train on data up to Dec 31 of year Y, test on year Y+1.
- **Purge gap:** training rows are dropped if `t > Dec 31 of Y − 30 days`, so no training label reads views from the test period. All labels look at most 30 days ahead; fad vs lasting needs onset + 31 days, i.e. 25 days after `t = onset + 6`.
- **Feature rule:** every feature for day `t` uses only data from days ≤ `t`. A test checks that features computed on data cut off at `t` equal features computed on the full data.
- Thresholds, encoders and normalisation are fit on the training years of each fold only.
