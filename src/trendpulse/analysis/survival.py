"""Checkpoint 3 (part 2): how long trends survive (DEFINITIONS.md §4).

Kaplan-Meier   per language x film/TV on every trend episode (onset .. end; still running on
               2026-11-30 = right-censored). Median duration with 95% CI, and S(29) = P(lasts
               >= 30 days), checked against the fad-vs-lasting label share.
Cox PH         for trends still running at t = onset + 6 (the fad-vs-lasting prediction time):
               time = days after t until the trend ends; covariates = first-week + context
               features at t (standardised: hazard ratio per 1 SD), baseline stratified by
               language. Time-honest check: fit on onsets before 2022, concordance on 2022-2026.
PH check       Schoenfeld-residual test (rank time transform) per covariate.
Consistency    on 2022-2026 test trends alive at day 7: Cox P(lasts >= 30 days) vs the LightGBM
               fad-vs-lasting probability (Spearman), and PR-AUC of each for the lasting label.
"""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index, median_survival_times
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from trendpulse import paths
from trendpulse.config import REPO_ROOT

OUT = REPO_ROOT / "reports" / "checkpoint3"
OBSERVE = 7
COX_X = [
    "ep_now_vs_peak",
    "ep_growth_since_onset",
    "ep_peak_vs_base",
    "ep_log_peak",
    "ep_days_since_peak",
    "log_base",
    "xl_n_other_exist",
    "editors_7",
    "mkt_ratio_base",
    "release_recent",
    "is_tv",
]
LABELS = {
    "ep_now_vs_peak": "Day-7 level vs first-week peak",
    "ep_growth_since_onset": "Growth since onset (day 7)",
    "ep_peak_vs_base": "First-week peak vs baseline",
    "ep_log_peak": "First-week peak views (log)",
    "ep_days_since_peak": "Days since first-week peak",
    "log_base": "Baseline views (log)",
    "xl_n_other_exist": "Articles in other languages",
    "editors_7": "Editors in the last 7 days",
    "mkt_ratio_base": "Language-wide traffic vs baseline",
    "release_recent": "Released in the last 60 days",
    "is_tv": "TV (vs film)",
}
SPLIT = dt.date(2022, 1, 1)
BINARY = ("is_tv", "release_recent")
CUT = 23  # T > 23 days after t  <=>  duration >= 30 (lasting)


def _episodes() -> pl.DataFrame:
    return pl.read_parquet(paths.GOLD / "episodes.parquet").filter(pl.col("domain").is_in(["film", "tv"]))


def kaplan_meier() -> tuple[pl.DataFrame, pl.DataFrame]:
    ep = _episodes()
    rows, curves = [], []
    for (lang, domain), g in ep.group_by("lang", "domain"):
        kmf = KaplanMeierFitter().fit(g["duration"].to_numpy(), event_observed=(~g["censored"]).to_numpy())
        med_ci = median_survival_times(kmf.confidence_interval_)
        s29 = float(kmf.survival_function_at_times(29).iloc[0])
        ci = kmf.confidence_interval_survival_function_
        s29_lo = float(np.interp(29, ci.index.to_numpy(), ci.iloc[:, 0].to_numpy()))
        s29_hi = float(np.interp(29, ci.index.to_numpy(), ci.iloc[:, 1].to_numpy()))
        known = g.filter(pl.col("lasting").is_not_null())
        rows.append(
            {
                "lang": lang,
                "domain": domain,
                "trends": g.height,
                "censored": int(g["censored"].sum()),
                "median_days": float(kmf.median_survival_time_),
                "median_lo": float(med_ci.iloc[0, 0]),
                "median_hi": float(med_ci.iloc[0, 1]),
                "p_lasting_km": s29,
                "p_lasting_km_lo": s29_lo,
                "p_lasting_km_hi": s29_hi,
                "p_lasting_label": float(known["lasting"].mean()),
            }
        )
        days = np.arange(0, 121)
        curves.append(
            pl.DataFrame(
                {
                    "lang": lang,
                    "domain": domain,
                    "day": days,
                    "survival": kmf.survival_function_at_times(days).to_numpy(),
                }
            )
        )
    return pl.DataFrame(rows).sort("lang", "domain"), pl.concat(curves)


def cox_data() -> pl.DataFrame:
    tr = pl.read_parquet(paths.GOLD / "features" / "trends.parquet").filter(
        pl.col("domain").is_in(["film", "tv"]) & (pl.col("duration") >= OBSERVE)
    )
    return tr.with_columns(
        (pl.col("duration") - (OBSERVE - 1)).alias("T"),
        (~pl.col("censored")).cast(pl.Int32).alias("E"),
        (pl.col("days_since_release").fill_null(9999) <= 60).cast(pl.Float64).alias("release_recent"),
        pl.col("is_tv").cast(pl.Float64),
        pl.col("editors_7").fill_null(0.0),
        pl.col("xl_n_other_exist").fill_null(0.0),
    ).drop_nulls(COX_X)


def _standardise(train: pl.DataFrame, *frames: pl.DataFrame) -> list[pl.DataFrame]:
    # continuous covariates: per 1 SD; binary ones (TV, recent release) stay 0/1 -> HR for yes vs no
    stats = {c: (train[c].mean(), train[c].std() or 1.0) for c in COX_X if c not in BINARY}
    return [f.with_columns([((pl.col(c) - m) / s).alias(c) for c, (m, s) in stats.items()]) for f in (train, *frames)]


def _fit(df: pl.DataFrame) -> CoxPHFitter:
    pdf = df.select("T", "E", "lang", *COX_X).to_pandas()
    return CoxPHFitter(penalizer=0.01).fit(pdf, duration_col="T", event_col="E", strata=["lang"])


def cox() -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float], CoxPHFitter, pl.DataFrame, pl.DataFrame]:
    data = cox_data()
    (std_all,) = _standardise(data)
    cph = _fit(std_all)
    s = cph.summary
    hr = pl.DataFrame(
        {
            "covariate": list(s.index),
            "label": [LABELS[c] for c in s.index],
            "hazard_ratio": s["exp(coef)"].to_numpy(),
            "hr_lo": s["exp(coef) lower 95%"].to_numpy(),
            "hr_hi": s["exp(coef) upper 95%"].to_numpy(),
            "p": s["p"].to_numpy(),
        }
    ).sort("hazard_ratio")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = proportional_hazard_test(
            cph, std_all.select("T", "E", "lang", *COX_X).to_pandas(), time_transform="rank"
        ).summary
    ph_df = pl.DataFrame(
        {
            "covariate": [i if isinstance(i, str) else i[0] for i in ph.index],
            "test_statistic": ph["test_statistic"].to_numpy(),
            "p": ph["p"].to_numpy(),
        }
    )
    # PH is violated (effects fade): piecewise fit, before vs after the 30-day (lasting) mark
    early = std_all.with_columns(
        pl.min_horizontal("T", CUT).alias("T"),
        (pl.col("E").cast(pl.Boolean) & (pl.col("T") <= CUT)).cast(pl.Int32).alias("E"),
    )
    late = std_all.filter(pl.col("T") > CUT).with_columns((pl.col("T") - CUT).alias("T"))
    pieces = []
    for name, d in (("first 3 weeks after day 7", early), ("after day 30 (lasting trends)", late)):
        sm = _fit(d).summary
        pieces.append(
            pl.DataFrame(
                {
                    "period": name,
                    "covariate": list(sm.index),
                    "hazard_ratio": sm["exp(coef)"].to_numpy(),
                    "hr_lo": sm["exp(coef) lower 95%"].to_numpy(),
                    "hr_hi": sm["exp(coef) upper 95%"].to_numpy(),
                    "n": d.height,
                }
            )
        )
    hr_piecewise = pl.concat(pieces)
    # time-honest validation: fit on onsets before 2022, score 2022-2026
    train, test = data.filter(pl.col("onset") < SPLIT), data.filter(pl.col("onset") >= SPLIT)
    train_s, test_s = _standardise(train, test)
    cph_tr = _fit(train_s)
    risk = cph_tr.predict_partial_hazard(test_s.select("lang", *COX_X).to_pandas()).to_numpy()
    c_test = concordance_index(test_s["T"].to_numpy(), -risk, test_s["E"].to_numpy())
    info = {
        "n": data.height,
        "events": int(data["E"].sum()),
        "c_index_all": float(cph.concordance_index_),
        "c_index_2022_2026": float(c_test),
        "n_test": test.height,
    }
    return hr, ph_df, info, cph_tr, test_s, hr_piecewise


def consistency(cph_tr: CoxPHFitter, test_s: pl.DataFrame) -> pl.DataFrame:
    """Cox P(T > 23 | alive at day 7) = P(duration >= 30) vs LightGBM P(lasting), same trends."""
    fad = pl.read_parquet(paths.GOLD / "fad_predictions.parquet").select(
        "lang", "page_id", "onset", pl.col("prob").alias("p_lgbm")
    )
    t = test_s.join(fad, on=["lang", "page_id", "onset"], how="inner").filter(pl.col("lasting").is_not_null())
    surv = cph_tr.predict_survival_function(t.select("lang", *COX_X).to_pandas(), times=[23]).to_numpy()[0]
    t = t.with_columns(pl.Series("p_cox", surv))
    rows = []
    for lang in ("en", "ko", "th", "all"):
        g = t if lang == "all" else t.filter(pl.col("lang") == lang)
        y = g["lasting"].cast(pl.Int32).to_numpy()
        rows.append(
            {
                "lang": lang,
                "trends": g.height,
                "share_lasting": float(y.mean()),
                "spearman_cox_vs_lgbm": float(spearmanr(g["p_cox"], g["p_lgbm"]).statistic),
                "pr_auc_cox": float(average_precision_score(y, g["p_cox"])),
                "pr_auc_lgbm": float(average_precision_score(y, g["p_lgbm"])),
                "mean_p_cox": float(g["p_cox"].mean()),
                "mean_p_lgbm": float(g["p_lgbm"].mean()),
            }
        )
    return pl.DataFrame(rows)


def run_all() -> dict[str, pl.DataFrame]:
    out = OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    km, curves = kaplan_meier()
    hr, ph, info, cph_tr, test_s, hr_piecewise = cox()
    tables = {
        "survival_km": km,
        "survival_km_curves": curves,
        "survival_cox_hr": hr,
        "survival_ph_test": ph,
        "survival_cox_fit": pl.DataFrame([info]),
        "survival_cox_piecewise": hr_piecewise,
    }
    if (paths.GOLD / "fad_predictions.parquet").exists():
        tables["survival_consistency"] = consistency(cph_tr, test_s)
    for name, df in tables.items():
        df.write_csv(out / f"{name}.csv")
    return tables
