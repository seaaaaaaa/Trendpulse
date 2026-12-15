"""Model variants and the use cases they serve (D30).

Variants
  shared    one LightGBM model for film and TV together (`is_tv` is a feature)
  separate  a film-only and a TV-only LightGBM model
  blend     the average of the two: raw scores averaged for ranking, calibrated probabilities
            averaged for P(event). Both variants are calibrated, so their probabilities share a scale.

Use cases (a watch-list is the top K per prediction date x language [x film/TV])
  all_titles   films and TV ranked together          -> shared model
  top_films    films ranked against films            -> separate (film) model
  top_tv       TV series ranked against TV series    -> separate (TV) model
The blend replaces a use case's model only if the backtest shows it is better (see
analysis/variants_eval.py and DECISIONS.md D30).

Agreement badge: in the film / TV lists, a title that is in the top K of BOTH the shared and the
separate model is marked "both agree".

Prediction frames used here have, per variant v in ("shared", "separate"): score_v, prob_v.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

K = 10
VARIANTS = ("shared", "separate", "blend")


@dataclass(frozen=True)
class UseCase:
    name: str
    title: str
    domain: str | None  # None = film and TV together
    model: str  # default variant

    @property
    def rank_within(self) -> list[str]:
        return ["lang"] if self.domain is None else ["lang", "domain"]

    def rows(self, df: pl.DataFrame) -> pl.DataFrame:
        return df if self.domain is None else df.filter(pl.col("domain") == self.domain)


USE_CASES = {
    "all_titles": UseCase("all_titles", "All titles (film and TV together)", None, "shared"),
    "top_films": UseCase("top_films", "Top films", "film", "separate"),
    "top_tv": UseCase("top_tv", "Top TV series", "tv", "separate"),
}


def add_blend(df: pl.DataFrame) -> pl.DataFrame:
    """score_blend / prob_blend from the shared and separate columns."""
    return df.with_columns(
        ((pl.col("score_shared") + pl.col("score_separate")) / 2).alias("score_blend"),
        ((pl.col("prob_shared") + pl.col("prob_separate")) / 2).alias("prob_blend"),
    )


def view(df: pl.DataFrame, variant: str) -> pl.DataFrame:
    """The frame with one variant's columns renamed to score / prob (what metrics.evaluate reads)."""
    if variant == "blend" and "score_blend" not in df.columns:
        df = add_blend(df)
    return df.with_columns(pl.col(f"score_{variant}").alias("score"), pl.col(f"prob_{variant}").alias("prob"))


def agreement(df: pl.DataFrame, block: str, k: int = K, seed: int = 0) -> pl.DataFrame:
    """Per row: in the shared top k, in the separate top k (within block x lang x domain), and the
    badge: "both agree" / "shared only" / "separate only" / None. Ties are broken at random (seeded)."""
    group = [block, "lang", "domain"]
    ranked = df.with_columns(
        pl.col("score_shared").rank("random", descending=True, seed=seed).over(group).alias("_r_shared"),
        pl.col("score_separate").rank("random", descending=True, seed=seed + 1).over(group).alias("_r_sep"),
    )
    in_s, in_p = pl.col("_r_shared") <= k, pl.col("_r_sep") <= k
    return ranked.with_columns(
        in_s.alias("top_shared"),
        in_p.alias("top_separate"),
        pl.when(in_s & in_p)
        .then(pl.lit("both agree"))
        .when(in_s)
        .then(pl.lit("shared only"))
        .when(in_p)
        .then(pl.lit("separate only"))
        .otherwise(None)
        .alias("badge"),
    ).drop("_r_shared", "_r_sep")


def load_choices(path=None) -> dict[tuple[str, str, str], str]:
    """(task, use_case, lang) -> variant, as chosen by the backtest (reports/checkpoint3/tables/
    usecase_choice.csv, written by `trendpulse domain-split`). The dashboard reads this."""
    from trendpulse.config import REPO_ROOT

    path = path or REPO_ROOT / "reports" / "checkpoint3" / "tables" / "usecase_choice.csv"
    df = pl.read_csv(path)
    return {(r["task"], r["use_case"], r["lang"]): r["choice"] for r in df.iter_rows(named=True)}
