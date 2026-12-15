"""Variants: the shared-vs-separate and blend choice rules, the blend, and the agreement badge."""

import datetime as dt

import numpy as np
import polars as pl

from trendpulse.analysis.domain_split import agreement_eval, shared_vs_separate, use_cases
from trendpulse.models.variants import USE_CASES, add_blend, agreement


def _wide(sep_signal: float, shared_signal: float, seed: int = 0) -> pl.DataFrame:
    """Lasting-task-shaped predictions for en film + tv, 2022-2025, monthly blocks."""
    rng = np.random.default_rng(seed)
    frames = []
    for y in (2022, 2023, 2024, 2025):
        for mth in range(1, 13):
            d = dt.date(y, mth, 1)
            for dom in ("film", "tv"):
                n = 60
                lab = rng.random(n) < 0.2
                frames.append(
                    pl.DataFrame(
                        {
                            "lang": "en",
                            "page_id": np.arange(n) + (0 if dom == "film" else 1000),
                            "domain": dom,
                            "date": d,
                            "month": d,
                            "test_year": y,
                            "lasting": lab,
                            "score_shared": lab * shared_signal + rng.normal(0, 1, n),
                            "score_separate": lab * sep_signal + rng.normal(0, 1, n),
                        }
                    )
                )
    df = pl.concat(frames)
    sig = lambda c: 1 / (1 + (-pl.col(c)).exp())  # noqa: E731
    return df.with_columns(sig("score_shared").alias("prob_shared"), sig("score_separate").alias("prob_separate"))


def test_separate_chosen_only_when_clearly_better():
    better = shared_vs_separate("lasting", _wide(sep_signal=3, shared_signal=0.5), n_boot=100)["domain_choice"]
    same = shared_vs_separate("lasting", _wide(sep_signal=1, shared_signal=1), n_boot=100)["domain_choice"]
    assert set(better["choice"]) == {"separate"}
    assert set(same["choice"]) == {"shared"}


def test_blend_is_the_average_and_rule_keeps_the_default_when_equal():
    df = add_blend(_wide(1, 1))
    assert np.allclose(df["score_blend"], (df["score_shared"] + df["score_separate"]) / 2)
    choice = use_cases("lasting", _wide(1, 1), n_boot=100)["usecase_choice"]
    for uc in USE_CASES.values():
        assert set(choice.filter(pl.col("use_case") == uc.name)["choice"]) <= {uc.model, "blend"}
    # with two equally good, independent models the average is better: the rule should notice
    assert "blend" in set(choice["choice"])


def test_agreement_badges_partition_the_two_top_lists():
    df = agreement(_wide(1, 1), "month", k=10)
    per_list = df.group_by("month", "lang", "domain").agg(
        pl.col("top_shared").sum(), pl.col("top_separate").sum(), (pl.col("badge") == "both agree").sum().alias("both")
    )
    assert set(per_list["top_shared"]) == {10} and set(per_list["top_separate"]) == {10}
    assert (per_list["both"] <= 10).all()
    t = agreement_eval("lasting", _wide(2, 2), n_boot=50)
    both = t.filter(pl.col("badge") == "both agree")["precision"].mean()
    one = t.filter(pl.col("badge") != "both agree")["precision"].mean()
    assert both > one  # agreed picks of two informative models are more often right
