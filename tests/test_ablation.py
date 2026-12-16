import polars as pl

from trendpulse.analysis import ablation as ab
from trendpulse.features import extra
from trendpulse.models.setup import Setup


def test_every_feature_is_in_exactly_one_group():
    every = Setup(groups=list(extra.GROUPS))
    for task in ab.TASKS:
        for f in every.features(ab.base_features(task)):
            if f == "lang":
                continue  # kept in every run: the models need to know the language
            owners = [g for g, cols in ab.GROUPS.items() if f in cols]
            assert len(owners) == 1, (task, f, owners)


def test_candidates_drop_only_features_the_model_uses():
    s = Setup(groups=["seasonal"])
    c = ab.candidates("rise_7", s)
    assert c[ab.ALL] == ()
    assert c["- extra:seasonal"] == tuple(extra.SEASONAL)
    assert "- extra:access" not in c  # not in this setup, so nothing to remove
    assert "dow" not in c["- calendar"]  # rise rows are all Mondays: dow is not a rise feature
    w = ab.Without(**{**s.__dict__}, drop=c["- calendar"])
    assert not set(w.features(ab.base_features("rise_7"))) & set(c["- calendar"])


def test_changes_are_relative_to_the_all_features_run():
    df = pl.DataFrame(
        {
            "task": ["rise_7", "rise_7", "lasting", "lasting"],
            "candidate": [ab.ALL, "- market", ab.ALL, "- market"],
            "pr_auc_en": [0.12, 0.10, 0.80, 0.81],
        }
    )
    out = ab.with_changes(df)
    assert out["change_en"].round(6).to_list() == [0.0, -0.02, 0.0, 0.01]
