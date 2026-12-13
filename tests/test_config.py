import copy

import pytest
import yaml

from trendpulse.config import DEFAULT_SCOPE, Scope, load_scope
from trendpulse.http import user_agent


def raw() -> dict:
    with open(DEFAULT_SCOPE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_scope_loads():
    s = load_scope()
    assert s.languages == ["en", "th", "ko"]
    assert s.model_domains == ["film", "tv"]
    months = s.period.months()
    assert months[0] == (2020, 1) and len(months) == 83


def test_every_language_has_thresholds():
    bad = copy.deepcopy(raw())
    del bad["trending"]["min_avg_views"]["th"]
    with pytest.raises(ValueError, match="missing languages"):
        Scope.model_validate(bad)


def test_rejects_non_qid_class():
    bad = copy.deepcopy(raw())
    bad["domains"]["film"]["classes"] = ["film"]
    with pytest.raises(ValueError, match="QID"):
        Scope.model_validate(bad)


def test_dump_urls_one_per_host():
    urls = load_scope().dumps.urls(2024, 3)
    assert len(urls) == 2 and all(u.endswith("pageviews-202403-user.bz2") for u in urls)


def test_user_agent_contact_from_env(monkeypatch):
    monkeypatch.setenv("TRENDPULSE_CONTACT", "someone@example.org")
    assert "someone@example.org" in user_agent()
    monkeypatch.delenv("TRENDPULSE_CONTACT")
    assert "contact-not-set" in user_agent()
