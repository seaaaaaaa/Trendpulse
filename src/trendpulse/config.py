"""Load and validate config/scope.yaml."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCOPE = REPO_ROOT / "config" / "scope.yaml"


class Domain(BaseModel):
    classes: list[str]
    model: bool

    @model_validator(mode="after")
    def _qids(self) -> Domain:
        for c in self.classes:
            if not (c.startswith("Q") and c[1:].isdigit()):
                raise ValueError(f"not a Wikidata QID: {c}")
        return self


class Period(BaseModel):
    start: dt.date
    end: dt.date

    @model_validator(mode="after")
    def _order(self) -> Period:
        if self.start >= self.end:
            raise ValueError("period.start must be before period.end")
        return self

    def months(self) -> list[tuple[int, int]]:
        """All (year, month) pairs in the period, oldest first."""
        out: list[tuple[int, int]] = []
        y, m = self.start.year, self.start.month
        while (y, m) <= (self.end.year, self.end.month):
            out.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out


class Eligibility(BaseModel):
    min_median_views_28d: dict[str, float]


class Trending(BaseModel):
    rolling_days: int = Field(gt=0)
    baseline_days: int = Field(gt=0)
    ratio: float = Field(gt=1)
    min_avg_views: dict[str, float]
    lasting_days: int = Field(gt=0)
    max_gap_days: int = Field(ge=0)
    observe_days: int = Field(gt=0)


class Dumps(BaseModel):
    base_urls: list[str]
    path: str

    def urls(self, year: int, month: int) -> list[str]:
        p = self.path.format(yyyy=f"{year:04d}", mm=f"{month:02d}")
        return [f"{b.rstrip('/')}/{p}" for b in self.base_urls]


class Http(BaseModel):
    max_requests_per_second: float = Field(gt=0, le=10)
    retries: int = Field(ge=0)
    backoff_seconds: float = Field(ge=0)


class Scope(BaseModel):
    scope_name: str
    languages: list[str]
    domains: dict[str, Domain]
    period: Period
    eligibility: Eligibility
    trending: Trending
    dumps: Dumps
    http: Http

    @model_validator(mode="after")
    def _per_language(self) -> Scope:
        for name, table in [
            ("eligibility.min_median_views_28d", self.eligibility.min_median_views_28d),
            ("trending.min_avg_views", self.trending.min_avg_views),
        ]:
            missing = set(self.languages) - set(table)
            if missing:
                raise ValueError(f"{name} missing languages: {sorted(missing)}")
        return self

    @property
    def model_domains(self) -> list[str]:
        return [d for d, spec in self.domains.items() if spec.model]


def load_scope(path: Path | str = DEFAULT_SCOPE) -> Scope:
    with open(path, encoding="utf-8") as f:
        return Scope.model_validate(yaml.safe_load(f))


@lru_cache(maxsize=1)
def scope() -> Scope:
    return load_scope()
