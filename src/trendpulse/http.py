"""Polite HTTP client for Wikimedia services: descriptive User-Agent, rate limit,
retries with exponential backoff, and an on-disk response cache."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import requests
import requests_cache
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from trendpulse import __version__, paths
from trendpulse.config import REPO_ROOT, Http, scope

load_dotenv(REPO_ROOT / ".env")


def user_agent() -> str:
    """Wikimedia asks for a descriptive User-Agent with a way to contact the operator.
    The contact comes from TRENDPULSE_CONTACT in .env (gitignored), so it never lands
    in the public repo."""
    contact = os.environ.get("TRENDPULSE_CONTACT", "").strip() or "contact-not-set"
    return f"TrendPulse/{__version__} (data-science portfolio project; {contact})"


class _Throttle:
    def __init__(self, per_second: float) -> None:
        self.min_interval = 1.0 / per_second
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self._last + self.min_interval - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._last = time.monotonic()


class PoliteSession:
    """requests session with throttle + retry + cache. Cached hits skip the throttle."""

    def __init__(self, cfg: Http | None = None, cache: bool = True) -> None:
        cfg = cfg or scope().http
        if cache:
            paths.HTTP_CACHE.mkdir(parents=True, exist_ok=True)
            self.session: requests.Session = requests_cache.CachedSession(
                str(paths.HTTP_CACHE / "responses"), backend="sqlite", allowable_methods=("GET", "POST")
            )
        else:
            self.session = requests.Session()
        retry = Retry(
            total=cfg.retries,
            backoff_factor=cfg.backoff_seconds,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
            respect_retry_after_header=True,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers["User-Agent"] = user_agent()
        self.throttle = _Throttle(cfg.max_requests_per_second)

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        return self._request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        return self._request("POST", url, **kwargs)

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        kwargs.setdefault("timeout", 120)
        is_cached = isinstance(self.session, requests_cache.CachedSession) and self.session.cache.contains(
            request=requests.Request(method, url, params=kwargs.get("params"), data=kwargs.get("data")).prepare()
        )
        if not is_cached:
            self.throttle.wait()
        resp = self.session.request(method, url, **kwargs)
        resp.raise_for_status()
        return resp
