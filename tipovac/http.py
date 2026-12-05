"""HTTP klient s cache v SQLite, rate-limitem a hlídáním kvót.

API klíče se posílají v hlavičkách (nebo v parametru, který se vyřadí z cache klíče
a nikdy se neukládá ani nevypisuje).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable

import requests

from .db import Database

log = logging.getLogger(__name__)

SECRET_PARAMS = {"apiKey", "api_key", "key", "token"}


class ApiError(RuntimeError):
    pass


class QuotaExceeded(ApiError):
    pass


def _redact(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k not in SECRET_PARAMS}


class ApiClient:
    def __init__(self, source: str, base_url: str, db: Database, *,
                 headers: dict[str, str] | None = None,
                 secret_params: dict[str, str] | None = None,
                 requests_per_minute: int | None = None,
                 quota_limit: int | None = None, quota_period: str = "day",
                 session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 timeout: float = 30.0, max_retries: int = 2):
        self.source = source
        self.base_url = base_url.rstrip("/")
        self.db = db
        self.headers = headers or {}
        self.secret_params = secret_params or {}
        self.rpm = requests_per_minute
        self.quota_limit = quota_limit
        self.quota_period = quota_period
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self.timeout = timeout
        self.max_retries = max_retries
        self._calls: deque[float] = deque()
        self.network_calls = 0

    # --- pomocné ------------------------------------------------------------
    def period_key(self) -> str:
        now = datetime.now(timezone.utc)
        return now.strftime("%Y-%m") if self.quota_period == "month" else now.strftime("%Y-%m-%d")

    def cache_key(self, endpoint: str, params: dict[str, Any]) -> str:
        payload = json.dumps([self.source, endpoint, _redact(params)], sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _respect_rate_limit(self) -> None:
        if not self.rpm:
            return
        window = 60.0
        now = self.clock()
        while self._calls and now - self._calls[0] >= window:
            self._calls.popleft()
        if len(self._calls) >= self.rpm:
            wait = window - (now - self._calls[0]) + 0.05
            log.info("%s: rate limit, čekám %.1f s", self.source, wait)
            self.sleep(wait)
            now = self.clock()
            while self._calls and now - self._calls[0] >= window:
                self._calls.popleft()
        self._calls.append(self.clock())

    def quota_left(self) -> int | None:
        if self.quota_limit is None:
            return None
        used = self.db.quota_used(self.source, self.period_key())
        left = self.quota_limit - used
        remote = self.db.quota_remaining(self.source, self.period_key())
        return min(left, remote) if remote is not None else left

    # --- hlavní metoda -----------------------------------------------------
    def get(self, endpoint: str, params: dict[str, Any] | None = None, *,
            ttl_hours: float | None = 12.0, cost: int = 1, raw: bool = False) -> Any:
        """Vrátí JSON (nebo text při raw=True). ttl_hours=None = cache navždy, 0 = bez cache."""
        params = dict(params or {})
        key = self.cache_key(endpoint, params)
        if ttl_hours != 0:
            cached = self.db.cache_get(key, None if ttl_hours is None else ttl_hours * 3600)
            if cached is not None:
                return cached

        left = self.quota_left()
        if left is not None and left < cost:
            raise QuotaExceeded(f"{self.source}: vyčerpaná kvóta ({self.quota_limit}/{self.quota_period}).")
        if left is not None and left - cost < max(5, 0.1 * self.quota_limit):
            log.warning("%s: zbývá jen %d požadavků v tomto období.", self.source, left - cost)

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        attempt = 0
        while True:
            self._respect_rate_limit()
            try:
                resp = self.session.get(url, params={**params, **self.secret_params},
                                        headers=self.headers, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise ApiError(f"{self.source}: síťová chyba ({type(exc).__name__})") from None
                attempt += 1
                self.sleep(2 * attempt)
                continue
            self.network_calls += 1
            if resp.status_code == 429 and attempt < self.max_retries:
                attempt += 1
                wait = float(resp.headers.get("Retry-After") or resp.headers.get("X-RequestCounter-Reset") or 60)
                log.warning("%s: HTTP 429, čekám %.0f s", self.source, wait)
                self.sleep(min(wait, 120))
                continue
            break

        remaining = None
        for h in ("x-requests-remaining", "x-ratelimit-requests-remaining"):
            if h in resp.headers:
                try:
                    remaining = int(float(resp.headers[h]))
                except ValueError:
                    pass
        if self.quota_limit is not None:
            self.db.quota_add(self.source, self.period_key(), cost, remaining)

        if resp.status_code >= 400:
            raise ApiError(f"{self.source}: HTTP {resp.status_code} pro {endpoint} {_redact(params)}: "
                           f"{resp.text[:200]}")
        if raw:
            try:
                data: Any = resp.content.decode("utf-8-sig")
            except UnicodeDecodeError:
                data = resp.content.decode("latin-1")
        else:
            data = resp.json()
        if ttl_hours != 0:
            self.db.cache_put(key, self.source, endpoint, _redact(params), data)
        return data
