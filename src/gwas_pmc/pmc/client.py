from __future__ import annotations

import email.utils
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import requests

from gwas_pmc.config import NcbiConfig

TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
log = logging.getLogger(__name__)

# Transport errors that are worth another attempt (requests raises ChunkedEncodingError for
# "Response ended prematurely", which the v0.2.0 retry loop did not catch).
RETRYABLE_EXCEPTIONS = (
    requests.Timeout,
    requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)

_SECRET_PARAMS = re.compile(r"((?:api_key|email)=)[^&\s'\"]+", re.IGNORECASE)


def redact(text: object) -> str:
    """Remove NCBI credentials from any message (requests puts the full query string in error text)."""
    return _SECRET_PARAMS.sub(r"\1REDACTED", str(text))


class NcbiHTTPError(requests.HTTPError):
    """HTTPError with a credential-free message; keeps .response for status-code decisions."""

    @property
    def status_code(self) -> int | None:
        return getattr(self.response, "status_code", None)


def is_permanent_http(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return isinstance(exc, requests.HTTPError) and status is not None and 400 <= status < 500 and status not in {408, 429}


@dataclass(frozen=True)
class SearchResult:
    query: str
    pmcids: list[str]
    total_count: int
    returned_count: int
    limit: int | None
    truncated: bool


class RateLimiter:
    def __init__(self, per_second: float, *, monotonic: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        if per_second <= 0:
            raise ValueError("per_second must be positive")
        self.interval = 1.0 / per_second
        self.monotonic = monotonic
        self.sleep = sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = self.monotonic()
            delay = self._next - now
            if delay > 0:
                self.sleep(delay)
                now = self.monotonic()
            self._next = max(self._next, now) + self.interval


class NcbiClient:
    def __init__(
        self,
        config: NcbiConfig,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.session = session or requests.Session()
        self.sleep = sleep
        self.limiter = RateLimiter(config.resolved_rate_limit(), monotonic=monotonic, sleep=sleep)
        self.email = os.getenv(config.email_env, "").strip()
        self.api_key = os.getenv(config.api_key_env, "").strip()
        if not self.email:
            log.warning("environment variable %s is not set; NCBI asks E-utilities clients to send a contact email", config.email_env)
        if not self.api_key:
            log.info("environment variable %s is not set; using the unauthenticated NCBI rate limit", config.api_key_env)
        self.session.headers.setdefault("User-Agent", f"{config.tool}/0.2")

    def _common_params(self) -> dict[str, str]:
        params = {"tool": self.config.tool}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _retry_after_seconds(self, value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(value)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
            except Exception:
                return None

    def _request(self, endpoint: str, params: dict[str, object]) -> requests.Response:
        url = self.config.base_url.rstrip("/") + "/" + endpoint
        merged = {**self._common_params(), **params}
        last_error: Exception | None = None
        for attempt in range(1, self.config.max_attempts + 1):
            self.limiter.wait()
            try:
                response = self.session.get(
                    url,
                    params=merged,
                    timeout=(self.config.connect_timeout_seconds, self.config.read_timeout_seconds),
                )
                if response.status_code in TRANSIENT_STATUS:
                    if attempt == self.config.max_attempts:
                        response.raise_for_status()
                    retry_after = self._retry_after_seconds(response.headers.get("Retry-After"))
                    if retry_after is None:
                        backoff = min(
                            self.config.backoff_max_seconds,
                            self.config.backoff_base_seconds * (2 ** (attempt - 1)),
                        )
                        retry_after = backoff + random.uniform(0, min(0.25, backoff / 4))
                    self.sleep(retry_after)
                    continue
                response.raise_for_status()
                # Read the body inside the retry loop so a truncated transfer is retried here.
                _ = response.content
                return response
            except requests.HTTPError as exc:
                last_error = exc
                status = getattr(exc.response, "status_code", None)
                if status is not None and status not in TRANSIENT_STATUS:
                    raise NcbiHTTPError(redact(exc), response=exc.response) from None
                if attempt == self.config.max_attempts:
                    break
                self._backoff(attempt)
            except RETRYABLE_EXCEPTIONS as exc:
                last_error = exc
                if attempt == self.config.max_attempts:
                    break
                self._backoff(attempt)
        raise RuntimeError(f"NCBI request failed after {self.config.max_attempts} attempts: {redact(last_error)}")

    def _backoff(self, attempt: int) -> None:
        backoff = min(self.config.backoff_max_seconds, self.config.backoff_base_seconds * (2 ** (attempt - 1)))
        self.sleep(backoff + random.uniform(0, min(0.25, backoff / 4)))

    def search_pmc(self, query: str, *, limit: int | None = None) -> SearchResult:
        if limit is None:
            limit = self.config.search_result_limit
        ids: list[str] = []
        seen: set[str] = set()
        total_count: int | None = None
        retstart = 0
        target = limit

        while total_count is None or retstart < total_count:
            if target is not None and len(ids) >= target:
                break
            remaining = None if target is None else target - len(ids)
            retmax = self.config.search_page_size if remaining is None else min(self.config.search_page_size, remaining)
            response = self._request(
                "esearch.fcgi",
                {
                    "db": "pmc",
                    "term": query,
                    "retmode": "json",
                    "retstart": retstart,
                    "retmax": retmax,
                },
            )
            payload = response.json()
            result = payload.get("esearchresult", {})
            if total_count is None:
                total_count = int(result.get("count", 0))
            raw_ids = result.get("idlist", [])
            if not isinstance(raw_ids, list):
                raise ValueError("NCBI ESearch returned a non-list idlist")
            for uid in raw_ids:
                digits = str(uid).strip()
                if not digits.isdigit():
                    continue
                pmcid = f"PMC{digits}"
                if pmcid not in seen:
                    seen.add(pmcid)
                    ids.append(pmcid)
                    if target is not None and len(ids) >= target:
                        break
            if not raw_ids:
                break
            retstart += len(raw_ids)

        total = total_count or 0
        return SearchResult(
            query=query,
            pmcids=ids,
            total_count=total,
            returned_count=len(ids),
            limit=limit,
            truncated=total > len(ids),
        )

    def fetch_pmc_xml(self, pmcid: str) -> bytes:
        response = self._request(
            "efetch.fcgi",
            {"db": "pmc", "id": pmcid, "retmode": "xml"},
        )
        content = response.content
        if not content.strip():
            raise ValueError(f"NCBI EFetch returned an empty response for {pmcid}")
        return content
