"""Process-local Azure OpenAI cooldowns and rate-limit telemetry."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import Lock
from urllib.parse import urlsplit

from agent_core.llm_budget import check_provider_deadline
from agent_core.logging_utils import get_logger

logger = get_logger(__name__)

_QUOTA_HEADERS = {
    f"x-ratelimit-{field}-{unit}" for field in ("limit", "remaining", "reset") for unit in ("requests", "tokens")
}


@dataclass(frozen=True, slots=True)
class RateLimitKey:
    endpoint: str
    deployment: str

    @classmethod
    def azure(cls, endpoint: str, deployment: str) -> RateLimitKey:
        # The resource and v1 base URLs address the same deployment. Retain
        # any gateway path prefix, but never store URL credentials or queries.
        url = urlsplit(endpoint)
        port = url.port
        if (url.scheme, port) in {("https", 443), ("http", 80)}:
            port = None
        host = url.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        authority = f"{host}:{port}" if port is not None else host
        path = url.path.rstrip("/").removesuffix("/openai/v1")
        return cls(f"{url.scheme}://{authority}{path}", deployment)


class RateLimitCoordinator:
    """Track only active cooldowns. No lock is held during sleep or transport."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = Lock()
        self._until: dict[RateLimitKey, float] = {}

    def defer(self, key: RateLimitKey, seconds: float) -> None:
        with self._lock:
            now = self._clock()
            self._until = {k: end for k, end in self._until.items() if end > now}
            if seconds > 0:
                self._until[key] = max(self._until.get(key, now), now + seconds)

    def wait(self, key: RateLimitKey, sleeper: Callable[[float], None]) -> None:
        while True:
            with self._lock:
                remaining = self._until.get(key, 0.0) - self._clock()
                if remaining <= 0:
                    self._until.pop(key, None)
                    return
            check_provider_deadline(minimum_seconds=remaining)
            logger.debug(
                "Waiting for Azure OpenAI cooldown", extra={"model": key.deployment, "delay_seconds": remaining}
            )
            sleeper(remaining)
            # Another in-flight request may have extended the cooldown.


def observe_quota_headers(headers: object, deployment: str) -> None:
    """Only log the six quota fields. Reset values may include duration units."""
    if not isinstance(headers, Mapping):
        return
    quota = {
        name.lower().replace("x-ratelimit-", "ratelimit_").replace("-", "_"): value
        for name, value in headers.items()
        if isinstance(name, str) and name.lower() in _QUOTA_HEADERS
    }
    if quota:
        logger.debug("Azure OpenAI rate limits", extra={"model": deployment, **quota})
