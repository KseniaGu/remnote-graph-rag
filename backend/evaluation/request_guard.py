"""Durable local limits for explicitly requested evaluation calls."""

import asyncio
import fcntl
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic

from backend.utils.chat_limits import (
    EvaluationBudgetExceeded as EvaluationGuardExceeded,
)
from backend.utils.chat_limits import (
    EvaluationBudgetUnavailable as EvaluationGuardUnavailable,
)

QUOTA_MAX_AGE = timedelta(minutes=15)


def _is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _persist_ledger(path, state):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, encoding="utf-8"
        ) as handle:
            temporary = Path(handle.name)
            json.dump(state, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class EvaluationGuard:
    def __init__(
        self,
        path: Path,
        *,
        quota: dict,
        max_attempts: int,
        max_web_attempts: int = 0,
        fixed_provider: str | None = None,
        quota_scope: str | None = None,
        max_refreshes: int = 0,
    ):
        self.path = Path(path).resolve()
        self.quota = dict(quota)
        self.max_attempts = max_attempts
        self.max_web_attempts = max_web_attempts
        self.allow_tavily = max_web_attempts > 0
        if fixed_provider is not None and (
            not fixed_provider or fixed_provider != fixed_provider.strip()
        ):
            raise ValueError("fixed provider must name one explicit upstream provider")
        self.fixed_provider = fixed_provider
        if (
            type(max_refreshes) is not int
            or not 0 <= max_refreshes <= 2
            or (quota_scope is not None and not _is_digest(quota_scope))
            or (max_refreshes and (quota_scope is None or not fixed_provider))
        ):
            raise ValueError("invalid evaluation quota refresh binding")
        self._quota_scope = quota_scope
        self._max_refreshes = max_refreshes
        self._refreshes = 0
        self._started_clock = None
        self.attempts = 0
        self.web_attempts = 0
        self._lock = None
        self._clients = []

    def _observation(self, quota=None, *, now=None):
        quota = self.quota if quota is None else quota
        try:
            if set(quota) != {
                "observed_at",
                "provider",
                "model",
                "remaining_requests",
                "demo_reserve",
                "daily_batch_limit",
            }:
                raise ValueError
            observed = datetime.fromisoformat(quota["observed_at"])
            if observed.tzinfo is None:
                raise ValueError
            observed = observed.astimezone(UTC)
            now = self._clock() if now is None else now
            if (
                observed.date() != now.date()
                or not timedelta(0) <= now - observed <= QUOTA_MAX_AGE
            ):
                raise ValueError
            if (
                quota["provider"] != "openrouter"
                or not isinstance(quota["model"], str)
                or not quota["model"]
            ):
                raise ValueError
            for key in ("remaining_requests", "demo_reserve", "daily_batch_limit"):
                if type(quota[key]) is not int or quota[key] < 0:
                    raise ValueError
            if (
                type(self.max_attempts) is not int
                or self.max_attempts <= 0
                or type(self.max_web_attempts) is not int
                or self.max_web_attempts < 0
            ):
                raise ValueError
            return observed
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise EvaluationGuardUnavailable(
                "invalid or stale quota observation"
            ) from exc

    def _clock(self):
        now = datetime.now(UTC)
        if self._started_clock is not None:
            started_utc, started_monotonic = self._started_clock
            elapsed = monotonic() - started_monotonic
            if elapsed < 0 or abs((now - started_utc).total_seconds() - elapsed) > 5:
                raise EvaluationGuardUnavailable("evaluation quota clock changed")
        return now

    def fresh_seconds(self) -> float:
        """Return usable freshness under the lock, including the UTC reset boundary."""
        if not self.active:
            raise EvaluationGuardUnavailable("evaluation guard is not locked")
        now = self._clock()
        observed = self._observation(now=now)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            days=1
        )
        return (min(observed + QUOTA_MAX_AGE, midnight) - now).total_seconds()

    def refresh(self, quota: dict, *, scope: str, source_sha256: str) -> dict:
        """Apply a reviewed same-pool observation without increasing any allowance."""
        if (
            not self.active
            or scope != self._quota_scope
            or self._refreshes >= self._max_refreshes
            or not _is_digest(source_sha256)
        ):
            raise EvaluationGuardUnavailable("quota refresh is not authorized")
        now = self._clock()
        previous = self._observation(now=now)
        observed = self._observation(quota, now=now)
        if observed <= previous or any(
            quota[key] != self.quota[key]
            for key in ("provider", "model", "demo_reserve", "daily_batch_limit")
        ):
            raise EvaluationGuardUnavailable(
                "quota refresh changed the grant or was replayed"
            )
        day = self.state["days"][self.day]
        reserved = len(day["reservations"])
        if self.attempts >= self.max_attempts or reserved >= day["ceiling"]:
            raise EvaluationGuardExceeded("provider attempt limit reached")
        # Pool totals do not identify which ledger attempts have appeared upstream.
        ceiling = min(
            day["ceiling"], max(0, quota["remaining_requests"] - quota["demo_reserve"])
        )
        receipt = {
            "scope_sha256": scope,
            "source_sha256": source_sha256,
            "observed_at": observed.isoformat(),
            "accepted_at": now.isoformat(),
            "valid_until": min(
                observed + QUOTA_MAX_AGE,
                now.replace(hour=0, minute=0, second=0, microsecond=0)
                + timedelta(days=1),
            ).isoformat(),
            "remaining_requests": quota["remaining_requests"],
            "uncertain_reservations_debited": reserved,
            "previous_ceiling": day["ceiling"],
            "ceiling": ceiling,
            "run_attempts": self.attempts,
        }
        self.state["days"][self.day] = {
            **day,
            "ceiling": ceiling,
            "refreshes": [*day.get("refreshes", ()), receipt],
        }
        # A persistence exception terminates the run. The old observation remains in use.
        self._persist()
        self.quota = dict(quota)
        self._refreshes += 1
        return receipt

    def __enter__(self):
        observed = self._observation()
        if self._quota_scope is not None:
            self._started_clock = (datetime.now(UTC), monotonic())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = self.path.with_suffix(".lock").open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state = (
                json.loads(self.path.read_text())
                if self.path.exists()
                else {"version": "request-guard-v1", "days": {}}
            )
            if self.state.get("version") != "request-guard-v1" or not isinstance(
                self.state.get("days"), dict
            ):
                raise EvaluationGuardUnavailable("invalid evaluation guard ledger")
            self.day = observed.date().isoformat()
            day = self.state["days"].setdefault(
                self.day,
                {
                    "reservations": [],
                    "ceiling": self.quota["daily_batch_limit"],
                    "observations": {},
                },
            )
            if (
                not isinstance(day.get("reservations"), list)
                or type(day.get("ceiling")) is not int
                or not isinstance(day.get("observations"), dict)
            ):
                raise EvaluationGuardUnavailable("invalid evaluation guard day")
            timestamps = [datetime.fromisoformat(item) for item in day["reservations"]]
            if any(
                item.tzinfo is None or item.date().isoformat() != self.day
                for item in timestamps
            ):
                raise EvaluationGuardUnavailable("invalid evaluation reservations")
            identity = hashlib.sha256(
                json.dumps(
                    {
                        key: self.quota[key]
                        for key in ("observed_at", "provider", "remaining_requests")
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            baseline = day["observations"].setdefault(
                identity, sum(item <= observed for item in timestamps)
            )
            if self._quota_scope is not None:
                baseline = 0
                refreshes = day.get("refreshes", [])
                if not isinstance(refreshes, list) or any(
                    not isinstance(item, dict) for item in refreshes
                ):
                    raise EvaluationGuardUnavailable("invalid quota refresh ledger")
            if type(baseline) is not int or not 0 <= baseline <= len(timestamps):
                raise EvaluationGuardUnavailable("invalid observation baseline")
            day["ceiling"] = min(
                day["ceiling"],
                self.quota["daily_batch_limit"],
                baseline
                + max(0, self.quota["remaining_requests"] - self.quota["demo_reserve"]),
            )
            self._persist()
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def register_clients(self, sync_client, async_client):
        self._clients.append((sync_client, async_client))

    async def _close_clients(self):
        while self._clients:
            sync_client, async_client = self._clients.pop()
            try:
                sync_client.close()
            finally:
                await async_client.aclose()

    def _unlock(self):
        if self._lock is not None:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def __exit__(self, *_):
        try:
            if self._clients:
                asyncio.run(self._close_clients())
        finally:
            self._unlock()

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, *_):
        try:
            await self._close_clients()
        finally:
            self._unlock()

    def _persist(self):
        _persist_ledger(self.path, self.state)

    def reserve(self, kind: str, *, provider: str = "", model: str = ""):
        if self._lock is None:
            raise EvaluationGuardUnavailable("evaluation guard is not locked")
        observed = self._observation()
        if observed.date().isoformat() != self.day:
            raise EvaluationGuardUnavailable("quota day changed")
        if kind == "web_search":
            if not self.allow_tavily:
                raise EvaluationGuardUnavailable("web access not enabled")
            return
        if kind == "web_attempt":
            if self.web_attempts >= self.max_web_attempts:
                raise EvaluationGuardExceeded("web attempt limit reached")
            self.web_attempts += 1
            return
        if (
            kind not in {"llm", "judge"}
            or provider != self.quota["provider"]
            or model != self.quota["model"]
        ):
            raise EvaluationGuardUnavailable("provider or model differs from quota")
        day = self.state["days"][self.day]
        if (
            self.attempts >= self.max_attempts
            or len(day["reservations"]) >= day["ceiling"]
        ):
            raise EvaluationGuardExceeded("provider attempt limit reached")
        day["reservations"].append(self._clock().isoformat())
        self._persist()
        self.attempts += 1

    def provenance(self):
        return {"provider_attempts": self.attempts, "web_attempts": self.web_attempts}

    @property
    def total_attempts(self) -> int:
        return self.attempts

    @property
    def active(self) -> bool:
        return self._lock is not None
