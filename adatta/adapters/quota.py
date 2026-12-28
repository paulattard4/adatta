"""Quota planner: daily + per-minute budgets with a reserve for the live capture jobs."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime


class QuotaExceeded(RuntimeError):
    pass


class QuotaPlanner:
    def __init__(
        self,
        daily_limit: int,
        per_minute_limit: int,
        reserve_fraction: float = 0.3,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        day: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        self.daily_limit = daily_limit
        self.per_minute_limit = per_minute_limit
        self.reserve_fraction = reserve_fraction
        self._clock = clock
        self._sleep = sleep
        self._day_of = day
        self._day = day()
        self._used_today = 0
        self._recent: deque[float] = deque()

    def _roll(self) -> None:
        """A long-running process (the dashboard API) starts each UTC day at zero."""
        today = self._day_of()
        if today != self._day:
            self._day, self._used_today = today, 0

    @property
    def used_today(self) -> int:
        self._roll()
        return self._used_today

    def sync_from_header(self, remaining_today: int, limit_today: int | None = None) -> None:
        """Trust the provider's reported remaining count (x-ratelimit-requests-remaining).

        With its limit header (x-ratelimit-requests-limit) the provider's own count is taken as
        it stands: a plan that changed for a while (the account fell to the free plan during the
        renewal of 2026-12-28) must not leave our count stuck at our own limit. Without it, the
        count only rises."""
        self._roll()
        if limit_today is not None:
            self._used_today = max(0, limit_today - remaining_today)
        else:
            self._used_today = max(self._used_today, self.daily_limit - remaining_today)

    def backfill_budget_left(self) -> int:
        """Requests backfill may still use today (the reserve is kept for live capture)."""
        self._roll()
        allowed = int(self.daily_limit * (1 - self.reserve_fraction))
        return max(0, allowed - self._used_today)

    def acquire(self, *, live: bool = False) -> None:
        self._roll()
        if self._used_today >= self.daily_limit:
            raise QuotaExceeded("daily limit reached")
        if not live and self.backfill_budget_left() <= 0:
            raise QuotaExceeded("backfill budget exhausted (reserve kept for live capture)")
        now = self._clock()
        while self._recent and now - self._recent[0] >= 60:
            self._recent.popleft()
        if len(self._recent) >= self.per_minute_limit:
            self._sleep(max(0.0, 60 - (now - self._recent[0])))
            self._recent.popleft()
        self._recent.append(self._clock())
        self._used_today += 1
