"""The dashboard's slow default views, kept warm.

Three calls read every stored forecast and price and take 7-25 seconds cold: the played
page's unfiltered list (it fills that page's dropdowns), the bets page, and the fixtures
page's unfiltered list (its competition dropdown). Next's proxy gives up after its time
limit, so a cold call could fail the page. `Warm` keeps each view: a call within `ttl` of
the last build is served as built; an older one is served as built while one background
thread rebuilds it on its own session; only the first call of a key waits. The stored rows
change on the capture tick (every 15 minutes), so a view is at most about `ttl` plus one
build behind them. Filtered calls are not kept: they are fast."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

TTL = timedelta(minutes=5)
NAME = "adatta-warm"  # the background builds' thread name


class Warm:
    def __init__(self, sessions: Callable[[], Session], clock: Callable[[], datetime],
                 ttl: timedelta = TTL) -> None:  # fmt: skip
        self.sessions, self.clock, self.ttl = sessions, clock, ttl
        self._kept: dict[Any, tuple[datetime, Any]] = {}
        self._building: set[Any] = set()
        self._lock = threading.Lock()

    def _build(self, key: Any, make: Callable[[Session], Any]) -> Any:
        s = self.sessions()
        try:
            out = make(s)
        finally:
            s.rollback()
            s.close()
        with self._lock:
            self._kept[key] = (self.clock(), out)
        return out

    def _rebuild(self, key: Any, make: Callable[[Session], Any]) -> None:
        try:
            self._build(key, make)
        except Exception:  # the kept view stays served; the next call tries again
            log.exception("rebuilding the kept view %r failed", key)
        finally:
            with self._lock:
                self._building.discard(key)

    def get(self, key: Any, make: Callable[[Session], Any]) -> Any:
        """The view under `key`, built by `make(session)` on a session of its own."""
        with self._lock:
            hit = self._kept.get(key)
            stale = hit is None or not timedelta(0) <= self.clock() - hit[0] < self.ttl
            start = hit is not None and stale and key not in self._building
            if start:
                self._building.add(key)
        if hit is None:
            return self._build(key, make)
        if start:
            threading.Thread(target=self._rebuild, args=(key, make), daemon=True, name=NAME).start()
        return hit[1]

    def warm(self, jobs: dict[Any, Callable[[Session], Any]]) -> threading.Thread:
        """Build each view in one background thread (at start-up), so no page waits."""

        def run() -> None:
            for key, make in jobs.items():
                try:
                    self._build(key, make)
                except Exception:
                    log.exception("warming the view %r failed", key)

        t = threading.Thread(target=run, daemon=True, name=NAME)
        t.start()
        return t
