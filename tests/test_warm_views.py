"""The dashboard's kept views (adatta.api.warm): served as built while fresh, served as
built and rebuilt in the background once stale, and kept when a rebuild fails."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from typing import Any

from adatta.api.warm import NAME, Warm

T0 = datetime(2026, 12, 18, 12, tzinfo=UTC)


class FakeSession:
    closed = 0

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        FakeSession.closed += 1


def _settle() -> None:
    for t in threading.enumerate():
        if t.name == NAME:
            t.join(timeout=5)


def _warm(clock: list[datetime]) -> Warm:
    return Warm(lambda: FakeSession(), lambda: clock[0])  # type: ignore[arg-type, return-value]


def test_a_fresh_view_is_served_as_built() -> None:
    clock = [T0]
    w = _warm(clock)
    built: list[int] = []

    def make(_: Any) -> int:
        built.append(1)
        return len(built)

    assert w.get("k", make) == 1
    clock[0] = T0 + timedelta(minutes=4)
    assert w.get("k", make) == 1 and len(built) == 1


def test_a_stale_view_is_served_then_rebuilt_in_the_background() -> None:
    clock = [T0]
    w = _warm(clock)
    n = [0]

    def make(_: Any) -> int:
        n[0] += 1
        return n[0]

    assert w.get("k", make) == 1
    clock[0] = T0 + timedelta(minutes=6)
    assert w.get("k", make) == 1  # no wait: the kept view
    _settle()
    assert w.get("k", make) == 2  # rebuilt, and fresh again


def test_a_failed_rebuild_keeps_the_view_and_tries_again() -> None:
    clock = [T0]
    w = _warm(clock)
    w.get("k", lambda _: "kept")
    clock[0] = T0 + timedelta(minutes=6)

    def boom(_: Any) -> str:
        raise RuntimeError("db down")

    assert w.get("k", boom) == "kept"
    _settle()
    assert w.get("k", lambda _: "new") == "kept"  # stale still: served, rebuilt behind
    _settle()
    assert w.get("k", lambda _: "newer") == "new"


def test_warming_builds_each_view_once_and_closes_its_sessions() -> None:
    before = FakeSession.closed
    w = _warm([T0])
    w.warm({"a": lambda _: 1, "b": lambda _: 2}).join(timeout=5)
    assert w.get("a", lambda _: 9) == 1 and w.get("b", lambda _: 9) == 2
    assert FakeSession.closed - before == 2
