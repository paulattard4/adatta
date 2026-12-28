import pytest

from adatta.adapters.quota import QuotaExceeded, QuotaPlanner


def test_backfill_reserve_is_kept_for_live() -> None:
    q = QuotaPlanner(daily_limit=10, per_minute_limit=100, reserve_fraction=0.3)
    for _ in range(7):
        q.acquire()
    with pytest.raises(QuotaExceeded):
        q.acquire()  # backfill budget (7) exhausted
    q.acquire(live=True)  # live capture may still use the reserve
    assert q.used_today == 8


def test_daily_limit_hard_stop() -> None:
    q = QuotaPlanner(daily_limit=2, per_minute_limit=100, reserve_fraction=0)
    q.acquire(live=True)
    q.acquire(live=True)
    with pytest.raises(QuotaExceeded):
        q.acquire(live=True)


def test_per_minute_limit_sleeps() -> None:
    t = [0.0]
    slept: list[float] = []
    q = QuotaPlanner(100, 2, 0, clock=lambda: t[0], sleep=lambda s: slept.append(s))
    q.acquire()
    q.acquire()
    q.acquire()
    assert slept and slept[0] == 60


def test_sync_from_header() -> None:
    q = QuotaPlanner(100, 10, 0)
    q.sync_from_header(remaining_today=40)
    assert q.used_today == 60


def test_a_plan_lapse_does_not_stick() -> None:
    """2026-12-28: during the renewal the account ran on the free plan (limit 100, 0 left).
    Against our 7,500 that read as 7,500 used, and the dashboard's long-running feed stayed
    stopped after Pro came back. With the limit header the provider's count is taken as it is."""
    q = QuotaPlanner(7500, 300, 0.3)
    q.sync_from_header(remaining_today=0, limit_today=100)
    assert q.used_today == 100
    q.sync_from_header(remaining_today=6282, limit_today=7500)
    assert q.used_today == 1218
    q.acquire(live=True)


def test_a_new_utc_day_starts_at_zero() -> None:
    from datetime import date

    today = [date(2026, 12, 28)]
    q = QuotaPlanner(10, 100, 0, day=lambda: today[0])
    q.sync_from_header(remaining_today=0)
    with pytest.raises(QuotaExceeded):
        q.acquire(live=True)
    today[0] = date(2026, 12, 29)
    assert q.used_today == 0
    q.acquire(live=True)
