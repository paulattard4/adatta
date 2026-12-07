"""D75's shadow: a warm twin for each passing live refit in the window, from the previous
twin when recent, compared with the served refit; the acceptance over the twins."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_backtest import config, matches
from test_serve import World

from adatta.model import warm_serving as ws
from adatta.sim import serve


class FakeChain:
    def __init__(self) -> None:
        self.loaded: list[bytes | None] = []
        self.next: dict[str, Any] = {}  # the draws the next fit returns

    def load(self, raw: bytes | None) -> None:
        self.loaded.append(raw)

    def fit(self, fd: Any, seed: int) -> tuple[dict[str, Any], dict[str, float]]:
        warm = self.loaded[-1] is not None
        return self.next, {"rhat_max": 1.001, "ess_bulk_min": 900.0,
                                  "ess_tail_min": 900.0, "divergences": 0.0,
                                  "fit_s": 300.0 if warm else 500.0,
                                  "warm_weeks": 1.0 if warm else -1.0}  # fmt: skip

    def state_bytes(self) -> bytes:
        return b"state"


def test_twins_follow_the_served_refits_inside_the_window(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    start = datetime(2019, 1, 7, tzinfo=UTC)
    monkeypatch.setattr(ws, "SHADOW_FROM", start)
    w = World(tmp_path)
    w.refit(start - timedelta(days=7))  # before the window: no twin
    r1, r2 = w.refit(start), w.refit(start + timedelta(days=7))
    w.refit(start + timedelta(days=9), status="failed")  # failed: no twin
    cfg = config()
    due = ws.todo(w.s, w.store, "phase1b_strength_open_xg", "england")
    assert [r.model_run_id for r, _ in due] == [r1, r2]
    chain = FakeChain()
    df = matches()
    out = []
    for r, p in due:  # a twin agreeing exactly: the served refit's own draws
        chain.next = serve.decode_refit(w.store.get(r.trace_path))[0]  # type: ignore[arg-type]
        out.append(ws.twin(w.s, w.store, cfg, "england", r, p, df, chain))
    assert chain.loaded[0] is None and chain.loaded[1] == b"state"  # warm from twin 1
    assert not out[0]["warm"] and out[1]["warm"]
    assert out[1]["z_mc_max"] == pytest.approx(0.0) and out[1]["max_p_diff"] == pytest.approx(0.0)
    assert ws.todo(w.s, w.store, "phase1b_strength_open_xg", "england") == []


def _r(warm: bool, z: float = 2.0, dp: float = 0.001, ws_: float = 300.0) -> dict[str, Any]:
    return {
        "warm": warm,
        "z_mc_max": z,
        "z_mc_sq_sum": 50.0,
        "n_params": 100.0,
        "max_p_diff": dp,
        "warm_gates_ok": True,
        "warm_fit_s": ws_,
        "cold_fit_s": 450.0,
    }


def test_the_acceptance() -> None:
    ok = ws.assess([_r(False, ws_=460.0), _r(True), _r(True)], [True, True, True])
    assert ok["passed"] and ok["speedup"] == pytest.approx(1 - 300 / 450)
    assert not ws.assess([_r(True, z=5.5)], [True])["passed"]
    assert not ws.assess([_r(True, dp=0.006)], [True])["passed"]
    assert not ws.assess([_r(True, ws_=400.0)], [True])["checks"]["faster"]
    assert not ws.assess([], [])["passed"]


def test_a_late_twin_counts_in_agreement_but_not_in_speed() -> None:
    """D106: a twin fitted in a later serve run than its refit is left out of the speed
    median and reported apart; it still counts in the agreement checks."""
    late = {**_r(True, ws_=100.0), "late": True}
    res = ws.assess([_r(True), late], [True, True])
    assert res["warm_twins"] == 1 and res["speedup"] == pytest.approx(1 - 300 / 450)
    assert res["late_twins"] == [[100.0, 450.0]]
    assert not ws.assess([_r(True), {**late, "max_p_diff": 0.006}], [True, True])["passed"]
    assert not ws.assess([late], [True])["checks"]["faster"]  # no on-time warm twin


def test_the_two_twins_d106_names_are_late_without_the_field() -> None:
    """Spain's of 2 Dec and England's of 3 Dec were stored before the `late` field."""
    spain = {**_r(True, ws_=519.0), "bundle": "spain", "as_of": "2026-12-02T23:30:00+00:00"}
    eng = {**_r(True, ws_=994.0), "bundle": "england", "as_of": "2026-12-03T23:00:00+00:00"}
    on_time = {**_r(True), "bundle": "spain", "as_of": "2026-12-07T00:00:00+00:00"}
    assert ws.is_late(spain) and ws.is_late(eng) and not ws.is_late(on_time)
    res = ws.assess([spain, eng, on_time], [True, True, True])
    assert res["warm_twins"] == 1 and res["late_twins"] == [[519.0, 450.0], [994.0, 450.0]]
