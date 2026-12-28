"""D137 (O33): W2's live refits and T-24h pairs. Refits follow P's passing refits inside the
window's refit range, with D128's redo and D135's allowance after it; pairs compare W2 with
the refit served at each T-24h, once per fixture, never from a refit of another as-of; check
6 reads each refit's recorded pass. The API never reads the shadow table."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import select
from test_backtest import LEAGUES
from test_serve import AS_OF, PROD, K, World, lively_draws

from adatta.db import models
from adatta.eval import goal_walk as egw
from adatta.eval import harness
from adatta.model import goal_walk_live as gwl
from adatta.model import team_strength as ts
from adatta.sim import goal_walk_shadow as gws
from adatta.sim import serve

W2 = "phase1b_strength_open_xg_gw_w2"
GATE = {
    **egw.load_live_gate(),
    "opens": "2026-11-16",
    "closes": "2027-06-01",
    "bundles": ["england"],
}


def _fd(as_of: datetime) -> ts.FitData:
    idx = np.array([0, 1, 2, 3, 4, 5])
    return ts.FitData(
        home=idx[[0, 2, 4, 1, 3, 5]], away=idx[[1, 3, 5, 0, 2, 4]],
        league=np.array([0, 0, 0, 1, 1, 1]), step=np.array([0, 0, 0, 1, 1, 1]),
        hg=np.zeros(6, np.int64), ag=np.zeros(6, np.int64), season_start=np.zeros(2, bool),
        team_ids=np.arange(1, 7), leagues=LEAGUES, start=as_of - timedelta(days=7), n_steps=2,
    )  # fmt: skip


def w2_refit(w: World, as_of: datetime, status: str = "ok") -> int:
    fd = _fd(as_of)
    key = gwl.refit_key("h", "england", as_of)
    w.store.put(key, serve.encode_refit(lively_draws(fd, seed=7), fd, {"bundle": "england"}))
    r = models.ModelRun(model_name=W2, component=gwl.COMPONENT, status=status, created_at=as_of,
                        as_of=as_of, window=gwl.WINDOW, git_commit="x", config_hash="h",
                        lockfile_hash="x", data_snapshot_hash="d", seed=1, trace_path=key,
                        manifest={"bundle": "england", "diag": {}})  # fmt: skip
    w.s.add(r)
    w.s.flush()
    return r.model_run_id


def tick(w: World, now: datetime) -> gws.Report:
    rep = gws.run(w.s, w.store, GATE, {"england": LEAGUES}, PROD, W2, 10, 1, now)
    w.s.commit()
    return rep


def rows(w: World, mid: int) -> dict[str, models.GoalWalkShadow]:
    S = models.GoalWalkShadow
    return {r.arm: r for r in w.s.scalars(select(S).where(S.match_id == mid))}


def test_w2s_spec_is_the_gates_model() -> None:
    s = gwl.spec(harness.load_config())
    assert s.model_name == W2 == egw.load_live_gate()["model"]
    assert s.goal_walk and s.walk_scale == 2.0
    first, redo = gwl.tries(s, egw.load_live_gate())
    assert first == s and (redo.target_accept, redo.draws) == (0.99, 4000)


def test_the_redo_gets_d135s_allowance_and_the_first_fit_none() -> None:
    ok = {"rhat_max": 1.0, "ess_bulk_min": 900.0, "ess_tail_min": 900.0}
    spread = {**ok, "divergences": 3.0, "transitions": 16000.0,
              **{f"div_chain_{k}": float(v) for k, v in enumerate((1, 1, 1, 0))}}  # fmt: skip
    held = {**spread, **{f"div_chain_{k}": float(v) for k, v in enumerate((3, 0, 0, 0))}}
    assert gwl.failures(spread, redone=False)  # P's live gates: none allowed
    assert not gwl.failures(spread, redone=True)
    assert gwl.failures(held, redone=True)  # one chain holds them all
    assert gwl.failures({**spread, "rhat_max": 1.05}, redone=True)


def test_w2_follows_ps_passing_refits_inside_the_refit_range(tmp_path: Path) -> None:
    w = World(tmp_path)
    early = w.refit(AS_OF - timedelta(days=14))  # before the range (opens - 7 days)
    w.refit(AS_OF, status="failed")
    p = w.refit(AS_OF + timedelta(days=7))
    assert early and [r.model_run_id for r in gwl.todo(w.s, PROD, W2, "england", GATE)] == [p]
    w2_refit(w, AS_OF + timedelta(days=7), status="failed")  # tried: not retried
    assert gwl.todo(w.s, PROD, W2, "england", GATE) == []


def test_a_t24h_pair_compares_w2_with_the_served_refit_once(tmp_path: Path) -> None:
    w = World(tmp_path)
    p = w.refit(AS_OF)
    w2 = w2_refit(w, AS_OF)
    mid = w.fixture(K)
    assert tick(w, K - timedelta(hours=30)).written == {}  # before T-24h
    rep = tick(w, K - timedelta(hours=22))
    assert rep.written == {"T-24h": 1} and rep.no_pair == 0
    got = rows(w, mid)
    assert set(got) == {"W2", "served"}
    assert (got["W2"].model_run_id, got["served"].model_run_id) == (w2, p)
    assert got["W2"].refit_as_of == got["served"].refit_as_of
    assert got["W2"].p_over25 != got["served"].p_over25  # two posteriors
    for r in got.values():
        assert abs(sum(r.matrix) - 1) < 1e-6 and abs(r.p_home + r.p_draw + r.p_away - 1) < 1e-6
    assert tick(w, K - timedelta(hours=21)).written == {}  # written once
    assert len(rows(w, mid)) == 2


def test_no_pair_without_w2s_refit_of_the_served_as_of(tmp_path: Path) -> None:
    w = World(tmp_path)
    w2_refit(w, AS_OF)
    w.refit(AS_OF)
    w.refit(AS_OF + timedelta(days=7))  # served now: W2 has no refit of it
    mid = w.fixture(K)
    rep = tick(w, K - timedelta(hours=22))
    assert rep.no_pair == 1 and rows(w, mid) == {}


def test_nothing_is_written_outside_the_window(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.refit(AS_OF)
    w2_refit(w, AS_OF)
    mid = w.fixture(K)
    late = {**GATE, "opens": "2026-11-22"}
    assert gws.run(w.s, w.store, late, {"england": LEAGUES}, PROD, W2, 10, 1,
                   K - timedelta(hours=22)).written == {}  # fmt: skip
    assert rows(w, mid) == {}


def test_check_6_reads_each_refits_recorded_pass() -> None:
    def frame(ok: list[bool]) -> pl.DataFrame:
        n = len(ok)
        return pl.DataFrame({"refit_ok": ok, "refit_rhat_max": [1.0] * n,
                             "refit_ess_bulk_min": [900.0] * n, "refit_ess_tail_min": [900.0] * n,
                             "refit_divergences": [2.0] * n,
                             "refit_ident_corr_max": [0.3] * n})  # fmt: skip

    gate = egw.load_live_gate()
    got = egw.refit_share(frame([True] * 10), frame([True] * 9 + [False]), gate)
    assert got[0]["W"] == 1.0 and got[0]["P"] == 0.9 and got[0]["pass"]
    assert not egw.refit_share(frame([True] * 8 + [False] * 2), frame([True] * 10), gate)[0]["pass"]


def test_the_api_never_reads_the_shadow_table() -> None:
    root = Path(__file__).resolve().parents[1] / "adatta" / "api"
    for f in root.rglob("*.py"):
        src = f.read_text()
        assert "goal_walk_shadow" not in src and "GoalWalkShadow" not in src, f
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.ImportFrom) and n.module:
                assert "goal_walk" not in n.module, f


def test_the_refit_range_starts_a_week_before_the_window() -> None:
    gate = egw.load_live_gate()
    assert gwl.refits_from(gate) == datetime(2027, 6, 14, tzinfo=UTC)
    assert gwl.closes(gate) == datetime(2029, 7, 1, tzinfo=UTC)
