"""P3b-6 / D74 revised: the cards model live, in shadow. When a refit is due, the stored
refit round-trips, a failing C2 gives way to C1 after its one redo, the tick writes each
milestone once (referee known or pool), the season-end judge is read once, and the API
never reads the shadow table."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import select
from test_backtest import LEAGUES
from test_serve import World

from adatta.db import models
from adatta.eval import cards_live as ev
from adatta.model import cards as mc
from adatta.model import cards_live as cl
from adatta.sim import cards_shadow as cs

MON = datetime(2026, 11, 2, tzinfo=UTC)
K = datetime(2026, 11, 14, 15, tzinfo=UTC)
IX = mc.Index(tuple(LEAGUES), tuple((lg, 2026) for lg in LEAGUES), (1, 2, 3, 4, 5, 6),
              ("England|R0", "England|R1"))  # fmt: skip


def _post(nd: int = 200) -> dict[str, np.ndarray]:
    return {"c_league": np.full((2, nd), np.log(2.0)), "c_ls": np.full((2, nd), np.log(2.0)),
            "h": np.zeros(nd), "nu": np.full((2, nd), 1.3), "sigma_match": np.full(nd, 0.2),
            "a": np.zeros((6, nd)), "b": np.zeros((6, nd)), "sigma_a": np.full(nd, 0.1),
            "sigma_b": np.full(nd, 0.1), "r": np.vstack([np.full(nd, 0.4), np.zeros(nd)]),
            "sigma_ref": np.full(nd, 0.3)}  # fmt: skip


def _clim() -> dict[tuple[int, bool], np.ndarray]:
    p = np.full(mc.MAX_TEAM + 1, 0.5)
    p[:6] += 20.0
    return {(lg, h): p / p.sum() for lg in LEAGUES for h in (True, False)}


def stored_refit(w: World, as_of: datetime, status: str = "ok") -> int:
    key = f"{cl.PREFIX}/england/{as_of:%Y%m%d}.npz"
    w.store.put(key, cl.encode(_post(), IX, _clim(), {"bundle": "england", "variant": "C2"}))
    r = models.ModelRun(model_name=cl.MODEL_NAME, component=cl.COMPONENT, status=status,
                        created_at=as_of, as_of=as_of, window=cl.WINDOW, git_commit="x",
                        config_hash="c", lockfile_hash="x", data_snapshot_hash="d", seed=1,
                        trace_path=key,
                        manifest={"bundle": "england", "variant": "C2"})  # fmt: skip
    w.s.add(r)
    w.s.flush()
    return r.model_run_id


def test_due_every_28_days_and_the_store_round_trips(tmp_path: Path) -> None:
    w = World(tmp_path)
    assert cl.due(w.s, "england", MON + timedelta(days=2)) == MON
    stored_refit(w, MON)
    assert cl.due(w.s, "england", MON + timedelta(days=8)) is None
    assert cl.due(w.s, "england", MON + timedelta(days=29)) == MON + timedelta(days=28)
    post, ix, clim, meta = cl.decode(cl.encode(_post(), IX, _clim(), {"variant": "C2"}))
    assert ix == IX and meta["variant"] == "C2" and set(clim) == set(_clim())
    assert np.allclose(post["r"], _post()["r"])


def test_a_c2_failing_after_its_redo_gives_way_to_c1(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    calls: list[tuple[str, int]] = []

    def fit(d: Any, v: str, scale: float = 1.0, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        calls.append((v, kw.get("draws", mc.DRAWS)))
        post = _post()
        ok = v != "C2"
        return post, {"gates_ok": ok, "rhat": 1.0 if ok else 1.02, "ess_bulk": 900.0,
                      "ess_tail": 900.0, "divergences": 0.0, "fit_s": 1.0}  # fmt: skip

    monkeypatch.setattr(mc, "ppc", lambda post, d: {"pass": True})
    monkeypatch.setattr(mc, "sensitivity", lambda post, alt: {"pass": True, "worst": {}})
    rows = [{"match_id": i // 2, "team_id": 1 + i % 2, "opp_id": 2 - i % 2, "is_home": i % 2 == 0,
             "league_id": 39, "season": 2026, "kickoff": MON - timedelta(days=60 - i),
             "bundle": "england", "cards": 2, "referee": "England|R0"}
            for i in range(20)]  # fmt: skip
    table = pl.DataFrame(rows, schema_overrides={"kickoff": pl.Datetime("us", "UTC")})
    w = World(tmp_path)
    row = cl.refit(w.s, w.store, table, "england", MON, fit=fit)
    assert row.status == "ok" and row.manifest["variant"] == "C1"
    assert [c for c in calls if c[0] == "C2" and c[1] == mc.REDO_DRAWS]  # the one redo
    assert [t["variant"] for t in row.manifest["tried"]] == ["C2", "C1"]


def test_the_tick_writes_each_milestone_once_with_the_referee_or_the_pool(tmp_path: Path) -> None:
    w = World(tmp_path)
    run_id = stored_refit(w, MON)
    mid = w.fixture(K)
    w.s.add(models.FixtureSnapshot(match_id=mid, source_id="api_football",
                                   observed_at=K - timedelta(hours=30), kickoff_time=K,
                                   status="NS", referee="R0 name"))  # fmt: skip
    w.s.flush()
    ident = {"R0 name": "England|R0"}
    rep = cs.run(w.s, w.store, {"england": list(LEAGUES)}, K - timedelta(minutes=50),
                 identify=lambda lg, raw: ident.get(raw, raw))  # fmt: skip
    assert "T-60m" in rep.written and rep.no_refit == 0
    S = models.CardsShadow
    r = w.s.scalars(select(S).where(S.match_id == mid, S.milestone == "T-60m")).one()
    assert r.model_run_id == run_id and r.referee_known and r.referee == "England|R0"
    assert sum(r.total) == pytest.approx(1.0, abs=1e-3)
    p = r.p_over
    assert p["3.5"][0] > p["4.5"][0] > p["5.5"][0]
    assert p["4.5"][1] - 1e-9 <= p["4.5"][0] <= p["4.5"][2] + 1e-9  # identical test draws
    assert r.expected > 0 and sum(r.clim_total) == pytest.approx(1.0, abs=1e-6)
    again = cs.run(w.s, w.store, {"england": list(LEAGUES)}, K - timedelta(minutes=45),
                   identify=lambda lg, raw: raw)  # fmt: skip
    assert again.written == {}  # once per match x milestone
    m2 = w.fixture(K + timedelta(days=1), home=3, away=4)  # no referee named: the pool
    cs.run(w.s, w.store, {"england": list(LEAGUES)}, K + timedelta(days=1) - timedelta(minutes=50),
           identify=lambda lg, raw: raw)  # fmt: skip
    r2 = w.s.scalars(select(S).where(S.match_id == m2, S.milestone == "T-60m")).one()
    assert not r2.referee_known and r2.referee is None


def test_no_passing_recent_refit_writes_nothing(tmp_path: Path) -> None:
    w = World(tmp_path)
    stored_refit(w, MON - timedelta(days=60))  # older than MAX_AGE
    mid = w.fixture(K)
    rep = cs.run(w.s, w.store, {"england": list(LEAGUES)}, K - timedelta(minutes=50),
                 identify=lambda lg, raw: raw)  # fmt: skip
    assert rep.no_refit >= 1
    assert not w.s.scalars(select(models.CardsShadow).where(
        models.CardsShadow.match_id == mid)).all()  # fmt: skip


def test_the_judge_scores_against_climatology_and_reads_once(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    good = np.zeros(41)
    good[2:7] = [0.15, 0.25, 0.3, 0.2, 0.1]
    flat = np.full(41, 1 / 41)
    recs = []
    for i in range(400):  # the model's forecast moves by match; climatology does not
        k = int(rng.integers(0, 2))
        t = np.roll(good, k)
        tot = int(rng.choice(len(t), p=t / t.sum()))  # outcomes drawn from the forecast
        yh, ya = tot // 2, tot - tot // 2
        recs.append({"match_id": i, "league_id": 39, "total": list(t), "clim_total": list(flat),
                     "y_home": yh, "y_away": ya})  # fmt: skip
    rows = pl.DataFrame(recs)
    v = ev.verdict(ev.scored(rows), ev.load_gate())
    assert v["c3"]["passes"] and v["n_matches"] == 400
    assert set(v["c4"]["calibration"]) == {"3.5", "4.5", "5.5"}  # D135: D85's check vs B_clim
    w = World(tmp_path)
    with pytest.raises(SystemExit, match="after 2027-02-07"):
        ev.judge(w.s, w.store, datetime(2027, 2, 1, tzinfo=UTC))
    with pytest.raises(SystemExit, match="under look look0"):
        ev.judge(w.s, w.store, datetime(2027, 2, 8, tzinfo=UTC))
    w.store.put(ev.MARKER, b"{}")  # the single read before D135
    with pytest.raises(SystemExit, match="already read"):
        ev.judge(w.s, w.store, datetime(2027, 7, 1, tzinfo=UTC))


def test_the_api_never_reads_the_cards_shadow() -> None:
    root = Path(__file__).resolve().parents[1] / "adatta" / "api"
    for f in root.rglob("*.py"):
        src = f.read_text()
        assert "cards_shadow" not in src and "CardsShadow" not in src, f
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.ImportFrom) and n.module:
                assert "cards_live" not in n.module and "cards_shadow" not in n.module, f
