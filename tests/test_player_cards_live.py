"""P3b-9 live batch (D100, docs/PHASE3B_TASKS.md "Live batch"): each side's card
distribution is rebuilt from the shadow row's refit and referee and reproduces the stored
total; the window is judged at 97.5%, once, after its date; the dry run reads no outcome."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_backtest import LEAGUES
from test_cards_live import MON, K, stored_refit
from test_serve import World

from adatta.db import models
from adatta.eval import scorers as es
from adatta.model import player_cards_live as pcl
from adatta.sim import cards_shadow as cs


def _shadowed(w: World) -> int:
    stored_refit(w, MON)
    mid = w.fixture(K)
    w.s.add(models.FixtureSnapshot(match_id=mid, source_id="api_football",
                                   observed_at=K - timedelta(hours=30), kickoff_time=K,
                                   status="NS", referee="R0 name"))  # fmt: skip
    w.s.flush()
    ident = {"R0 name": "England|R0"}
    for t in (K - timedelta(hours=23), K - timedelta(minutes=50)):  # T-24h, then T-60m
        cs.run(w.s, w.store, {"england": list(LEAGUES)}, t,
               identify=lambda lg, raw: ident.get(raw, raw))  # fmt: skip
    m = w.s.get(models.Match, mid)
    assert m is not None
    m.status = "FT"
    w.s.flush()
    return mid


def test_the_sides_rebuild_reproduces_the_stored_total(tmp_path: Path) -> None:
    w = World(tmp_path)
    mid = _shadowed(w)
    gate = pcl.load_gate()
    rows = pcl.shadow_rows(w.s, gate, K + timedelta(hours=3))
    assert sorted(rows["milestone"].to_list()) == ["T-24h", "T-60m"]
    sides, st = pcl.rebuild_sides(w.s, w.store, rows)
    assert st["coherent"] == 2 and st["incoherent"] == 0 and st["missing_refit"] == 0
    assert st["max_gap"] <= pcl.TOL
    assert sides.height == 4 and set(sides["horizon"]) == {"lk", "24"}
    for p in sides["pmf"].to_list():
        assert 0.99 < sum(p) <= 1.0 + 1e-12
    # a stored total that the refit doesn't reproduce is dropped, never repaired
    bad = rows.with_columns(total=pl.col("total").list.eval(pl.element() * 0.9))
    _, st2 = pcl.rebuild_sides(w.s, w.store, bad)
    assert st2["coherent"] == 0 and st2["incoherent"] == 2
    gone = rows.with_columns(model_run_id=pl.lit(10**6, pl.Int64))
    _, st3 = pcl.rebuild_sides(w.s, w.store, gone)
    assert st3["missing_refit"] == 2
    assert mid in rows["match_id"].to_list()


def test_the_dry_run_counts_inputs_and_reads_no_outcome(tmp_path: Path) -> None:
    w = World(tmp_path)
    mid = _shadowed(w)
    out = pcl.inputs(w.s, w.store, K + timedelta(hours=3))
    assert out["with_T-60m"] == 1 and out["with_T-24h"] == 1 and out["passes"]
    assert out["lineups_before_kickoff"] == 0 and out["detail_player_stats"] == 0
    assert mid
    # no outcome table or player statistic in the dry run's path
    src = "".join(inspect.getsource(f) for f in (pcl.inputs, pcl.shadow_rows,
                                                 pcl.rebuild_sides))  # fmt: skip
    for name in ("TeamMatchStat", "MatchResult", "appearances", "y_card", "yellow_cards"):
        assert name not in src


def test_the_window_is_judged_at_97_5_percent_once_after_its_date(tmp_path: Path) -> None:
    gate = pcl.load_gate()
    assert gate["interval"] == 0.975 and gate["checks"] == [1, 2, 3, 4]
    z = pcl.z_of(gate["interval"])
    assert z == pytest.approx(2.2414, abs=1e-4)
    rng = np.random.default_rng(3)
    s = pl.DataFrame({"match_id": np.arange(200), "team_id": 1, "player_id": 1,
                      "model": "M3", "log_loss": rng.normal(1.0, 0.2, 200)})  # fmt: skip
    noise = rng.normal(0, 0.1, 200)
    s = pl.concat([s, s.with_columns(model=pl.lit("B0"), log_loss=pl.col("log_loss") + noise)])
    a, b = es.paired(s, "M3", "B0"), es.paired(s, "M3", "B0", z=z)
    assert (b["hi"][0] - b["mean"][0]) / (a["hi"][0] - a["mean"][0]) == pytest.approx(z / 1.96)
    w = World(tmp_path)
    ok = {"leakage_ok": True, "consistency_gap": 0.0}
    after = datetime(2027, 6, 16, tzinfo=UTC)
    assert "after 2027-06-15" in str(pcl.refuse(datetime(2027, 6, 1, tzinfo=UTC), w.store,
                                                gate, 2000, ok))  # fmt: skip
    assert "under" in str(pcl.refuse(after, w.store, gate, 1499, ok))
    assert "leakage" in str(pcl.refuse(after, w.store, gate, 2000, {**ok, "leakage_ok": False}))
    assert "consistency" in str(pcl.refuse(after, w.store, gate, 2000,
                                           {**ok, "consistency_gap": 1e-6}))  # fmt: skip
    assert pcl.refuse(after, w.store, gate, 2000, ok) is None
    w.store.put(pcl.MARKER, b"{}")
    assert "never re-judged" in str(pcl.refuse(after, w.store, gate, 2000, ok))
