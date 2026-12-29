"""D170: O3 judged now on the fresh window (adatta/eval/c2_fresh.py)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from adatta.adapters.storage import LocalStore
from adatta.eval import c2_fresh as cf

TUE = datetime(2026, 12, 29, 12, tzinfo=UTC)


def test_the_gate_reads_o3s_checks_at_two_looks() -> None:
    gate = cf.load_gate()
    lk = cf.gate_looks(gate)
    assert [x.name for x in lk] == ["look1", "look2"]
    assert lk[0].z == pytest.approx(2.796, abs=1e-3) and lk[0].interval == pytest.approx(
        0.9948, abs=1e-4
    )
    assert lk[1].z == pytest.approx(1.977) and lk[1].interval == pytest.approx(0.9520, abs=1e-4)
    assert lk[0].final_by == datetime(2026, 12, 29, tzinfo=UTC)
    lg = gate["league_gate"]
    assert sorted(lg["top_flights"]) == sorted(cf.top_flights())
    assert lg["routes"] == ["1", "2", "2T"] and lg["margin"] == 0.001


def test_a_look_is_claimed_once_and_never_on_a_monday(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    with pytest.raises(SystemExit, match="Monday"):
        cf.claim(store, "1", "abc", now=datetime(2026, 12, 28, 12, tzinfo=UTC))
    body = cf.claim(store, "1", "abc", now=TUE)
    assert body["look"] == "look1" and len(body["open"]) == 8
    lk, open_ = cf.claimed(store, "1")
    assert lk.name == "look1" and open_ == body["open"]
    with pytest.raises(SystemExit, match="no open claim"):
        cf.claimed(store, "2")
    with pytest.raises(SystemExit, match="technical failure"):  # claimed, no verdict
        cf.claim(store, "2", "abc", now=TUE)


def test_look_2_waits_and_judges_only_the_leagues_that_failed(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    cf.claim(store, "1", "abc", now=TUE)
    store.put(
        f"{cf.LEDGER}/look1/verdict.json", json.dumps({"passed": [203], "failed": []}).encode()
    )
    with pytest.raises(SystemExit, match="after 2027-07-07"):
        cf.claim(store, "2", "abc", now=TUE + timedelta(days=1))
    with pytest.raises(SystemExit, match="never re-judged"):
        cf.claimed(store, "1")
    body = cf.claim(store, "2", "abc", now=datetime(2027, 7, 8, tzinfo=UTC))
    assert body["look"] == "look2" and 203 not in body["open"] and len(body["open"]) == 7


def _pairs(n: int, gain: float, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([4, 3, 3], n)
    y = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)  # outcomes drawn from p
    hg, ag = np.choose(y, [2, 1, 0]), np.choose(y, [0, 1, 1])
    cols: dict[str, object] = {
        "match_id": np.arange(n), "league_id": np.full(n, 203), "hg": hg, "ag": ag,
        "cold_start": np.zeros(n, dtype=bool),
    }  # fmt: skip
    for sfx in ("", "_p"):
        cols |= {f"p_home{sfx}": p[:, 0], f"p_draw{sfx}": p[:, 1], f"p_away{sfx}": p[:, 2],
                 f"p_over25{sfx}": np.full(n, 0.5)}  # fmt: skip
    for s in cf.SCORES:
        ref = 1.0 + 0.05 * rng.standard_normal(n)
        cols[f"{s}_p"] = ref
        cols[s] = ref * (1 - gain) + 0.02 * rng.standard_normal(n)
    return pl.DataFrame(cols)


def _refits(n: int, bad: int = 0, slow: int = 0) -> pl.DataFrame:
    return pl.DataFrame({
        "as_of": [datetime(2026, 8, 3, tzinfo=UTC) + timedelta(days=7 * k) for k in range(n)],
        "refit_rhat_max": [1.02 if k < bad else 1.0 for k in range(n)],
        "refit_ess_bulk_min": [900] * n, "refit_ess_tail_min": [900] * n,
        "refit_divergences": [0] * n,
        "refit_fit_s": [4000.0 if k < slow else 300.0 for k in range(n)],
    })  # fmt: skip


def test_a_clear_gain_passes_on_route_1_with_every_safeguard() -> None:
    gate = cf.load_gate()
    v = cf.league_verdict(_pairs(140, 0.03), _refits(17), gate, 2.797)
    assert v["pass"] and "1" in v["routes"] and all(v["safeguards"].values())


def test_no_gain_fails_and_each_safeguard_can_fail_alone() -> None:
    gate = cf.load_gate()
    v = cf.league_verdict(_pairs(140, 0.0), _refits(17), gate, 2.797)
    assert not v["pass"] and "no route" in v["failed"]
    v = cf.league_verdict(_pairs(140, 0.03), _refits(17, bad=1), gate, 2.797)
    assert not v["pass"] and v["failed"] == ["inference"] and v["refits_failing"] == 1
    v = cf.league_verdict(_pairs(140, 0.03), _refits(17, slow=1), gate, 2.797)
    assert not v["pass"] and v["failed"] == ["runtime"]
    worse = _pairs(140, 0.03).with_columns(pl.col("BTTS:log_loss") * 1.05)
    v = cf.league_verdict(worse, _refits(17), gate, 2.797)
    assert not v["pass"] and v["failed"] == ["segments"] and not v["segments"]["BTTS:log_loss"]
    assert cf.league_verdict(_pairs(0, 0.03), _refits(17), gate, 2.797)["failed"] == [
        "no warm match"
    ]


def test_the_look_trims_targets_and_the_redo_replaces_its_refits() -> None:
    a0, a1 = datetime(2026, 12, 21, tzinfo=UTC), datetime(2026, 12, 28, tzinfo=UTC)
    base = pl.DataFrame({
        "match_id": [1, 2, 3], "as_of": [a0, a1, a1],
        "kickoff": [a0 + timedelta(days=1), a1 + timedelta(hours=20), a1 + timedelta(days=2)],
        "refit_rhat_max": [1.0, 1.05, 1.05],
    })  # fmt: skip
    t = cf.trim(base, datetime(2026, 12, 29, tzinfo=UTC))
    assert t["match_id"].to_list() == [1, 2]
    new = t.filter(pl.col("as_of") == a1).with_columns(refit_rhat_max=pl.lit(1.0))
    m = cf.merge_redo(t, new, {"2026-12-28"}, "x")
    assert m.sort("match_id")["redone"].to_list() == [False, True]
    with pytest.raises(SystemExit, match="other targets"):
        cf.merge_redo(t, new.with_columns(match_id=pl.lit(9)), {"2026-12-28"}, "x")


def test_the_summary_carries_metrics_only() -> None:
    gate = cf.load_gate()
    v = cf.league_verdict(_pairs(140, 0.03), _refits(17), gate, 2.797)
    res = {"look": "look1", "interval": 0.9948, "final_by": "2026-12-29T00:00:00+00:00",
           "passed": [203], "leagues": {"203": v, "218": {"n": 0}}}  # fmt: skip
    out = "\n".join(cf.lines(res))
    assert "| 203 | 140 |" in out and "pass" in out and "no warm match" in out
    assert "match_id" not in out
