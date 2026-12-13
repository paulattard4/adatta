"""Phase 6 wave B's retest reading (D108 choice 2 (a)): counts at any time, scores once after
the window's end under the `p6b_retest` opening. Synthetic data only."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_c2 import C2L, config
from test_p6b_live import _conf, _frame

from adatta.adapters.storage import LocalStore, try_get
from adatta.eval import harness, p6a, p6b, p6b_retest
from adatta.eval import holdout as ho
from adatta.model import c2_live
from adatta.sim import p6a_serve, p6b_serve, serve


def _fixtures(df: pl.DataFrame) -> list[serve.Fixture]:
    keep = df.filter(pl.col("target")).iter_rows(named=True)
    return [serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"],
                          r["season"]) for r in keep]  # fmt: skip


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
           ) -> tuple[dict[str, Any], LocalStore, pl.DataFrame, list[datetime]]:  # fmt: skip
    """A shadow file of bundle "x" for each Monday of the season in a local store; the window
    covers all but the last, so that one is stored after it ends."""
    conf = _conf([])
    df, cfg = _frame(conf), config().model_copy(update={"max_goals": 20})
    weeks = [w for w, *_ in harness.refit_plan(df, cfg, [2019], 7)]
    gate = {**p6b_serve.retest_gate(), "leagues": [C2L[0]], "start": weeks[0].isoformat(),
            "end": (weeks[-2] + timedelta(days=7)).isoformat()}  # fmt: skip
    monkeypatch.setattr(p6b_serve, "retest_gate", lambda: gate)
    monkeypatch.setattr(p6b, "load_config", lambda: conf)
    store = LocalStore(tmp_path / "store")
    for w in weeks:
        fit = c2_live.fit_as_of(df, C2L, cfg, w, "x")
        now = w - timedelta(seconds=1)
        rows = p6a_serve.shadow_forecasts(fit, _fixtures(df), df, cfg, [C2L[0]], now)
        pay = {"decision": "D108", "bundle": "x", "as_of": w.isoformat(),
               "written_at": now.isoformat(), "forecasts": rows}  # fmt: skip
        store.put(p6b_serve.shadow_key("x", w), json.dumps(pay).encode())
    return gate, store, df.select("match_id", "kickoff", "hg", "ag"), weeks


def test_the_files_read_are_the_windows_mondays(monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:  # fmt: skip
    gate, store, _, weeks = _setup(monkeypatch, tmp_path)
    assert p6b_retest.bundles(gate, p6b.load_config()) == ["x"]
    got = p6b_retest.payloads(gate, p6b.load_config(), store, weeks[-1] + timedelta(days=30))
    assert [p["as_of"] for p in got] == [w.isoformat() for w in weeks[:-1]]
    assert p6b_retest.payloads(gate, p6b.load_config(), store, weeks[1]) == got[:1]


def test_status_gives_counts_and_no_score(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, weeks = _setup(monkeypatch, tmp_path)
    s = p6b_retest.status(weeks[1] + timedelta(days=1), store, played)
    one = s["leagues"][str(C2L[0])]
    assert s["files"] == 2 and one["forecasts_stored"] >= one["played"] >= one["warm"] > 0
    assert set(one) == {"forecasts_stored", "played", "warm"}
    assert try_get(store, ho._marker(gate["opening"])) is None  # nothing opened


def test_the_reading_waits_for_the_end_and_is_made_once(monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, _ = _setup(monkeypatch, tmp_path)
    end = datetime.fromisoformat(gate["end"])
    with pytest.raises(SystemExit):
        p6b_retest.read("r1", tmp_path / "early", end - timedelta(seconds=1), store, played)
    assert try_get(store, ho._marker(gate["opening"])) is None  # refused before any claim
    store.put(ho.MARKER, b'{"run_id": "1b"}')  # D30: the 1b opening was made long ago
    res = p6b_retest.read("r1", tmp_path / "r1", end, store, played)
    v = res["verdicts"][C2L[0]]
    assert sorted(res["passed"] + res["rejected"]) == [C2L[0]]
    assert v["n"] == res["counts"]["leagues"][str(C2L[0])]["warm"] > 0
    assert {c["check"] for c in v["checks"]} >= {"1 1X2:log_loss", "1 1X2:rps"}
    assert set(v["markets"]) == {"OU2.5:log_loss", "BTTS:log_loss"}
    assert v["markets_served"] == ([] if not v["pass"] else
                                   [m for m, x in v["markets"].items() if x["served"]])  # fmt: skip
    assert (tmp_path / "r1" / "verdict.json").exists()
    marker = json.loads(store.get(ho._marker("p6b_retest")))
    assert marker["run_id"] == "r1" and marker["model"] == p6b.MODEL_NAME
    with pytest.raises(harness.HoldoutLocked):
        p6b_retest.read("r2", tmp_path / "r2", end, store, played)


def test_a_league_with_no_scored_match_fails(monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, weeks = _setup(monkeypatch, tmp_path)
    pay = p6b_retest.payloads(gate, p6b.load_config(), store, weeks[-1])
    rows = p6a.retest_rows(pay, played, gate)
    assert rows.height
    res = p6b_retest.judge(rows, {**gate, "leagues": [C2L[0], 99]})
    assert 99 in res["rejected"] and res["verdicts"][99]["n"] == 0
    assert res["verdicts"][99]["markets_served"] == []
    empty = p6b_retest.judge(rows.clear(), gate)
    assert empty["rejected"] == [C2L[0]] and empty["passed"] == []
