"""Wave D second half's retest (D120, D108 choice 2 (a)): the gate is the holdout's checks on the
ten rejected tiers, fixed before any shadow forecast; counts at any time; scores once after
the window's end under the `p6e_retest` opening. The shadow writer comes with the serving step;
here an empty store stands in for it."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from adatta.adapters.storage import LocalStore, try_get
from adatta.eval import harness, p6b, p6e, p6e_retest
from adatta.eval import holdout as ho
from adatta.sim import p6e_serve


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _played() -> pl.DataFrame:
    return pl.DataFrame(schema={"match_id": pl.Int64, "kickoff": pl.Datetime("us", "UTC"),
                                "hg": pl.Int64, "ag": pl.Int64})  # fmt: skip


def test_the_retest_gate_is_the_holdouts_on_the_ten_rejected() -> None:
    g, h = p6e_serve.retest_gate(), p6e.load_gate()
    verdict = json.loads(Path(p6e_serve.VERDICT).read_text())
    assert sorted(int(t) for t in g["tiers"]) == sorted(int(x) for x in verdict["rejected"])
    assert sorted(g["tiers"]) == [98, 188, 292, 296, 305, 323, 340, 355, 390, 570]
    assert {int(t): v for t, v in g["tiers"].items()} == {t: h["tiers"][t] for t in g["tiers"]}
    assert sorted(g["leagues"]) == sorted(lg for gs in g["tiers"].values() for lg in gs)
    same = ("model", "comparator", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse", "decision")  # fmt: skip
    assert all(g[k] == h[k] for k in same)
    assert g["end"] == h["retest_end"] and g["opening"] in ho.MARKERS
    assert g["opening"] != h["opening"]
    start = _t(g["start"])
    assert start.weekday() == 0 and start >= _t(
        "2027-01-25T00:00:00Z"
    )  # after the first half's start


def test_every_retested_tier_has_its_bundle() -> None:
    gate, conf = p6e_serve.retest_gate(), p6e.load_config()
    names = p6e_retest.bundles(gate, conf)
    assert len(names) == 10 and "japan" in names and "australia" in names
    assert sorted(lg for b in names for lg in conf.targets_of(b)) == sorted(gate["leagues"])


def test_status_gives_counts_and_no_score(tmp_path: Path) -> None:
    gate = p6e_serve.retest_gate()
    store = LocalStore(tmp_path / "store")
    s = p6e_retest.status(_t(gate["start"]) + timedelta(days=30), store, _played())
    assert s["files"] == 0 and set(s["tiers"]) == {str(t) for t in gate["tiers"]}
    assert try_get(store, ho._marker(gate["opening"])) is None  # nothing opened


def test_the_reading_waits_for_the_end_and_is_made_once(tmp_path: Path) -> None:
    gate = p6e_serve.retest_gate()
    store = LocalStore(tmp_path / "store")
    end = _t(gate["end"])
    with pytest.raises(SystemExit):
        p6e_retest.read("r1", tmp_path / "early", end - timedelta(seconds=1), store, _played())
    assert try_get(store, ho._marker(gate["opening"])) is None  # refused before any claim
    store.put(ho.MARKER, b'{"run_id": "1b"}')  # D30: the 1b opening was made long ago
    res = p6e_retest.read("r1", tmp_path / "r1", end, store, _played())
    assert res["passed"] == [] and sorted(res["rejected"]) == sorted(gate["leagues"])
    marker = json.loads(store.get(ho._marker("p6e_retest")))
    assert marker["run_id"] == "r1" and marker["model"] == p6e.MODEL_NAME
    with pytest.raises(harness.HoldoutLocked):
        p6e_retest.read("r2", tmp_path / "r2", end, store, _played())


def test_each_tier_is_judged_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[int]] = []

    def judge(g: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
        seen.append(set(g["league_id"].to_list()))
        return {"pass": False, "n": g.height, "markets": {}, "checks": []}

    monkeypatch.setattr(p6b, "league_verdict", judge)
    rows = pl.DataFrame({"league_id": [98, 98, 188], "cold_start": [False] * 3,
                         "model": ["dixon_coles"] * 3})  # fmt: skip
    gate = {**p6e_serve.retest_gate(), "tiers": {98: [98], 188: [188], 292: [292]}}
    res = p6e_retest.judge(rows, gate)
    assert seen == [{98}, {188}] and res["verdicts"][292]["n"] == 0
    assert res["rejected"] == [98, 188, 292]
