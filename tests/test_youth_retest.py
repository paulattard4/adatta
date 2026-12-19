"""Youth club leagues' retest (D121, as D108 choice 2 (a)): the gate is the holdout's checks on
the five rejected leagues, fixed before any shadow forecast; counts at any time; scores once
after the window's end under the `youth_club_retest` opening. The shadow writer comes with
the serving step; here an empty store stands in for it."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from adatta.adapters.storage import LocalStore, try_get
from adatta.eval import harness, youth, youth_retest
from adatta.eval import holdout as ho
from adatta.sim import youth_serve

VERDICT = "reports/youth/holdout/local-youth-20261219/verdict.json"


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _played() -> pl.DataFrame:
    return pl.DataFrame(schema={"match_id": pl.Int64, "kickoff": pl.Datetime("us", "UTC"),
                                "hg": pl.Int64, "ag": pl.Int64})  # fmt: skip


def test_the_retest_gate_is_the_holdouts_on_the_five_rejected() -> None:
    g, h = youth_serve.retest_gate(), youth.load_gate()
    verdict = json.loads(Path(VERDICT).read_text())
    assert sorted(g["leagues"]) == sorted(int(x) for x in verdict["rejected"])
    assert sorted(g["leagues"]) == [488, 675, 695, 696, 740]
    same = ("model", "comparator", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse", "decision")  # fmt: skip
    assert all(g[k] == h[k] for k in same)
    assert g["end"] == h["retest_end"] and g["opening"] in ho.MARKERS
    assert g["opening"] != h["opening"]
    start = _t(g["start"])
    assert start.weekday() == 0 and start > _t("2026-12-26T00:00:00Z")  # after the quota week


def test_every_retested_league_has_its_bundle() -> None:
    gate, conf = youth_serve.retest_gate(), youth.load_config()
    names = youth_retest.bundles(gate, conf)
    assert sorted(lg for b in names for lg in conf.bundles[b]) == sorted(gate["leagues"])


def test_status_gives_counts_and_no_score(tmp_path: Path) -> None:
    gate = youth_serve.retest_gate()
    store = LocalStore(tmp_path / "store")
    s = youth_retest.status(_t(gate["start"]) + timedelta(days=30), store, _played())
    assert s["files"] == 0 and set(s["leagues"]) == {str(lg) for lg in gate["leagues"]}
    assert try_get(store, ho._marker(gate["opening"])) is None  # nothing opened


def test_the_reading_waits_for_the_end_and_is_made_once(tmp_path: Path) -> None:
    gate = youth_serve.retest_gate()
    store = LocalStore(tmp_path / "store")
    end = _t(gate["end"])
    with pytest.raises(SystemExit):
        youth_retest.read("r1", tmp_path / "early", end - timedelta(seconds=1), store, _played())
    assert try_get(store, ho._marker(gate["opening"])) is None  # refused before any claim
    store.put(ho.MARKER, b'{"run_id": "1b"}')  # D30: the 1b opening was made long ago
    res = youth_retest.read("r1", tmp_path / "r1", end, store, _played())
    assert res["passed"] == [] and sorted(res["rejected"]) == sorted(gate["leagues"])
    assert all(v["checks"][0]["check"] == "no scored match" for v in res["verdicts"].values())
    marker = json.loads(store.get(ho._marker("youth_club_retest")))
    assert marker["run_id"] == "r1" and marker["model"] == youth.MODEL_NAME
    with pytest.raises(harness.HoldoutLocked):
        youth_retest.read("r2", tmp_path / "r2", end, store, _played())
