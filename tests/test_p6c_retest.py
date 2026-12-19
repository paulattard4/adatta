"""Wave C's retest (D120, D108 choice 2 (a)): the gate is the holdout's and covers the three
rejected tiers, their bundles are refitted for the shadow, forecasts are stored once per
Monday, counts at any time, and scores once after the window's end under the `p6c_retest`
opening, each tier with its groups together. Synthetic data except the gate checks."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.adapters.storage import LocalStore, try_get
from adatta.eval import harness, p6a, p6b, p6c, p6c_retest
from adatta.eval import holdout as ho
from adatta.model import c2_live, p6c_live
from adatta.sim import p6a_serve, p6c_serve, serve


def _conf() -> p6c.P6cConfig:
    return p6c.P6cConfig(second_tier_available="07-01", second_tier_by_league={},
                         bundles={"x": C2L}, rounds={}, targets={}, no_home=[])  # fmt: skip


def _frame(conf: p6c.P6cConfig) -> pl.DataFrame:
    return p6a.annotate(c2_matches().drop("target", "available_at"), "x", conf, 3.0)


def test_the_retest_gate_is_the_holdouts_on_the_three_rejected() -> None:
    g, h = p6c_serve.retest_gate(), p6c.load_gate()
    verdict = json.loads(Path(p6c_serve.VERDICT).read_text())
    assert sorted(int(t) for t in g["tiers"]) == sorted(int(x) for x in verdict["rejected"])
    assert sorted(g["tiers"]) == [63, 80, 435]
    assert {int(t): v for t, v in g["tiers"].items()} == {
        t: h["tiers"][t] for t in (63, 80, 435)
    }  # the holdout's groups
    assert sorted(g["leagues"]) == sorted(lg for gs in g["tiers"].values() for lg in gs)
    same = ("model", "comparator", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse")  # fmt: skip
    assert all(g[k] == h[k] for k in same)
    assert g["end"] == h["retest_end"] and g["opening"] in ho.MARKERS
    assert datetime.fromisoformat(g["start"].replace("Z", "+00:00")).weekday() == 0
    assert g["opening"] != h["opening"]


def test_the_retested_bundles_are_refitted_but_not_served(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    conf = p6c.load_config()
    s: Any = None
    monkeypatch.setattr(p6c_live, "champions", lambda _s: {138: 1, 942: 1, 943: 1})
    assert p6c_live.served_bundles(s, conf) == ["italy_3"]
    assert p6c_live.refit_bundles(s, conf) == ["france_3", "germany_3", "italy_3", "spain_3"]


def _fixtures(df: pl.DataFrame) -> list[serve.Fixture]:
    keep = df.filter(pl.col("target")).iter_rows(named=True)
    return [serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"],
                          r["season"]) for r in keep]  # fmt: skip


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
           ) -> tuple[dict[str, Any], LocalStore, pl.DataFrame, list[datetime]]:  # fmt: skip
    """A shadow file of bundle "x" for each Monday of the season in a local store; the window
    covers all but the last."""
    conf = _conf()
    df, cfg = _frame(conf), config()
    weeks = [w for w, *_ in harness.refit_plan(df, cfg, [2019], 7)]
    gate = {**p6c_serve.retest_gate(), "leagues": [C2L[0]], "tiers": {C2L[0]: [C2L[0]]},
            "start": weeks[0].isoformat(),
            "end": (weeks[-2] + timedelta(days=7)).isoformat()}  # fmt: skip
    monkeypatch.setattr(p6c_serve, "retest_gate", lambda: gate)
    monkeypatch.setattr(p6c, "load_config", lambda: conf)
    store = LocalStore(tmp_path / "store")
    for w in weeks:
        fit = c2_live.fit_as_of(df, C2L, cfg, w, "x")
        now = w - timedelta(seconds=1)
        rows = p6a_serve.shadow_forecasts(fit, _fixtures(df), df, cfg, [C2L[0]], now)
        pay = {"decision": "D120", "bundle": "x", "as_of": w.isoformat(),
               "written_at": now.isoformat(), "forecasts": rows}  # fmt: skip
        store.put(p6c_serve.shadow_key("x", w), json.dumps(pay).encode())
    return gate, store, df.select("match_id", "kickoff", "hg", "ag"), weeks


def test_the_shadow_is_stored_once_per_monday_inside_the_window(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # fmt: skip
    from adatta.sim import c2_serve

    conf = _conf()
    df, cfg = _frame(conf), config()
    week = harness.refit_plan(df, cfg, [2019], 7)[1][0]
    gate = {**p6c_serve.retest_gate(), "leagues": [C2L[0]], "start": week.isoformat()}
    monkeypatch.setattr(p6c_serve, "retest_gate", lambda: gate)
    monkeypatch.setattr(p6c_live, "scoring_config", lambda b, c=None: cfg)
    fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
    monkeypatch.setattr(c2_live, "load", lambda store, run: fit)
    monkeypatch.setattr(c2_serve, "upcoming", lambda s, lg, a, c: (_fixtures(df), []))
    store = LocalStore(tmp_path / "store")
    run: Any = SimpleNamespace(status="ok", as_of=week, model_run_id=1, config_hash="h")
    n = p6c_serve.shadow(None, store, conf, "x", run, df, now=week)  # type: ignore[arg-type]
    assert n is not None and n > 0
    assert json.loads(store.get(p6c_serve.shadow_key("x", week)))["leagues"] == [C2L[0]]
    assert p6c_serve.shadow(None, store, conf, "x", run, df, now=week) is None  # type: ignore[arg-type]
    early: Any = SimpleNamespace(status="ok", as_of=week - timedelta(days=7), model_run_id=2,
                                 config_hash="h")  # fmt: skip
    assert p6c_serve.shadow(None, store, conf, "x", early, df) is None  # type: ignore[arg-type]


def test_status_gives_counts_and_no_score(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, weeks = _setup(monkeypatch, tmp_path)
    s = p6c_retest.status(weeks[1] + timedelta(days=1), store, played)
    one = s["tiers"][str(C2L[0])]
    assert s["files"] == 2 and one["forecasts_stored"] >= one["played"] >= one["warm"] > 0
    assert try_get(store, ho._marker(gate["opening"])) is None  # nothing opened


def test_the_reading_waits_for_the_end_and_is_made_once(monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, _ = _setup(monkeypatch, tmp_path)
    end = datetime.fromisoformat(gate["end"])
    with pytest.raises(SystemExit):
        p6c_retest.read("r1", tmp_path / "early", end - timedelta(seconds=1), store, played)
    assert try_get(store, ho._marker(gate["opening"])) is None  # refused before any claim
    store.put(ho.MARKER, b'{"run_id": "1b"}')  # D30: the 1b opening was made long ago
    res = p6c_retest.read("r1", tmp_path / "r1", end, store, played)
    v = res["verdicts"][C2L[0]]
    assert v["n"] == res["counts"]["tiers"][str(C2L[0])]["warm"] > 0
    marker = json.loads(store.get(ho._marker("p6c_retest")))
    assert marker["run_id"] == "r1" and marker["model"] == p6c.MODEL_NAME
    with pytest.raises(harness.HoldoutLocked):
        p6c_retest.read("r2", tmp_path / "r2", end, store, played)


def test_a_tier_is_judged_on_its_groups_together(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[int]] = []

    def judge(g: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
        seen.append(set(g["league_id"].to_list()))
        return {"pass": False, "n": g.height, "markets": {}, "checks": []}

    monkeypatch.setattr(p6b, "league_verdict", judge)
    rows = pl.DataFrame({"league_id": [435, 436, 80, 63], "cold_start": [False] * 4,
                         "model": ["dixon_coles"] * 4})  # fmt: skip
    gate = {**p6c_serve.retest_gate(), "tiers": {435: [435, 436], 80: [80], 99: [99]}}
    res = p6c_retest.judge(rows, gate)
    assert seen == [{435, 436}, {80}] and res["verdicts"][99]["n"] == 0
    assert res["rejected"] == [80, 99, 435]
