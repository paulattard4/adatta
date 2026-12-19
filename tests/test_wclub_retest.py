"""Women's club leagues' retest (D119 (h)): the gate is the holdout's and covers the four
rejected leagues, their bundles are refitted for the shadow, forecasts are stored once per
Monday, counts at any time, and scores once after the window's end under the `wclub_retest`
opening. Synthetic data except the gate checks."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from test_c2 import C2L, config
from test_wclub_live import _conf, _frame

from adatta.adapters.storage import LocalStore, try_get
from adatta.eval import harness, p6a, wclub, wclub_retest
from adatta.eval import holdout as ho
from adatta.model import c2_live, wclub_live
from adatta.sim import p6a_serve, serve, wclub_serve


def test_the_retest_gate_is_the_holdouts_on_the_four_rejected() -> None:
    g, h = wclub_serve.retest_gate(), wclub.load_gate()
    verdict = json.loads(Path(wclub_serve.VERDICTS[0]).read_text())
    assert sorted(g["leagues"]) == sorted(int(x) for x in verdict["rejected"])
    assert sorted(g["leagues"]) == [190, 549, 649, 669]
    same = ("model", "comparator", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse")  # fmt: skip
    assert all(g[k] == h[k] for k in same)
    assert g["end"] == h["retest_end"] and g["opening"] in ho.MARKERS
    assert datetime.fromisoformat(g["start"].replace("Z", "+00:00")).weekday() == 0
    assert g["opening"] not in (h["opening"], "wclub_nwsl")


def test_the_retested_bundles_are_refitted_but_not_served(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    conf = wclub.load_config()
    champs: dict[int, Any] = {44: 1, 254: 1}
    s: Any = None
    monkeypatch.setattr(wclub_live, "champions", lambda _s: champs)
    assert wclub_live.served_bundles(s, conf) == ["england", "usa"]
    got = wclub_live.refit_bundles(s, conf)
    assert got == ["england", "usa", "australia", "sweden", "russia", "czech_republic"]


def _fixtures(df: pl.DataFrame) -> list[serve.Fixture]:
    keep = df.filter(pl.col("target")).iter_rows(named=True)
    return [serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"],
                          r["season"]) for r in keep]  # fmt: skip


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
           ) -> tuple[dict[str, Any], LocalStore, pl.DataFrame, list[datetime]]:  # fmt: skip
    """A shadow file of bundle "x" for each Monday of the season in a local store; the window
    covers all but the last, so that one is stored after it ends."""
    conf = _conf()
    df, cfg = _frame(conf), config().model_copy(update={"max_goals": 30})
    weeks = [w for w, *_ in harness.refit_plan(df, cfg, [2019], 7)]
    gate = {**wclub_serve.retest_gate(), "leagues": [C2L[0]], "start": weeks[0].isoformat(),
            "end": (weeks[-2] + timedelta(days=7)).isoformat()}  # fmt: skip
    monkeypatch.setattr(wclub_serve, "retest_gate", lambda: gate)
    monkeypatch.setattr(wclub, "load_config", lambda: conf)
    store = LocalStore(tmp_path / "store")
    for w in weeks:
        fit = c2_live.fit_as_of(df, C2L, cfg, w, "x")
        now = w - timedelta(seconds=1)
        rows = p6a_serve.shadow_forecasts(fit, _fixtures(df), df, cfg, [C2L[0]], now)
        pay = {"decision": "D119", "bundle": "x", "as_of": w.isoformat(),
               "written_at": now.isoformat(), "forecasts": rows}  # fmt: skip
        store.put(wclub_serve.shadow_key("x", w), json.dumps(pay).encode())
    return gate, store, df.select("match_id", "kickoff", "hg", "ag"), weeks


def test_the_shadow_is_stored_once_per_monday_inside_the_window(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # fmt: skip
    from adatta.sim import c2_serve

    conf = _conf()
    df, cfg = _frame(conf), config().model_copy(update={"max_goals": 30})
    week = harness.refit_plan(df, cfg, [2019], 7)[1][0]
    gate = {**wclub_serve.retest_gate(), "leagues": [C2L[0]], "start": week.isoformat()}
    monkeypatch.setattr(wclub_serve, "retest_gate", lambda: gate)
    monkeypatch.setattr(wclub_live, "scoring_config", lambda b, c=None: cfg)
    fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
    monkeypatch.setattr(c2_live, "load", lambda store, run: fit)
    monkeypatch.setattr(c2_serve, "upcoming", lambda s, lg, a, c: (_fixtures(df), []))
    store = LocalStore(tmp_path / "store")
    run: Any = SimpleNamespace(status="ok", as_of=week, model_run_id=1, config_hash="h")
    n = wclub_serve.shadow(None, store, conf, "x", run, df, now=week)  # type: ignore[arg-type]
    assert n is not None and n > 0
    assert json.loads(store.get(wclub_serve.shadow_key("x", week)))["leagues"] == [C2L[0]]
    assert wclub_serve.shadow(None, store, conf, "x", run, df, now=week) is None  # type: ignore[arg-type]
    early: Any = SimpleNamespace(status="ok", as_of=week - timedelta(days=7), model_run_id=2,
                                 config_hash="h")  # fmt: skip
    assert wclub_serve.shadow(None, store, conf, "x", early, df) is None  # type: ignore[arg-type]


def test_status_gives_counts_and_no_score(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, weeks = _setup(monkeypatch, tmp_path)
    s = wclub_retest.status(weeks[1] + timedelta(days=1), store, played)
    one = s["leagues"][str(C2L[0])]
    assert s["files"] == 2 and one["forecasts_stored"] >= one["played"] >= one["warm"] > 0
    assert try_get(store, ho._marker(gate["opening"])) is None  # nothing opened


def test_the_reading_waits_for_the_end_and_is_made_once(monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, _ = _setup(monkeypatch, tmp_path)
    end = datetime.fromisoformat(gate["end"])
    with pytest.raises(SystemExit):
        wclub_retest.read("r1", tmp_path / "early", end - timedelta(seconds=1), store, played)
    assert try_get(store, ho._marker(gate["opening"])) is None  # refused before any claim
    store.put(ho.MARKER, b'{"run_id": "1b"}')  # D30: the 1b opening was made long ago
    res = wclub_retest.read("r1", tmp_path / "r1", end, store, played)
    v = res["verdicts"][C2L[0]]
    assert sorted(res["passed"] + res["rejected"]) == [C2L[0]]
    assert v["n"] == res["counts"]["leagues"][str(C2L[0])]["warm"] > 0
    assert set(v["markets"]) == {"OU2.5:log_loss", "BTTS:log_loss"}
    marker = json.loads(store.get(ho._marker("wclub_retest")))
    assert marker["run_id"] == "r1" and marker["model"] == wclub.MODEL_NAME
    with pytest.raises(harness.HoldoutLocked):
        wclub_retest.read("r2", tmp_path / "r2", end, store, played)


def test_a_league_with_no_scored_match_fails(monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:  # fmt: skip
    gate, store, played, weeks = _setup(monkeypatch, tmp_path)
    pay = wclub_retest.payloads(gate, wclub.load_config(), store, weeks[-1])
    rows = p6a.retest_rows(pay, played, gate)
    res = wclub_retest.judge(rows, {**gate, "leagues": [C2L[0], 99]})
    assert 99 in res["rejected"] and res["verdicts"][99]["n"] == 0
