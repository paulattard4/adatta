"""D154: D110's goal level for the other Phase 1a leagues (adatta.eval.goal_level_more).
Synthetic data only."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.adapters.storage import LocalStore
from adatta.eval import goal_level as gle
from adatta.eval import goal_level_more as ev
from adatta.eval import ranges as rg
from adatta.eval.selection import HoldoutRefused
from adatta.model import c2_live
from adatta.sim import derived

ITEM = ev.Bundle("p6a", "A", "portugal", (C2L[0],))
SEASONS = (2018, 2019, 2020)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> pl.DataFrame:
    from adatta.model import backtest as bt

    df, cfg = c2_matches(SEASONS), config()
    conf = SimpleNamespace(bundles={"portugal": C2L}, no_home=())
    monkeypatch.setattr(rg, "scope", lambda f, b: (conf, list(C2L), cfg))
    monkeypatch.setattr(bt, "_load", lambda _: df)
    return df


def test_each_refit_is_the_served_fit_on_the_served_leagues_warm_matches(world: pl.DataFrame
                                                                        ) -> None:  # fmt: skip
    cfg, n = config(), 0
    for refit, t, _ in ev.steps(ITEM, [2019]):
        n += 1
        assert set(t["league_id"]) <= {C2L[0]}  # the second tier trains, never a target
        fit = c2_live.fit_as_of(world, list(C2L), cfg, refit.as_of, "portugal")
        assert all(min(fit.n_prior(int(h)), fit.n_prior(int(a))) >= cfg.min_warmup_matches
                   for h, a in t.select("home", "away").iter_rows())  # fmt: skip
        if t.height:
            r = t.row(0, named=True)
            m = refit.matrices(gle._fixtures(t.head(1)))[0][0]
            np.testing.assert_allclose(m, fit.matrix(int(r["home"]), int(r["away"]), C2L[0],
                                                     cfg.max_goals)[0])  # fmt: skip
    assert n >= 20


def test_dev_runs_end_to_end_and_writes_its_choice_first(world: pl.DataFrame,
                                                          tmp_path: Path) -> None:  # fmt: skip
    gate = {**ev.load_gate(), "fit_seasons": [2019], "check_seasons": [2020],
            "leakage_refits": 5, "grid": {"days": [90, 365], "k": [300, 3000]}}  # fmt: skip
    res = ev.dev([ITEM], gate, tmp_path)
    assert set(res) == {"A"} and (tmp_path / "chosen.json").exists()
    v = res["A"]
    assert v["chosen"]["days"] in (90, 365) and v["n"] > 50
    names = [c["check"] for c in v["checks"]]
    assert names[:2] == ["1 total:crps", "1 OU2.5:log_loss"] and "2 1X2 unchanged" in names
    assert any(n.startswith("4 league") for n in names) and any(n.startswith("5 ") for n in names)
    leak = next(c for c in v["checks"] if c["check"] == "6 leakage")
    assert leak == {"check": "6 leakage", "refits": 5, "leaks": 0, "pass": True}
    assert next(c for c in v["checks"] if c["check"] == "2 1X2 unchanged")["pass"]
    assert pl.read_parquet(tmp_path / "A" / "predictions.parquet").height == v["n"]
    assert ev.lines(res)[0].startswith("A: ")


def test_bundles_groups_each_familys_served_leagues(monkeypatch: pytest.MonkeyPatch) -> None:
    from adatta.sim import c2_serve

    def fam(name: str, served: dict[int, str]) -> Any:
        return SimpleNamespace(name=name, served=lambda s: (None, served, {}))

    monkeypatch.setattr(c2_serve, "families", lambda: [
        fam("c2", {94: "portugal"}), fam("p6c", {138: "italy_3", 942: "italy_3", 943: "italy_3"}),
        fam("p6b", {106: "poland"}), fam("youth", {})])  # fmt: skip
    got = ev.bundles(None, ev.load_gate())
    assert got == [ev.Bundle("p6c", "C", "italy_3", (138, 942, 943)),
                   ev.Bundle("p6b", "B", "poland", (106,))]  # fmt: skip


def test_gate_file() -> None:
    g = ev.load_gate()
    assert g["decision"] == "D154" and g["register"] == "O49"
    assert set(g["groups"]) == {"p6a", "p6b", "p6c", "p6d", "p6e", "wclub", "youth"}
    assert "c2" not in g["groups"]  # the eight are D110's
    assert derived.served(g["market_scope"])
    d110 = gle.load_gate()
    for k in (
        "grid",
        "fit_seasons",
        "check_seasons",
        "max_rel_hi",
        "x12_tol",
        "max_league_rel",
        "league_metrics",
        "max_market_rel",
        "leakage_refits",
        "dev_interval",
    ):
        assert g[k] == d110[k], k  # D110's checks, unchanged
    assert [g["looks"][i]["interval"] for i in (1, 2)] == [0.975, 0.975]
    assert g["chosen"] == {} and g["window_from"] is None  # filled after dev, before the window


def test_refusals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from adatta.adapters import storage

    with pytest.raises(HoldoutRefused):
        next(ev.steps(ITEM, [2024], pl.DataFrame()))
    store, now = LocalStore(tmp_path), [datetime(2026, 12, 28, tzinfo=UTC)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return now[0]

    monkeypatch.setattr(storage, "make_store", lambda _: store)
    monkeypatch.setattr(ev, "datetime", Clock)
    with pytest.raises(SystemExit, match="Monday"):
        ev.main(["dev"])
    now[0] = datetime(2026, 12, 29, tzinfo=UTC)
    store.put(ev.VERDICT, json.dumps({"A": {"pass": False}}).encode())
    with pytest.raises(SystemExit, match="read once"):
        ev.main(["dev"])
    bad = tmp_path / "g.yml"
    bad.write_text(
        Path(ev.GATE_FILE)
        .read_text()
        .replace("check_seasons: [2022, 2023]", "check_seasons: [2021, 2022]")
    )
    with pytest.raises(ValueError, match="once"):
        ev.load_gate(str(bad))
