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
    # the live lines, filled 2026-12-25 from the dev check (A, D, youth passed), before the window
    assert g["chosen"] == {
        "A": {"days": 90, "k": 1000},
        "D": {"days": 90, "k": 1000},
        "youth": {"days": 365, "k": 1000},
    }
    assert g["window_from"] == "2026-12-28"
    assert datetime.fromisoformat(g["window_from"]).weekday() == 0  # a Monday
    pairs = {(w, k) for w in g["grid"]["days"] for k in g["grid"]["k"]}
    assert {(c["days"], c["k"]) for c in g["chosen"].values()} <= pairs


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


def test_live_read_refusals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from adatta.adapters import storage

    store = LocalStore(tmp_path)
    monkeypatch.setattr(storage, "make_store", lambda _: store)
    with pytest.raises(SystemExit, match="after 2027-06-15"):
        ev.read(1, "r1", tmp_path / "o", now=datetime(2027, 6, 15, 12, tzinfo=UTC))
    with pytest.raises(SystemExit, match="look 1 comes first"):
        ev.read(2, "r2", tmp_path / "o", now=datetime(2027, 12, 16, tzinfo=UTC))
    done = {"verdicts": {g: {"pass": True} for g in ("A", "D", "youth")}}
    store.put(ev.LOOK.format(1), json.dumps(done).encode())
    with pytest.raises(SystemExit, match="every group passed look 1"):
        ev.read(2, "r2", tmp_path / "o", now=datetime(2027, 12, 16, tzinfo=UTC))
    assert not (tmp_path / "o").exists()  # nothing opened, nothing written


def test_live_rows_rebuild_the_served_forecast_and_skip_the_rest(
    world: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adatta.sim import c2_serve, serve

    cfg = config()
    as_of = datetime(2020, 3, 2, tzinfo=UTC)
    fit = c2_live.fit_as_of(world, list(C2L), cfg, as_of, "portugal")
    monkeypatch.setattr(c2_live, "load", lambda store, run: fit)
    gate = {**ev.load_gate(), "window_from": "2020-03-02"}
    end = datetime(2020, 3, 30, tzinfo=UTC)
    t = world.filter(
        (pl.col("kickoff") >= as_of) & (pl.col("kickoff") < end) & (pl.col("league_id") == C2L[0])
    )
    refit = gle.from_fit(fit, cfg.max_goals)
    ids = t["match_id"].to_list()
    assert len(ids) >= 4

    def probs(mid: int, bump: float = 0.0) -> dict[Any, float]:
        m = refit.matrices(gle._fixtures(t.filter(pl.col("match_id") == mid)))[0]
        d = serve.market_draws(m)
        return {k: float(v.mean()) + bump for k, v in d.items() if k[0] == "1X2"}

    cv = {"portugal": {"model_run_id": 1}}
    blended = {"portugal": {"model_run_id": 1, c2_serve.BLEND_KEY: {str(C2L[0]): {}}}}
    served = {ids[0]: (cv, probs(ids[0])), ids[1]: (blended, probs(ids[1]))}
    served |= {i: (cv, probs(i)) for i in ids[3:]}  # ids[2]: no forecast at the milestone
    monkeypatch.setattr(gle, "served_rows", lambda s, i, m: served)
    session = SimpleNamespace(get=lambda model, rid: SimpleNamespace(model_run_id=rid))
    out = gle.Scored()
    count = ev.live_rows(session, None, ITEM, (90, 1000), gate, end, out)
    assert count["finished"] == len(ids)
    assert count["no_forecast"] == 1 and count["blended"] == 1
    assert len(out.ids) + count["cold"] == len(ids) - 2
    assert ids[1] not in out.ids and ids[2] not in out.ids
    served[ids[0]] = (cv, probs(ids[0], 1e-6))  # a stored row the refit does not give
    with pytest.raises(SystemExit, match="differs from its served rows"):
        ev.live_rows(session, None, ITEM, (90, 1000), gate, end, gle.Scored())
