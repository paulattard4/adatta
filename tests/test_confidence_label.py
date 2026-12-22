"""D156: the headline confidence label and its backtest (adatta.eval.confidence_label).
Synthetic data only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from adatta.adapters.storage import LocalStore
from adatta.eval import confidence_label as ev
from adatta.eval.selection import DEV, HoldoutRefused
from adatta.sim import serve

GATE = {**ev.load_gate(), "n_sims": 200}
T0 = datetime(2021, 8, 2, tzinfo=UTC)


def test_the_label_is_the_weakest_component_and_names_it() -> None:
    assert ev.label({"history": "ok", "capability": "ok", "freshness": "ok"}) == ("Standard", [])
    assert ev.label({"history": "limited", "capability": "ok", "freshness": "ok"}) == (
        "Reduced",
        ["history"],
    )
    assert ev.label({"history": "limited", "capability": "limited", "freshness": "stale"}) == (
        "Limited",
        ["freshness"],
    )
    assert ev.label({"history": "missing", "freshness": "stale"}) == (
        "Limited",
        ["freshness", "history"],
    )


def frame(n: int, seed: int = 0, overconfident: float = 0.0, thin: float = 0.3,
          xg: bool | None = None) -> pl.DataFrame:  # fmt: skip
    """n forecasts; outcomes drawn from the true chances. The thin-history share's forecasts
    are sharpened by `overconfident` away from the truth (a forecast too sure of itself)."""
    rng = np.random.default_rng(seed)
    true = rng.dirichlet([4.5, 2.6, 3.0], n)
    is_thin = rng.random(n) < thin
    logit = np.log(true)
    sharp = np.exp(logit * (1 + overconfident * is_thin)[:, None])
    p = sharp / sharp.sum(axis=1, keepdims=True)
    y = (rng.random(n)[:, None] > true.cumsum(axis=1)).sum(axis=1)
    hg, ag = (
        np.where(y == 0, 2, np.where(y == 1, 1, 0)),
        np.where(y == 2, 2, np.where(y == 1, 1, 0)),
    )
    kick = [T0 + timedelta(days=int(d), hours=15) for d in rng.integers(0, 300, n)]
    df = pl.DataFrame({
        "match_id": np.arange(n), "league_id": 39, "season": 2021, "kickoff": kick,
        "as_of": [k - timedelta(days=3) for k in kick], "hg": hg, "ag": ag,
        "n_prior_home": np.where(is_thin, 4, 40), "n_prior_away": 40,
        "p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2],
    })  # fmt: skip
    if xg is not None:
        df = df.with_columns(n_xg_league=pl.lit(100 if xg else 0))
    return df


def test_statuses_follow_the_checklist_rules() -> None:
    df = frame(10).with_columns(n_prior_home=pl.Series([0, 9, 10] + [30] * 7))
    ten = pl.col("kickoff") - timedelta(days=10)
    df = df.with_columns(as_of=pl.when(pl.col("match_id") == 3).then(ten).otherwise("as_of"))
    s = ev.statuses(df, GATE["stale_days"])
    assert s["history"].to_list()[:4] == ["limited", "limited", "ok", "ok"]
    assert s["freshness"].to_list()[2:5] == ["ok", "stale", "ok"]
    assert set(s["capability"]) == {"ok"}  # Phase 1a: results only, xG says nothing
    assert set(ev.statuses(frame(5, xg=False), 9)["capability"]) == {"limited"}
    assert set(ev.statuses(frame(5, xg=True), 9)["capability"]) == {"ok"}
    assert GATE["stale_days"] == serve.STALE_AFTER.days


def test_a_label_that_sorts_overconfidence_passes() -> None:
    v = ev.judge(frame(40000, overconfident=0.5), GATE)
    checks = {c["check"]: c for c in v["checks"]}
    assert checks["1 Standard calibrated"]["pass"] and checks["1 Standard excess reaches 0"]["pass"]
    assert checks["2 the order holds"]["pass"] and checks["2 the order holds"]["vs"] == "Reduced"
    assert checks["3 levels in use"]["dropped"] == ["Limited"] and v["pass"]
    assert v["not ok"] == {"history": v["levels"]["Reduced"]["n"], "capability": 0, "freshness": 0}


def test_a_label_that_sorts_nothing_fails() -> None:
    """No level is worse than another: check 2 passes only by chance (2.5% one-sided)."""
    passed = [ev.judge(frame(20000, seed, overconfident=0.0), GATE)["pass"] for seed in range(8)]
    assert sum(passed) == 0


def test_the_gap_keeps_what_a_date_shares() -> None:
    rng = np.random.default_rng(2)
    day = np.repeat(np.arange(60), 50)
    shock = np.repeat(rng.normal(0, 1, 60), 50)  # each date moves both levels together
    x = rng.normal(0, 0.3, 3000) + shock
    weak = np.tile(np.arange(50) < 15, 60)
    g = ev.gap(x, weak, ~weak, day, 0.95)
    apart = np.hypot(ev.clustered(x[weak], day[weak], 0.95)["se"],
                     ev.clustered(x[~weak], day[~weak], 0.95)["se"])  # fmt: skip
    assert g["se"] < apart / 3 and abs(g["diff"]) < 4 * g["se"]


def test_an_overconfident_standard_fails() -> None:
    df = frame(40000, overconfident=0.5, thin=0.0)  # no thin sides: nothing is sharpened
    sharp = df.with_columns(  # every forecast made too sure of itself
        **{c: pl.col(c) ** 1.6 for c in ("p_home", "p_draw", "p_away")}
    )
    v = ev.judge(sharp, GATE)
    checks = {c["check"]: c for c in v["checks"]}
    assert not checks["1 Standard excess reaches 0"]["pass"] and not v["pass"]


def test_clustered_interval_widens_with_shared_days() -> None:
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(50), 40)
    x = rng.normal(0, 1, 2000) + np.repeat(rng.normal(0, 1, 50), 40)
    a, b = ev.clustered(x, days, 0.95), ev.clustered(x, np.arange(2000), 0.95)
    assert a["se"] > 2 * b["se"]


def test_no_look_ahead_a_later_match_moves_no_label() -> None:
    """Every input is the forecast's own row as of its refit: changing a later match's score,
    or any later row, leaves the earlier labels as they were."""
    df = frame(200)
    first = ev.labelled(df, 9)["level"].to_list()
    later = df.with_columns(hg=pl.when(pl.col("match_id") > 100).then(9).otherwise("hg"),
                            n_prior_home=pl.when(pl.col("match_id") > 100).then(0)
                            .otherwise("n_prior_home"))  # fmt: skip
    again = ev.labelled(later, 9)["level"].to_list()
    assert again[:101] == first[:101]


def test_gate_and_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g = ev.load_gate()
    assert g["decision"] == "D156" and g["register"] == "O51" and g["seasons"] == list(DEV)
    for p in g["sources"]["phase1a"].values():
        assert Path(p).name == "predictions.parquet"
    bad = tmp_path / "g.yml"
    bad.write_text(
        Path(ev.GATE_FILE)
        .read_text()
        .replace("seasons: [2019, 2020, 2021, 2022, 2023]", "seasons: [2023, 2024]")
    )
    with pytest.raises(HoldoutRefused):
        ev.load_gate(str(bad))
    with pytest.raises(HoldoutRefused):
        ev.dev_only(frame(5).with_columns(season=pl.lit(2024)), g)


def test_read_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from adatta.adapters import storage

    store = LocalStore(tmp_path)
    monkeypatch.setattr(storage, "make_store", lambda _: store)
    store.put(ev.VERDICT, json.dumps({"five": {}}).encode())
    with pytest.raises(SystemExit, match="read once"):
        ev.main(["dev"])
