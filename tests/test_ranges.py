"""D153: ranges beside the Phase 1a numbers (adatta.model.ranges) and the check of their width
(adatta.eval.ranges). Synthetic data only."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.adapters.storage import LocalStore
from adatta.eval import harness
from adatta.eval import ranges as ev
from adatta.model import c2_live, laplace, ranges
from adatta.model import dixon_coles as dc

GATE = ev.load_gate()
ITEM = ev.League("c2", "eight", "portugal", C2L[0])


def _fit(scale: float = 1.0) -> tuple[pl.DataFrame, harness.EvalConfig, datetime, Any, Any]:
    df, cfg = c2_matches(), config().model_copy(update={"max_goals": 12})
    as_of = harness.refit_plan(df, cfg, [2019], 7)[10][0]
    fit = c2_live.fit_as_of(df, C2L, cfg, as_of, "portugal")
    return df, cfg, as_of, fit, ranges.spread(df, C2L, cfg, as_of, "portugal", fit, scale)


def test_the_centre_is_the_served_number_and_its_range_holds_it() -> None:
    df, cfg, as_of, fit, sp = _fit()
    assert sp is not None
    h, a = (int(t) for t in fit.team_ids[:2])
    m, _ = fit.matrix(h, a, C2L[0], 12)
    served = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
    centre = ranges.Spread(fit, laplace.pack(fit.params)[None, :])
    assert np.allclose(centre.chances(h, a, C2L[0], 12)[0], served, atol=1e-9)
    lo, hi = sp.interval(h, a, C2L[0], served, 12)
    assert (lo < served).all() and (served < hi).all()
    far = np.array([0.99, 0.005, 0.005])  # a number outside its range widens it
    assert sp.interval(h, a, C2L[0], far, 12)[1][0] == 0.99
    again = ranges.spread(df, C2L, cfg, as_of, "portugal", fit, 1.0)
    assert again is not None and np.array_equal(sp.xs, again.xs)


def test_a_wider_scale_gives_a_wider_range() -> None:
    fit, one = _fit()[3:]
    four = _fit(4.0)[4]
    dev = np.std(one.xs, axis=0) > 0
    assert np.allclose((four.xs - four.xs.mean(0))[:, :-1], 2 * (one.xs - one.xs.mean(0))[:, :-1])
    assert dev.all() and fit.n_train > 0


def test_what_the_refit_did_not_estimate_is_held_and_a_bad_fit_has_no_range() -> None:
    df, cfg, as_of, fit, _ = _fit()
    d = laplace.training(df, C2L, cfg, as_of)
    x, lay = laplace.pack(fit.params), dc._layout(d.n_teams, d.n_leagues)
    rng = np.random.default_rng(0)
    held = ranges.draws(x, d, rng, 1.0, 50, no_home=[0])
    assert (
        held is not None
        and (held[:, lay["home_league"].start] == x[lay["home_league"].start]).all()
    )
    alone = replace(d, league=np.zeros_like(d.league))  # the second tier has no match
    free = ranges.estimated(alone)
    assert not free[lay["mu_league"]].any() and list(free[lay["home_league"]]) == [True, False]
    assert ranges.draws(x, alone, rng, 1.0, 50) is not None  # not lost to the empty league
    flat = replace(d, weight=np.zeros_like(d.weight), ridge=0.0)
    assert ranges.draws(x, flat, rng, 1.0, 50) is None


def test_windows_take_each_match_once_and_end_when_the_sides_have_played() -> None:
    rows = c2_matches().filter((pl.col("league_id") == C2L[0]) & (pl.col("season") == 2019))
    got = ev.windows(rows, 8)
    ids = [m for _, w in got for m in w["match_id"]]
    assert len(got) >= 2 and len(ids) == len(set(ids))
    for start, w in got:
        assert start.weekday() == 0 and start <= w["kickoff"].min()  # type: ignore[operator]
        played = pl.concat([w["home"], w["away"]]).value_counts()["count"]
        assert np.mean(played.to_numpy() >= 8) >= ev.DONE_SHARE
    assert ev.windows(rows.head(10), 8) == []


def _runs(error: float, luck: float, drawn: float, n: int = 6000, seed: int = 1) -> float:
    """r for sides whose strength is off by sd `error`, with match luck of sd `luck` and draws
    of sd `drawn`."""
    rng = np.random.default_rng(seed)
    seen = said = 0.0
    for off in rng.normal(0, error, n):
        x = np.repeat(rng.normal(0, drawn, (40, 1)), 8, axis=1)
        miss = np.asarray(off + rng.normal(0, luck, 8), dtype=np.float64)
        ((_, s, d),) = ev.side_runs(
            np.zeros(8), np.arange(1.0, 9.0), miss, x, np.ones(8, bool), 8, 4
        )
        seen, said = seen + s, said + d
    return seen / said


def test_r_finds_the_width_whatever_the_luck_within_a_match() -> None:
    assert _runs(0.3, 1.6, 0.3) == pytest.approx(1.0, abs=0.2)
    assert _runs(0.3, 2.4, 0.3) == pytest.approx(1.0, abs=0.35)  # far more luck: no bias
    assert _runs(0.6, 1.6, 0.3) == pytest.approx(4.0, abs=0.4)
    assert _runs(0.0, 1.6, 0.3) == pytest.approx(0.0, abs=0.2)


def test_a_run_needs_enough_usable_matches_and_sees_both_venues() -> None:
    home, away = np.array([1, 2, 1, 4]), np.array([2, 1, 3, 1])
    miss, x = np.array([1.0, -1.0, 1.0, -1.0]), np.zeros((3, 4))
    got = ev.side_runs(home, away, miss, x, np.ones(4, bool), 8, 4)
    assert got == [(4, 12.0, 0.0)]  # side 1 did one better every time: 4^2 - 4
    assert ev.side_runs(home, away, miss, x, np.array([True, True, True, False]), 8, 4) == []


def test_runs_come_from_each_windows_own_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    df, cfg = c2_matches(), config()
    conf = SimpleNamespace(bundles={"portugal": C2L}, no_home=())
    monkeypatch.setattr(ev, "scope", lambda f, b: (conf, C2L, cfg))
    runs, note = ev.runs_of(ITEM, lambda d: d.filter(pl.col("season") == 2019), 1.0, GATE, df)
    first = df.filter((pl.col("season") == 2019) & (pl.col("league_id") == C2L[0]))["kickoff"]
    assert note["refits"] >= 2 and note["no range"] == 0
    assert runs.height >= 15 and (runs["as_of"] >= harness.week_start(first.to_list()[0])).all()
    assert (runs["drawn"] > 0).all() and set(runs["group"]) == {"eight"}
    # a score after every window's refit moves what was seen, never the draws
    moved, _ = ev.runs_of(ITEM, lambda d: d.filter(pl.col("season") == 2019), 1.0, GATE,
                          df.with_columns(hg=pl.when(pl.col("kickoff") >= runs["as_of"].max())
                                          .then(5).otherwise("hg")))  # fmt: skip
    assert moved["drawn"].to_list() == runs["drawn"].to_list()
    assert moved["seen"].to_list() != runs["seen"].to_list()


def _sample(r: float, group: str, league: int, n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(league)
    return pl.DataFrame({
        "family": "c2", "group": group, "league": league, "season": [2022, 2023] * (n // 2),
        "as_of": datetime(2022, 8, 1, tzinfo=UTC), "n": 8,
        "seen": r * 5.0 + rng.normal(0, 5, n), "drawn": 5.0,
    }, schema=ev.RUN_SCHEMA)  # fmt: skip


def test_the_checks() -> None:
    names = sorted(set(GATE["groups"].values()))
    right = pl.concat([_sample(1.0, g, 10 * i + j) for i, g in enumerate(names) for j in range(4)])
    v = ev.judge(right, GATE)
    assert v["pooled_ok"] and not v["failed_groups"]
    off = right.with_columns(seen=pl.when(pl.col("group") == "women").then(pl.col("seen") * 3)
                             .otherwise("seen"))  # fmt: skip
    assert ev.judge(off, GATE)["failed_groups"] == ["women"]
    assert not ev.judge(right.with_columns(pl.col("seen") * 1.6), GATE)["pooled_ok"]
    gone = ev.judge(right.filter(pl.col("group") != "youth"), GATE)
    assert gone["failed_groups"] == ["youth"]  # nothing checked is not a pass
    assert not ev.pooled_ok({"r": 1.2, "lo": 1.05, "hi": 1.35}, GATE["pooled"])


def test_coverage_finds_the_drift_that_needs_the_width(monkeypatch: pytest.MonkeyPatch) -> None:
    def imagined(task: tuple[Any, ...]) -> dict[str, float]:
        drift, scale = task[2], task[3]
        need = 0.5 + 30 * drift**2  # what full-width draws would need
        return {"seen": need, "drawn": scale, "held": min(1.0, 0.9 * scale / need), "n": 90}

    monkeypatch.setattr(ev, "imagined", imagined)
    got = ev.coverage(GATE, 1.7)
    assert got["drift"] == pytest.approx(0.2, abs=1e-9) and got["held"] == pytest.approx(0.9)
    assert got["ok"] and not ev.coverage(GATE, 9.0)["ok"]  # wider than any drift tried


def test_made_up_scores_run_through_the_real_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from adatta.model import backtest as bt

    df, cfg = c2_matches(), config()
    monkeypatch.setattr(ev, "scope", lambda f, b: (None, C2L, cfg))
    monkeypatch.setattr(bt, "_load", lambda _: df)
    g = {**GATE, "coverage_as_of": "2020-02-03", "coverage_repeats": 3}
    still = ev.imagined(("c2", "portugal", 0.0, 1.0, g))
    adrift = ev.imagined(("c2", "portugal", 0.4, 1.0, g))
    assert still["held"] > 0.9 > adrift["held"] and still["n"] == 3 * 3 * 10
    assert adrift["seen"] / adrift["drawn"] > still["seen"] / still["drawn"]


def test_the_holdout_is_never_a_target() -> None:
    held = harness.load_config().holdout_seasons
    with pytest.raises(harness.HoldoutLocked):
        ev._task((ITEM, held, 1.0, GATE))


def test_a_gate_that_uses_a_season_twice_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "g.yml"
    text = Path(ev.GATE_FILE).read_text()
    for bad in ("[2021, 2022]", "[2023, 2024]"):
        p.write_text(text.replace("check_seasons: [2022, 2023]", f"check_seasons: {bad}"))
        with pytest.raises(ValueError, match="each dev season once"):
            ev.load_gate(str(p))


def test_read_once_never_on_a_monday_and_live_after_its_date(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # fmt: skip
    from adatta.adapters import storage

    store, now = LocalStore(tmp_path), [datetime(2026, 12, 28, tzinfo=UTC)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return now[0]

    monkeypatch.setattr(storage, "make_store", lambda _: store)
    monkeypatch.setattr(ev, "datetime", Clock)
    with pytest.raises(SystemExit, match="Monday"):
        ev.main(["dev"])
    now[0] += timedelta(days=1)
    with pytest.raises(SystemExit, match="from 2027-07-08"):
        ev.main(["live"])
    now[0] = datetime(2027, 7, 8, tzinfo=UTC)
    with pytest.raises(SystemExit, match="follows a dev pass"):
        ev.main(["live"])
    store.put("ranges/dev.json", json.dumps({"pass": False}).encode())
    with pytest.raises(SystemExit, match="follows a dev pass"):
        ev.main(["live"])
    with pytest.raises(SystemExit, match="read once"):
        ev.main(["dev"])
