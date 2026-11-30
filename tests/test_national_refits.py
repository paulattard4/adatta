"""D78, the internationals half (docs/BEYOND_LEAGUES_PLAN.md "Results-triggered refits for
internationals and C2", acceptance items 1-2): D33's trigger rule on the servable sides'
fixtures, the same function in the backtest and live, no leakage, Monday refits and keys
unchanged, a future refit refused, off until switched on. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_national_serve import MONDAY, World, fake_post

from adatta.capture import jobs
from adatta.db import models
from adatta.eval import harness, phase2
from adatta.model import national as nt
from adatta.model import national_live as nl
from adatta.model import national_refits as nr

D_MON = datetime(2019, 3, 18, tzinfo=UTC)  # a dev window week: Thursday, then Sunday


def _row(i: int, k: datetime, h: int, a: int, g: tuple[int, int] = (1, 0),
         type_: str = "qualifier") -> dict[str, Any]:  # fmt: skip
    return {"match_id": i, "league_id": "5", "type": type_, "comp_conf": "UEFA", "kickoff": k,
            "monday": harness.week_start(k), "home": h, "away": a, "conf_home": "UEFA",
            "conf_away": "UEFA", "role": "home", "hg": g[0], "ag": g[1]}  # fmt: skip


def dev_frame(midweek: bool = True) -> pl.DataFrame:
    """An international window (Thursday, then Sunday: the four sides play twice) and a June
    week (Saturday, then the next Tuesday: a weekend, which Monday covers)."""
    thu, sun = D_MON + timedelta(days=3, hours=19, minutes=45), D_MON + timedelta(days=6, hours=17)
    sat = datetime(2019, 6, 8, 16, tzinfo=UTC)
    rows = [_row(1, datetime(2018, 11, 17, 19, tzinfo=UTC), 1, 2),  # warm-up history
            _row(2, sun, 1, 3), _row(3, sun, 2, 4, (0, 0), "friendly"),
            _row(4, sat, 1, 4), _row(5, sat + timedelta(days=3), 2, 3, (2, 2))]  # fmt: skip
    if midweek:
        rows += [_row(6, thu, 1, 2, (2, 1)), _row(7, thu, 3, 4, (0, 1))]
    return pl.DataFrame(rows, schema=nt.TARGET_SCHEMA).sort("kickoff", "match_id")


THU_T = D_MON + timedelta(days=3, hours=22, minutes=45)  # Thursday's last kickoff + 3 h


# ----------------------------------------------------------------------- item 1: the grid


def test_the_window_triggers_once_after_its_first_round_without_leakage() -> None:
    tg = dev_frame()
    assert nr.triggers(tg) == [THU_T]  # the June weekend triggers nothing
    plan = nr.assign(tg)
    by = dict(zip(plan["match_id"].to_list(), plan["refit"].to_list(), strict=True))
    assert by[2] == by[3] == THU_T  # Sunday's from the trigger refit
    assert by[6] == by[7] == D_MON  # Thursday's from the Monday's
    assert 1 not in by  # warm-up rows are not dev targets
    train = nt.training(tg, THU_T)
    assert set(train["match_id"].to_list()) == {1, 6, 7}  # Thursday's results, not Sunday's
    assert (train["kickoff"] + nt.LAG <= THU_T).all()
    assert nr.weeks(plan)[0] == D_MON  # the week with a trigger fit first
    parts = [nr.weeks(plan, (i, 3)) for i in range(3)]
    assert sorted(w for p in parts for w in p) == sorted(set(plan["monday"].to_list()))


def test_with_no_midweek_round_the_results_grid_is_the_weekly_grid() -> None:
    tg = dev_frame(midweek=False)
    plan = nr.assign(tg)
    assert nr.triggers(tg) == [] and (plan["refit"] == plan["monday"]).all()
    assert sorted(set(plan["monday"].to_list())) == nt.refit_times(tg, *nt.DEV)


def test_monday_cache_keys_are_unchanged_and_a_trigger_has_its_own() -> None:
    assert nt._cache_key(D_MON, 1.0, 1.0) == "national/refits/v1c/w1_s1/20190318.npz"
    assert nt._cache_key(THU_T, 1.0, 1.0).endswith("/w1_s1/20190321T224500.npz")
    assert nl.refit_key(MONDAY).endswith("/20270322T0000.npz")


def test_parts_score_both_grids_and_leave_other_matches_untouched(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    fits: list[datetime] = []

    def fake_fit(store: Any, tg: pl.DataFrame, t: datetime, fw: float,
                 *a: Any, **k: Any) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
        fits.append(t)
        diag = {"n_months": 60, "n_train": 9, "seconds": 1.0, "rhat": 1.0, "ess_bulk": 900.0,
                "divergences": 0.0, "failed": ["ppc"] if t == THU_T else []}  # fmt: skip
        return fake_post([1, 2, 3, 4], seed=7 if t == THU_T else 3), diag

    monkeypatch.setattr(nt, "cached_fit", fake_fit)
    tg = dev_frame()
    parts = [nr.run_part(None, tg, (i, 2)) for i in range(2)]  # type: ignore[arg-type]
    scored = pl.concat([p[0] for p in parts]).sort("match_id")
    diags = [d for p in parts for d in p[1]]
    assert scored["match_id"].to_list() == [2, 3, 4, 5, 6, 7]
    assert sorted(d["kind"] for d in diags) == ["monday", "monday", "monday", "trigger"]
    assert fits.count(THU_T) == 1
    wk = scored.select("wk_home", "wk_draw", "wk_away").to_numpy()
    rs = scored.select("rs_home", "rs_draw", "rs_away").to_numpy()
    hit = (scored["refit"] != scored["monday"]).to_numpy()
    assert hit.tolist() == [True, True, False, False, False, False]
    assert (wk[~hit] == rs[~hit]).all() and not np.allclose(wk[hit], rs[hit])
    np.testing.assert_allclose(rs.sum(axis=1), 1.0, atol=1e-9)
    v = nr.verdict(scored, diags)
    assert v["n_affected"] == 2 and v["unaffected_max_diff"] == 0.0
    assert v["sampler"]["trigger"]["failed"] == 0  # a reported check is not a sampler gate
    assert "match_id" not in nr.markdown(v)


def test_verdict_reads_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    n = 600
    hg, ag = rng.poisson(1.4, n), rng.poisson(1.1, n)
    base = pl.DataFrame({
        "match_id": np.arange(n), "type": ["qualifier"] * n, "hg": hg, "ag": ag,
        "monday": [D_MON] * n, "refit": [THU_T if i < 200 else D_MON for i in range(n)],
        "wk_home": np.full(n, 0.45), "wk_draw": np.full(n, 0.27), "wk_away": np.full(n, 0.28),
    })  # fmt: skip
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    flat = np.array([[0.45, 0.27, 0.28]])
    sharp = np.where(np.arange(n)[:, None] < 200,  # the trigger refits lean to the result
                     0.9 * flat + 0.1 * np.eye(3)[y], flat)  # fmt: skip
    better = base.with_columns(rs_home=sharp[:, 0], rs_draw=sharp[:, 1], rs_away=sharp[:, 2])
    diags = ([{"kind": "monday", "sampler_failed": i < 2} for i in range(50)]
             + [{"kind": "trigger", "sampler_failed": False} for _ in range(10)])  # fmt: skip
    # ECE (phase2.ece, tested there) is stubbed: results then weekly, per outcome
    eces = iter([0.0] * 6 + [0.006, 0.0] + [0.0] * 4)
    monkeypatch.setattr(phase2, "ece", lambda p, hit: next(eces))
    v = nr.verdict(better, diags)
    assert v["n_affected"] == 200 and v["passed"], v["checks"]
    v_ece = nr.verdict(better, diags)  # p_home's ECE worse by 0.006
    assert not v_ece["passed"] and not v_ece["checks"]["ECE p_home within +0.005"]
    monkeypatch.setattr(phase2, "ece", lambda p, hit: 0.0)
    worse = base.with_columns(rs_home=sharp[:, 2], rs_draw=sharp[:, 1], rs_away=sharp[:, 0])
    assert not nr.verdict(worse, diags)["passed"]
    failing = diags[:50] + [{"kind": "trigger", "sampler_failed": i < 1} for i in range(10)]
    v2 = nr.verdict(better, failing)  # 10% of triggers against 4% of Mondays
    assert not v2["passed"]
    assert not v2["checks"]["trigger sampler failures <= Monday share + 2 points"]


# ---------------------------------------------------------------------------- live


def _window(w: World, sunday_status: str = "NS") -> datetime:
    """Thursday's round played (results in), Sunday's to come; returns the trigger time."""
    thu = MONDAY + timedelta(days=3, hours=19, minutes=45)
    w.match(thu, 1, 2, status="FT", score=(1, 0))
    w.match(thu, 3, 4, status="FT", score=(2, 2))
    sun = MONDAY + timedelta(days=6, hours=17)
    w.match(sun, 1, 3, status=sunday_status)
    w.match(sun, 2, 4, status=sunday_status, lg="10")
    w.s.commit()
    return thu + nt.LAG


def test_live_uses_the_backtest_rule_and_knows_what_is_due(tmp_path: Path) -> None:
    w = World(tmp_path)
    t = _window(w)
    end = MONDAY + timedelta(days=7) - timedelta(seconds=1)
    assert nl.refit_times(w.s, end) == [MONDAY, t]
    # the same function on the same fixtures as the backtest
    fx = nl.fixtures(w.s, MONDAY - timedelta(days=8), MONDAY + timedelta(days=16))
    assert harness.refit_triggers(fx, nt.LAG.total_seconds() / 3600) == [t]
    assert nl.due_triggers(w.s, w.store, t - timedelta(minutes=1)) == []
    assert nl.due_times(w.s, w.store, t + timedelta(minutes=5)) == [MONDAY, t]
    w.refit(MONDAY)
    assert nl.due_times(w.s, w.store, t + timedelta(minutes=5)) == [t]
    assert nl.due_times(w.s, w.store, t + timedelta(minutes=5), triggers=False) == []  # off
    # once the week's last match has kicked off, a missed trigger is not worth a refit
    assert nl.due_triggers(w.s, w.store, MONDAY + timedelta(days=6, hours=18)) == []
    w.refit(t, status="failed")  # recorded: not retried
    assert nl.due_triggers(w.s, w.store, t + timedelta(hours=2)) == []
    assert nl.on_grid(w.s, t) and nl.on_grid(w.s, MONDAY)
    assert not nl.on_grid(w.s, t - timedelta(hours=1))


def test_called_off_and_unservable_matches_are_not_match_days(tmp_path: Path) -> None:
    w = World(tmp_path)
    _window(w, sunday_status="PST")
    assert nl.refit_times(w.s, MONDAY + timedelta(days=6)) == [MONDAY]
    w2 = World(tmp_path / "b")
    thu = MONDAY + timedelta(days=3, hours=19)
    w2.match(thu, 5, 1, status="FT", score=(0, 1))  # the U21 side is not servable
    w2.match(MONDAY + timedelta(days=6), 5, 2)
    w2.s.commit()
    assert nl.refit_times(w2.s, MONDAY + timedelta(days=6)) == [MONDAY]


def test_a_trigger_refit_from_the_future_is_refused(tmp_path: Path) -> None:
    w = World(tmp_path)
    t = _window(w)
    with pytest.raises(ValueError, match="future"):
        nl.refit(w.s, w.store, t, now=t - timedelta(minutes=1))


# ------------------------------------------------------------------------- dispatch


def test_national_dispatch_is_its_own_and_off_until_switched_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    from adatta import cli

    w = World(tmp_path)
    now = MONDAY + timedelta(days=3, hours=23)
    sent: list[str] = []
    jobs.dispatch_refits(w.s, now, lambda _: ["england 20270325T224500"],
                         lambda: sent.append("serve"))  # fmt: skip
    out = jobs.dispatch_refits(w.s, now, lambda _: ["national 20270325T224500"],
                               lambda: sent.append("national"),
                               job="national_refit_dispatched")  # fmt: skip
    assert sent == ["serve", "national"] and out.startswith("dispatched")
    again = jobs.dispatch_refits(w.s, now + timedelta(minutes=30), lambda _: ["national x"],
                                 lambda: sent.append("national"),
                                 job="national_refit_dispatched")  # fmt: skip
    assert again.startswith("due, dispatched") and sent.count("national") == 1
    assert w.s.query(models.CaptureLog).filter_by(job="national_refit_dispatched").count() == 1
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.delenv("RESULTS_REFITS_NATIONAL", raising=False)
    assert not nl.triggers_enabled() and cli._national_dispatcher() is None
    monkeypatch.setenv("RESULTS_REFITS_NATIONAL", "on")
    assert nl.triggers_enabled() and callable(cli._national_dispatcher())
