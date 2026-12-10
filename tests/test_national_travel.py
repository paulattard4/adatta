"""D126: national travel. Home bases and trips as of a match, the term in the national model,
and the dev verdict. Synthetic data only; the sampler's recovery test runs where pymc is
installed (CI's model job)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.features import national_grounds as ng
from adatta.features import national_travel as tv
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_travel as nv

K = datetime(2019, 3, 21, 19, tzinfo=UTC)  # a Thursday
VALLETTA, PARIS, LISBON = (35.9, 14.5), (48.86, 2.35), (38.72, -9.14)


def row(i: int, days: float, home: int = 1, away: int = 2, role: str = "home",
        **kw: Any) -> dict[str, Any]:  # fmt: skip
    k = K + timedelta(days=days)
    return {"match_id": i, "league_id": "32", "type": "qualifier", "comp_conf": "UEFA",
            "kickoff": k, "monday": ct.monday(k), "home": home, "away": away,
            "conf_home": "UEFA", "conf_away": "UEFA", "role": role, "hg": 1, "ag": 0,
            **kw}  # fmt: skip


def frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=nt.TARGET_SCHEMA)


def got(tg: pl.DataFrame, where: dict[int, tv.Point], match: int) -> dict[str, Any]:
    return tv.trips(tg, where).filter(pl.col("match_id") == match).row(0, named=True)


def test_only_placed_grounds_count() -> None:
    gs = {(n, "C"): ng.Ground(n, "C", None, st, latitude=1.0, longitude=2.0)
          for n, st in (("a", "auto"), ("e", "elsewhere"), ("r", "reviewed"),
                        ("m", "ambiguous"), ("u", "unresolved"))}  # fmt: skip
    gs[("x", "C")] = ng.Ground("x", "C", None, "auto")  # no point
    assert sorted(tv.placed(gs)) == [("a", "C"), ("e", "C"), ("r", "C")]
    assert tv.km(VALLETTA, PARIS) == pytest.approx(1745, abs=15)


def test_a_base_is_the_ground_hosted_most_by_the_matchs_monday() -> None:
    tg = frame([
        row(1, -60), row(2, -50), row(3, -40, home=2, away=1, role="home"),  # 2 hosts at Lisbon
        row(4, -30, home=3, away=1, role="swapped"),  # 1 hosts at Paris as the listed away side
        row(5, -20, home=2, away=3, role="home"),  # 2 at Lisbon
        row(6, -10, home=2, away=3, role="neutral"),  # neutral: hosts nobody
        row(9, 0, home=2, away=1, role="neutral"),  # the match, at Paris
        row(10, 0.1, home=1, away=2, role="home"),  # same week, not final by the Monday
    ])  # fmt: skip
    where = {1: VALLETTA, 2: VALLETTA, 3: LISBON, 4: PARIS, 5: LISBON, 6: VALLETTA, 9: PARIS,
             10: PARIS}  # fmt: skip
    r = got(tg, where, 9)
    assert r["has_trip"] and r["trip_home"] == pytest.approx(tv.km(LISBON, PARIS))
    assert r["trip_away"] == pytest.approx(tv.km(VALLETTA, PARIS))
    assert r["travel"] == pytest.approx((tv.km(VALLETTA, PARIS) - tv.km(LISBON, PARIS)) / 1000)
    # two more home matches at Paris for side 1 before the Monday: a tie goes to the later
    more = frame([*tg.rows(named=True), row(11, -5, home=3, away=1, role="swapped")])
    r2 = got(more, {**where, 11: PARIS}, 9)
    assert r2["trip_away"] == pytest.approx(0.0)
    # a match the same week is never counted, whatever it says
    late = frame([*tg.rows(named=True), *[row(20 + i, 0.2 + i / 10, home=1, away=3)
                                          for i in range(3)]])  # fmt: skip
    assert got(late, {**where, 20: PARIS, 21: PARIS, 22: PARIS}, 9) == r


def test_a_match_without_a_ground_or_a_base_has_no_travel() -> None:
    tg = frame([row(1, -30), row(9, 0)])
    assert got(tg, {1: VALLETTA}, 9) == {"match_id": 9, "trip_home": None, "trip_away": None,
                                         "travel": 0.0, "has_trip": False}  # fmt: skip
    r = got(tg, {1: VALLETTA, 9: PARIS}, 9)  # side 2 has no base
    assert r["trip_home"] == pytest.approx(tv.km(VALLETTA, PARIS)) and r["trip_away"] is None
    assert r["travel"] == 0.0 and not r["has_trip"]
    out = tv.with_travel(tg, {1: VALLETTA, 9: PARIS})
    assert out["match_id"].to_list() == [1, 9] and set(tv.SCHEMA) <= set(out.columns)


def _post(tau: float | None) -> dict[str, Any]:
    k = 40
    out: dict[str, Any] = {
        "c": np.full(k, 0.25), "g": np.zeros((k, 2)), "h": np.full(k, 0.3),
        "h_u": np.full(k, 0.2), "conf": np.zeros((k, 5)), "sigma_w": np.full(k, 0.0),
        "sigma_u": np.full(k, 0.2), "sigma_o": np.full(k, 0.1), "phi": np.full(k, 50.0),
        "rho": np.full(k, -0.03), "s_last": np.zeros((k, 2)), "o_last": np.zeros((k, 2)),
        "teams": np.array([1.0, 2.0]), "team_conf": np.array([0.0, 0.0]),
    }  # fmt: skip
    return out if tau is None else {**out, "tau": np.full(k, tau)}


def test_the_term_moves_a_forecast_as_strength_does() -> None:
    tg = frame([row(0, 0)]).with_columns(travel=pl.lit(4.0))
    t = ct.monday(K)
    p, xg = nt.predict(_post(0.03), tg, t, 60)
    s = _post(None)
    s["s_last"] = np.tile([0.24, 0.0], (40, 1))  # gap/2 = tau x: home side stronger by 2 tau x
    q, xq = nt.predict(s, tg, t, 60)
    assert p == pytest.approx(q) and xg == pytest.approx(xq)
    plain, _ = nt.predict(_post(None), tg, t, 60)
    assert p[0, 0] > plain[0, 0]  # the away side travelled further
    assert nt.predict(_post(0.03), frame([row(0, 0)]), t, 60)[0] == pytest.approx(plain)
    assert nt.design(frame([row(0, -30)]), t, 1.0).travel is None
    d = nt.design(frame([row(0, -30)]).with_columns(travel=pl.lit(1.5)), t, 1.0)
    assert d.travel is not None and d.travel.tolist() == [1.5] and d.x is None


def test_the_base_arm_has_no_term() -> None:
    tg = tv.with_travel(frame([row(1, -30), row(9, 0)]), {1: VALLETTA, 9: PARIS})
    assert not set(nv.TRAVEL) & set(nv.arm_frame(tg, "base").columns)
    assert nv.arm_frame(tg, "travel").equals(tg)
    with pytest.raises(ValueError, match="arm"):
        nv.arm_frame(tg, "other")
    assert nv._key("base", ct.monday(K)) != nv._key("travel", ct.monday(K))
    assert nv._key("travel", ct.monday(K)) != nv._key("travel", ct.monday(K), 0.06)
    assert "national/refits/" not in nv._key("base", ct.monday(K))  # never the served cache


# ------------------------------------------------------------------------------ the verdict


def _judged(lean: float, n: int = 600, worse: str | None = None) -> pl.DataFrame:
    """n dev matches whose outcomes follow the truth; the travel arm is the truth, the base arm
    `lean` away from it (or the other way round for the matches of confederation `worse`)."""
    rng = np.random.default_rng(1)
    tg = frame([row(i, i) for i in range(n)])
    draw, win = rng.uniform(0.2, 0.3, n), rng.uniform(0.2, 0.8, n)
    truth = np.stack([(1 - draw) * win, draw, (1 - draw) * (1 - win)], axis=1)
    out = np.array([rng.choice(3, p=p) for p in truth])
    other = truth + lean * (truth.mean(axis=0) - truth)
    new, base = (truth, other) if worse is None else (other, truth)
    return tg.with_columns(
        hg=pl.Series(np.where(out == 0, 2, 1), dtype=pl.Int64),
        ag=pl.Series(np.where(out == 2, 2, 1), dtype=pl.Int64), refit=pl.col("monday"),
        trip_home=pl.lit(0.0), trip_away=pl.Series(rng.uniform(0, 6000, n)),
        has_trip=pl.Series(np.arange(n) % 5 > 0),
        **{f"travel_{o}": pl.Series(new[:, k]) for k, o in enumerate(nv.OUTCOMES)},
        **{f"base_{o}": pl.Series(base[:, k]) for k, o in enumerate(nv.OUTCOMES)},
    ).with_columns(
        travel=pl.when("has_trip").then(pl.col("trip_away") / 1000).otherwise(0.0))  # fmt: skip


DIAG = {"as_of": "2019-03-18T00:00:00+00:00", "arm": "travel", "gates_ok": True, "failed": [],
        "rhat": 1.0, "tau": [0.02, 0.008],
        "train_max_kickoff": "2019-03-17 00:00:00+00:00"}  # fmt: skip
BASE_DIAG = {**DIAG, "arm": "base"}
BASE_DIAG.pop("tau")
SENS = {"0.015": [0.018, 0.008], "0.06": [0.021, 0.008]}
LEAK = {"n": 50, "changed": 0, "ok": True}


def test_a_better_model_passes_and_each_check_can_fail_it() -> None:
    sc = _judged(0.8)
    text, rep = nv.judge(sc, [DIAG, BASE_DIAG], SENS, LEAK)
    assert rep["passed"] and rep["proven"] and "PASSES" in text
    assert rep["segments"]["no trip"]["n"] == 120 and rep["segments"]["UEFA"]["n"] == 600
    assert sum(rep["segments"][k]["n"] for k, *_ in nv.BANDS) == 480
    bad = {**BASE_DIAG, "gates_ok": False, "failed": ["divergences"]}
    for kw, check in (({"diags": [DIAG, bad]}, "4"),
                      ({"sens": {**SENS, "0.06": [0.05, 0.008]}}, "4"),
                      ({"leak": {"n": 50, "changed": 1, "ok": False}}, "5")):  # fmt: skip
        args: dict[str, Any] = {"diags": [DIAG, BASE_DIAG], "sens": SENS, "leak": LEAK, **kw}
        _, r = nv.judge(sc, **args)
        assert not r["passed"] and [k[0] for k, v in r["checks"].items() if not v] == [check]
    with pytest.raises(ValueError, match="widths"):
        nv.judge(sc, [DIAG, BASE_DIAG], {"0.03": [0.02, 0.01]}, LEAK)


def test_a_worse_model_fails() -> None:
    text, rep = nv.judge(_judged(0.8, worse="UEFA"), [DIAG, BASE_DIAG], SENS, LEAK)
    assert not rep["passed"] and "FAILS" in text
    assert not [v for k, v in rep["checks"].items() if k[0] in "12" and v]


def test_the_roles_effect_is_reported_against_the_stored_forecasts() -> None:
    sc = _judged(0.8)
    stored = sc.select(
        "match_id", pl.when(pl.col("match_id") < 30).then(pl.lit("neutral")).otherwise("role")
        .alias("role"), *[pl.col(f"travel_{o}").alias(f"v0_{o}") for o in nv.OUTCOMES],
    ).filter(pl.col("match_id") < 500)  # fmt: skip
    text, rep = nv.judge(sc, [DIAG, BASE_DIAG], SENS, LEAK, stored)
    eff = rep["roles_effect"]
    assert eff["n"] == 500 and eff["roles_changed"] == 30 and eff["log loss"]["mean"] > 0
    assert "roles' effect (D127)" in text and "30 with a changed role" in text


def test_both_arms_must_forecast_todays_dev_matches() -> None:
    tg = tv.with_travel(frame([row(i, 7 * i) for i in range(4)]), {})

    def arm(name: str, t: pl.DataFrame) -> pl.DataFrame:
        return t.select(*nv.SAME).with_columns(
            refit=pl.col("kickoff").dt.truncate("1w"),
            **{f"{name}_{o}": pl.lit(1 / 3) for o in nv.OUTCOMES})  # fmt: skip

    ok = nv.combined(tg, {"base": arm("base", tg), "travel": arm("travel", tg)})
    assert ok.height == 4 and {"base_home", "travel_away", "travel", "refit"} <= set(ok.columns)
    with pytest.raises(ValueError, match="arm travel"):
        nv.combined(tg, {"base": arm("base", tg), "travel": arm("travel", tg[1:])})
    moved = tg.with_columns(role=pl.lit("neutral"))
    with pytest.raises(ValueError, match="arm base"):
        nv.combined(tg, {"base": arm("base", moved), "travel": arm("travel", tg)})


def test_leakage_catches_travel_that_used_a_later_match() -> None:
    tg = frame([row(1, -30), row(2, -20, home=2, away=1), row(9, 0)])
    where = {1: VALLETTA, 2: LISBON, 9: PARIS}
    sc = tv.with_travel(tg, where).filter(pl.col("match_id") == 9).with_columns(
        refit=pl.col("monday"))  # fmt: skip
    end = [{"arm": a, "as_of": ct.monday(K).isoformat(),
            "train_max_kickoff": "2019-03-17 00:00:00+00:00"} for a in nv.ARMS]  # fmt: skip
    assert sc["has_trip"][0] and nv.leakage(sc, tg, where, end)["ok"]
    assert not nv.leakage(sc.with_columns(travel=pl.lit(0.5)), tg, where, end)["ok"]
    late = [end[0], {**end[1], "train_max_kickoff": K.isoformat()}]
    assert not nv.leakage(sc, tg, where, late)["ok"]


def test_the_sampler_recovers_tau() -> None:
    pytest.importorskip("pymc")
    rng = np.random.default_rng(3)
    n, teams = 600, 12
    s = rng.normal(0, 0.5, teams)
    h = rng.integers(0, teams, n)
    a = (h + rng.integers(1, teams, n)) % teams
    x = rng.normal(2.0, 3.0, n)
    gap = (s[h] - s[a]) / 2 + 0.06 * x
    k = [K + timedelta(days=int(d)) for d in np.sort(rng.integers(0, 700, n))]
    confs = np.array(nt.CONFS)[np.arange(teams) % len(nt.CONFS)]
    tg = pl.DataFrame({
        "match_id": np.arange(n), "league_id": ["32"] * n, "type": rng.choice(nt.TYPES, n),
        "comp_conf": ["UEFA"] * n, "kickoff": k, "monday": [ct.monday(i) for i in k], "home": h,
        "away": a, "conf_home": confs[h], "conf_away": confs[a], "role": ["neutral"] * n,
        "hg": rng.poisson(np.exp(0.2 + gap)), "ag": rng.poisson(np.exp(0.2 - gap)),
    }, schema=nt.TARGET_SCHEMA).with_columns(travel=pl.Series(x))  # fmt: skip
    t = ct.monday(K + timedelta(days=720))
    post, diag = nt.fit(nt.training(tg, t), t, draws=300, tune=400, target_accept=0.9,
                        tau_sd=0.1)  # fmt: skip
    tau = post["tau"]
    assert abs(tau.mean() - 0.06) < 3 * tau.std() and tau.std() < 0.03
    assert diag["divergences"] < 20 and "tau" in diag["posterior"]
