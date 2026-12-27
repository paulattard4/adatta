"""D110: the goal level (docs/PHASE1B_TASKS.md section 10)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from adatta.eval import goal_level as ev
from adatta.eval import holdout as ho
from adatta.eval import metrics
from adatta.eval.selection import HoldoutRefused
from adatta.sim import goal_level as gl
from adatta.sim import serve

AS_OF = datetime(2022, 3, 7, tzinfo=UTC)


def mats(d: int = 5, seed: int = 1, kappa: float = 0.08, n: int = 15) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lam, mu = rng.uniform(1.0, 2.2, d), rng.uniform(0.7, 1.6, d)
    return serve.score_matrices(lam, mu, np.full(d, -0.05), np.full(d, kappa), n)


def frame(n: int = 40, league: int = 39) -> pl.DataFrame:
    """Matches every three days up to two weeks past AS_OF."""
    rng = np.random.default_rng(3)
    kick = [AS_OF + timedelta(days=14) - timedelta(days=3 * i) for i in range(n)]
    return pl.DataFrame({
        "match_id": list(range(n)), "league_id": [league] * n, "season": [2021] * n,
        "kickoff": kick, "home": rng.integers(0, 5, n), "away": rng.integers(5, 9, n),
        "hg": rng.integers(0, 4, n), "ag": rng.integers(0, 3, n),
    })  # fmt: skip


def refit(total: float = 2.5, draws: int = 50) -> ev.Refit:
    m = mats(draws)
    return ev.Refit(AS_OF, False, lambda fx: [m for _ in fx],
                    lambda rows: np.full((rows.height, draws), total), lambda t: 99)  # fmt: skip


# --------------------------------------------------------------------------- the adjustment


def test_adjust_keeps_1x2_draw_by_draw_and_moves_goals() -> None:
    m = mats()
    f = np.array([0.9, 0.97, 1.0, 1.03, 1.1])
    out = gl.adjust(m, f)
    i, j = np.indices(m.shape[1:])
    for mask in (i > j, i == j, i < j):
        np.testing.assert_allclose(out[:, mask].sum(1), m[:, mask].sum(1), atol=1e-12)
    np.testing.assert_allclose(out[2], m[2], atol=1e-15)  # f = 1 changes nothing
    moved = (out - m)[:, (i + j) > 2].sum(1)
    assert (moved[:2] < 0).all() and (moved[3:] > 0).all()


def test_adjust_is_a_poisson_rescale_inside_each_result() -> None:
    """Before the blocks are rescaled, f^(i + j) turns Poisson rates into f x the rates; so
    inside a result the adjusted matrix is the rescaled model's."""
    lam, mu, f, z = np.array([1.4]), np.array([1.1]), np.array([1.08]), np.zeros(1)
    a = gl.adjust(serve.score_matrices(lam, mu, z, z, 25), f)[0]
    b = serve.score_matrices(lam * f, mu * f, z, z, 25)[0]
    i, j = np.indices(a.shape)
    for mask in (i > j, i == j, i < j):
        np.testing.assert_allclose(a[mask] / a[mask].sum(), b[mask] / b[mask].sum(), atol=1e-10)


def test_total_pmf_matches_the_adjusted_matrix() -> None:
    m, f = mats(), np.linspace(0.92, 1.1, 5)
    want = metrics.markets(gl.adjust(m, f).mean(axis=0))["total"]
    np.testing.assert_allclose(gl.total_pmf(gl.block_totals(m), f), want, atol=1e-14)


@pytest.mark.parametrize("kappa", [0.0, 0.12, -0.1])
def test_expected_total_is_the_matrix_mean(kappa: float) -> None:
    lam, mu, rho = np.array([1.7, 0.9]), np.array([0.8, 1.5]), np.array([-0.06, 0.03])
    k = np.full(2, kappa)
    m = serve.score_matrices(lam, mu, rho, k, 30)
    i, j = np.indices(m.shape[1:])
    np.testing.assert_allclose(gl.expected_total(lam, mu, rho, k), (m * (i + j)).sum((1, 2)),
                               atol=1e-10)  # fmt: skip


def test_level_posterior_and_seed() -> None:
    e = np.full(20000, 500.0)
    f = gl.level(560, e, 1000, 39, AS_OF, point=False)
    assert f.mean() == pytest.approx(1560 / 1500, abs=2e-3)
    assert f.std() == pytest.approx(np.sqrt(1560) / 1500, rel=0.03)
    assert np.array_equal(f, gl.level(560, e, 1000, 39, AS_OF, point=False))
    assert not np.array_equal(f, gl.level(560, e, 1000, 40, AS_OF, point=False))
    assert gl.level(560, e[:1], 1000, 39, AS_OF, point=True)[0] == pytest.approx(1560 / 1500)
    assert gl.level(0, np.zeros(1), 300, 39, AS_OF, point=True)[0] == 1.0  # no matches yet


# --------------------------------------------------------------------------- leakage


def test_recent_reads_only_final_matches_of_the_window() -> None:
    df = frame()
    edge = df.with_columns(kickoff=pl.lit(AS_OF - timedelta(hours=3)).dt.cast_time_unit("us"))
    assert gl.recent(edge, 39, AS_OF, 90, 3.0).height == df.height  # final exactly at as_of
    late = df.with_columns(kickoff=pl.lit(AS_OF - timedelta(hours=2)).dt.cast_time_unit("us"))
    assert gl.recent(late, 39, AS_OF, 90, 3.0).height == 0
    got = gl.recent(df, 39, AS_OF, 30, 3.0)["kickoff"]
    assert all(AS_OF - timedelta(days=30) <= k <= AS_OF - timedelta(hours=3) for k in got)
    assert gl.recent(df, 40, AS_OF, 90, 3.0).height == 0
    local = AS_OF.astimezone(ZoneInfo("Asia/Tokyo"))  # as the database may return it
    assert gl.recent(df, 39, local, 30, 3.0)["kickoff"].equals(got)


def test_levels_by_window_and_no_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    df, r = frame(), refit()
    pairs = [(w, k) for w in (30, 90) for k in (300, 1000)]
    out = ev.levels(r, df, 39, pairs, 3.0)
    for w, k in pairs:
        rows = gl.recent(df, 39, AS_OF, w, 3.0)
        g = float((rows["hg"] + rows["ag"]).sum())
        want = gl.level(g, np.full(50, 2.5 * rows.height), k, 39, AS_OF, point=False)
        np.testing.assert_allclose(out[(w, k)], want)
    assert not ev.leaks(r, df, 39, (90, 300), 3.0)
    monkeypatch.setattr(gl, "recent", lambda d, lg, t, w, lag: d)  # reads the future
    assert ev.leaks(r, df, 39, (90, 300), 3.0)


def test_both_models_give_their_own_expected_goals() -> None:
    from adatta.model import c2_live
    from adatta.model import dixon_coles as dc

    p = dc.Params(0.1, np.array([0.0]), np.array([0.2]), np.array([0.3, -0.1]),
                  np.array([0.1, 0.0]), -0.04)  # fmt: skip
    fit = c2_live.Fit("x", AS_OF, [94], np.array([7, 8]), np.array([20, 20]), p, np.array([0.05]),
                      np.array([0.02]), 20, "h")  # fmt: skip
    r = ev.from_fit(fit, 20)
    rows = pl.DataFrame({"home": [7, 7], "away": [8, 999], "league_id": [94, 94]})  # 999 unseen
    e = r.expected(rows)
    fx = [serve.Fixture(i, AS_OF, 94, 7, a) for i, a in ((1, 8), (2, 999))]
    for k, m in enumerate(r.matrices(fx)):
        i, j = np.indices(m.shape[1:])
        assert e[k, 0] == pytest.approx(float((m[0] * (i + j)).sum()), abs=1e-9)
    assert r.point and r.n_prior(7) == 20 and r.n_prior(999) == 0

    rng = np.random.default_rng(0)
    d = 6
    draws = {"attack_last": rng.normal(0, 0.2, (2, d)), "defence_last": rng.normal(0, 0.2, (2, d)),
             "mu_league": rng.normal(0.1, 0.05, (1, d)), "h_league": np.full((1, d), 0.2),
             "h_team": np.zeros((2, d)), "sigma_home": np.ones(d), "rho": np.full((1, d), -0.05),
             "kappa": np.full((1, d), 0.1)}  # fmt: skip
    from adatta.model.team_strength import FitData

    z = np.zeros(1, dtype=np.int64)
    fd = FitData(home=z, away=z + 1, league=z, step=z, hg=z, ag=z,
                 season_start=np.zeros(1, dtype=bool), team_ids=np.array([7, 8]), leagues=[94],
                 start=AS_OF - timedelta(days=7), n_steps=1)  # fmt: skip
    r = ev.from_draws(draws, fd, AS_OF, 25)
    m = r.matrices(fx[:1])[0]
    i, j = np.indices(m.shape[1:])
    np.testing.assert_allclose(r.expected(rows[:1])[0], (m * (i + j)).sum((1, 2)), atol=1e-9)
    assert not r.point and r.n_prior(7) == 1
    assert r.expected(rows.clear()).shape == (0, d)


# --------------------------------------------------------------------------- the checks


def scored(f: float, n: int = 1200, truth: float = 1.25) -> ev.Scored:
    """Outcomes drawn from the model at level `truth`; the challenger uses f."""
    rng, s = np.random.default_rng(7), ev.Scored()
    for k in range(n):
        m = mats(3, seed=k, n=10)
        real = gl.adjust(m, np.full(3, truth)).mean(axis=0)
        cell = int(rng.choice(real.size, p=real.ravel() / real.sum()))
        s.add({"match_id": k, "league_id": 39 + k % 2, "hg": cell // 11, "ag": cell % 11}, m,
              np.full(3, f))  # fmt: skip
    return s


def failed(v: dict[str, Any]) -> set[str]:
    return {c["check"][0] for c in v["checks"] if not c["pass"]}


def test_judge_passes_a_level_that_is_right_and_fails_one_that_is_wrong() -> None:
    gate = ev.load_gate()
    good = ev.judge(scored(1.25), "bundles", gate, 0.975, live=True)
    json.dumps(good)  # every figure a plain type
    assert good["pass"], [c for c in good["checks"] if not c["pass"]]
    assert {c["check"][0] for c in good["checks"]} == {"1", "2", "3", "4", "5", "D"}
    assert good["rates"]["OU2.5"]["level"] > good["rates"]["OU2.5"]["today"]
    bad = ev.judge(scored(0.85), "c2", gate, 0.95, live=False)
    assert not bad["pass"] and {"1", "3"} <= failed(bad)
    assert "D" not in {c["check"][0] for c in bad["checks"]}


def test_judge_fails_a_moved_1x2() -> None:
    s = scored(1.25, n=200)
    s.level[0] = mats(1, seed=999, n=10)[0]
    assert "2" in failed(ev.judge(s, "bundles", ev.load_gate(), 0.95, live=False))


def test_choose_prefers_the_smaller_change_on_a_tie() -> None:
    assert ev.choose({(90, 300): -5.0, (180, 1000): -4.0, (365, 1000): -4.0}) == (365, 1000)


def test_fit_and_score_run_on_the_warm_targets() -> None:
    df, r = frame(), refit()
    t = df.filter(pl.col("kickoff") >= AS_OF)
    ll, n = ev.fit_pairs(iter([(r, t, df)]), [(90, 300), (90, 3000)], 3.0)
    assert n == t.height and all(np.isfinite(v) for v in ll.values())
    used: list[tuple[Any, ...]] = []
    s = ev.score(iter([(r, t, df)]), (90, 300), 3.0, used)
    assert s.ids == t["match_id"].to_list() and len(used) == 1
    assert s.frame().height == t.height
    f = ev.levels(r, df, 39, [(90, 300)], 3.0)[(90, 300)]
    m = r.matrices([serve.Fixture(1, AS_OF, 39, 0, 5)])[0]
    np.testing.assert_allclose(s.level[0], gl.adjust(m, f).mean(axis=0))


# --------------------------------------------------------------------------- the locks


def test_gate_file() -> None:
    g = ev.load_gate()
    assert len(g["grid"]["days"]) * len(g["grid"]["k"]) == 9
    assert not set(g["fit_seasons"]) & set(g["check_seasons"])
    for look in (1, 2):
        assert f"goal_level_{look}" in ho.MARKERS
        x = g["looks"][look]
        assert x["interval"] == 0.975 and g["window_from"] < x["to"] <= x["opens_after"]
    assert set(g["groups"]) <= set(ev.GROUPS)
    for p in g["groups"].values():
        assert p["days"] in g["grid"]["days"] and p["k"] in g["grid"]["k"]


def test_refusals(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Monday"):
        ev.dev(["five"], tmp_path, now=datetime(2026, 12, 7, 12, tzinfo=UTC))
    for look, day in ((1, datetime(2027, 3, 2, 23)), (2, datetime(2027, 6, 15))):
        with pytest.raises(SystemExit, match="after"):
            ev.read(look, "r", tmp_path, now=day.replace(tzinfo=UTC))
    with pytest.raises(HoldoutRefused):
        next(ev.eight_steps("portugal", [94, 95], pl.DataFrame(), [2024]))
    with pytest.raises(HoldoutRefused):
        next(ev.five_steps("england", [39, 40], pl.DataFrame(), [2026], None))  # type: ignore[arg-type]


def test_d164_a_league_credibly_worse_is_judged_alone() -> None:
    """D164: live, a league credibly over +1.0% on check 4 is left out and the group judged on
    the rest; a noisy small league over +1.0% on its point estimate is not."""
    rng, s = np.random.default_rng(7), ev.Scored()
    for k in range(1600):
        m = mats(3, seed=k, n=10)
        real = gl.adjust(m, np.full(3, 1.25)).mean(axis=0)
        cell = int(rng.choice(real.size, p=real.ravel() / real.sum()))
        lg = 39 if k % 2 else 40
        s.add({"match_id": k, "league_id": lg, "hg": cell // 11, "ag": cell % 11}, m,
              np.full(3, 1.25 if lg == 39 else 2.2))  # fmt: skip
    gate = ev.load_gate()
    assert gate["league_rule"] == ev.CREDIBLE_ALONE
    v = ev.judge(s, "bundles", gate, 0.975, live=True)
    assert v["dropped_leagues"] == [40] and v["judged_leagues"] == [39]
    assert v["pass"], [c for c in v["checks"] if not c["pass"]]
    assert any(c["check"].startswith("4 league 40") and not c["pass"] for c in v["checks"])
    old = ev.judge(s, "bundles", {**gate, "league_rule": None}, 0.975, live=True)
    assert not old["pass"]
    small = ev.Scored()
    small.extend(s.subset({39}))
    tiny = s.subset({40})
    for k in range(5):  # five matches of a third league: noise, never credibly worse
        small.add({"match_id": 10_000 + k, "league_id": 41, "hg": 3, "ag": 3},
                  mats(3, seed=k, n=10), np.full(3, 1.25))  # fmt: skip
    assert tiny.league and set(tiny.league) == {40}
    w = ev.judge(small, "bundles", gate, 0.975, live=True)
    assert w["dropped_leagues"] == []
