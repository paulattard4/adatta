"""D157 served (owner, 2026-12-25): the drift ranges beside a point fit's home, draw and away
numbers, only where D157's dev check showed them; every probability unchanged; Bets and Edge on
the single numbers still."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import select
from test_c2_projection import AS_OF, K, World, a_fit

from adatta.api import c2 as c2v
from adatta.api import views as v
from adatta.db import models
from adatta.model import dixon_coles as dc
from adatta.model import laplace
from adatta.model import ranges_drift as rd
from adatta.model import ranges_live as rl
from adatta.sim import c2_serve as cs


def draws(n: int = 200, sd: float = 0.05, leagues: tuple[int, ...] = (94,),
          warmup: int = 5) -> rl.Stored:  # fmt: skip
    x = laplace.pack(a_fit().params)
    rng = np.random.default_rng(0)
    xs = x[None, :] + rng.standard_normal((n, len(x))) * sd
    xs[:, -1] = np.clip(xs[:, -1], -dc.RHO_BOUND, dc.RHO_BOUND)
    return rl.Stored(xs, np.full(8, 0.5), 0.2, warmup, leagues)


def shown(w: World, run_id: int, stored: rl.Stored | None = None) -> None:
    w.store.put(rl.DEV, json.dumps({"pass": True, "shown": [94], "failed_groups": [],
                                    "taus": {"men": 0.2, "women": 0.3}}).encode())  # fmt: skip
    w.store.put(rl.key(run_id), (stored or draws()).encode())


def served(w: World, m: int) -> dict[tuple[str, float | None, str], models.MarketProjection]:
    return {(r.market_type, r.line, r.selection): r for r in w.rows(m)}


def test_the_stored_draws_round_trip_and_walk_as_the_dev_check() -> None:
    st = draws()
    back = rl.Stored.decode(st.encode())
    assert np.array_equal(back.xs, st.xs) and np.array_equal(back.lag, st.lag)
    assert (back.tau, back.warmup, back.leagues) == (0.2, 5, (94,))
    sp = back.spread(a_fit())
    want = rd.walk(st.lag, 0.2, 200, rd.rng_for("portugal", AS_OF))
    assert np.array_equal(sp.path, want)


def test_served_1x2_carries_the_drift_range_and_nothing_else(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.champion()
    run_id = w.refit(a_fit())
    shown(w, run_id)
    m = w.fixture(K, 3, 6)
    w.tick(K - timedelta(days=3))
    rows = served(w, m)
    mat, _ = a_fit().matrix(3, 6, 94, 20)
    for sel in ("home", "draw", "away"):
        r = rows[("1X2", None, sel)]
        assert r.interval_kind == rl.KIND and r.interval_lo is not None
        assert r.interval_lo <= r.probability <= r.interval_hi  # type: ignore[operator]
        assert r.interval_hi - r.interval_lo > 0.01  # type: ignore[operator]
    home = rows[("1X2", None, "home")].probability
    plain = World(tmp_path / "plain")  # the same forecast with no range stored
    plain.champion()
    plain.refit(a_fit())
    pm = plain.fixture(K, 3, 6)
    plain.tick(K - timedelta(days=3))
    assert {k: r.probability for k, r in served(plain, pm).items()} == {
        k: r.probability for k, r in rows.items()
    }  # every probability exactly the served one
    assert abs(home - float(np.tril(mat, -1).sum())) < 1e-15
    rest = [r for k, r in rows.items() if k[0] != "1X2"]
    assert rest and all(r.interval_lo is None and r.interval_kind is None for r in rest)
    pr = w.s.scalars(select(models.ProjectionRun)).one()
    assert pr.component_versions["portugal"][rl.KEY] == {
        "decision": "D157", "label": rl.LABEL, "draws": rl.key(run_id)}  # fmt: skip
    # the page: a drift range, still the baseline model; Edge reads no range
    p = c2v._p(rows[("1X2", None, "home")])
    assert p.drift and not p.point and v._baseline(p)
    assert v._edge_interval(rows[("1X2", None, "home")]) == (None, None)
    ctx = v.Context(bundles={}, model_name="phase1b_strength_open_xg", max_goals=15,
                    store=w.store)  # fmt: skip
    view = v.match_view(w.s, ctx, m, K - timedelta(days=2))
    assert view.unavailable[0] == c2v.RANGES
    assert view.coherence is not None and view.coherence.coherent


def test_no_range_without_a_pass_draws_a_shown_league_or_warm_sides(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.champion()
    w.refit(a_fit())
    m = w.fixture(K, 3, 6)
    w.tick(K - timedelta(days=3))  # no verdict stored
    assert all(r.interval_lo is None for r in w.rows(m))

    for stored in (draws(leagues=(95,)), draws(warmup=31)):  # not shown; sides below warm-up
        w2 = World(tmp_path / str(stored.warmup))
        w2.champion()
        rid = w2.refit(a_fit())
        shown(w2, rid, stored)
        m2 = w2.fixture(K, 3, 6)
        w2.tick(K - timedelta(days=3))
        assert all(r.interval_lo is None and r.interval_kind is None for r in w2.rows(m2))

    w3 = World(tmp_path / "failed")
    w3.champion()
    rid = w3.refit(a_fit())
    w3.store.put(rl.DEV, json.dumps({"pass": False, "shown": [94]}).encode())
    w3.store.put(rl.key(rid), draws().encode())
    m3 = w3.fixture(K, 3, 6)
    w3.tick(K - timedelta(days=3))
    assert all(r.interval_lo is None for r in w3.rows(m3))


def test_a_match_further_off_gets_a_wider_range(tmp_path: Path) -> None:
    st = draws(sd=1e-6)  # drift alone
    sp, fit = st.spread(a_fit()), a_fit()
    point = [0.45, 0.27, 0.28]
    near = rl.interval(st, sp, fit, 3, 6, 94, AS_OF + timedelta(days=2), point, 20)
    far = rl.interval(st, sp, fit, 3, 6, 94, AS_OF + timedelta(days=60), point, 20)
    assert near is not None and far is not None
    assert (far[1] - far[0])[0] > (near[1] - near[0])[0]


def test_same_rows_compares_sides_and_matches_not_order() -> None:
    fit = a_fit()
    home = np.repeat(np.arange(8), 15)
    away = (home + 1) % 8
    one = np.ones(120, dtype=np.int64)
    d = dc.MatchData(home=home, away=away, league=np.zeros(120, dtype=np.int64),
                     hg=one, ag=one, weight=np.ones(120), n_teams=8,
                     n_leagues=2, ridge=1.0, open_ridge=0.0, mover_home=None, mover_away=None,
                     shift_ridge=0.0)  # fmt: skip
    ok = rl.same_rows(fit.__class__(**{**fit.__dict__, "n_train": 120}), d)
    assert ok
    assert not rl.same_rows(fit, d)  # 240 matches in the refit, 120 here
    assert cs.BLEND_KEY  # the blended leagues are served apart, with no range


def test_a_youth_refits_renamed_copies_take_their_sides_draws() -> None:
    """Youth refits add renamed sides as copies (`youth_live.with_aliases`): the draws are on
    the trained sides, as the dev check's, and a copy gets its side's draws and drift."""
    from adatta.model import youth_live

    base = a_fit()
    old = int(base.team_ids[2])
    full = youth_live.with_aliases(base, {900: old})
    own = rl.own_sides(full, len(base.team_ids))
    assert own is not None
    trimmed, src = own
    assert np.array_equal(trimmed.team_ids, base.team_ids)
    assert np.array_equal(trimmed.params.attack, base.params.attack)
    assert src == (*range(8), 2)
    st = rl.Stored.decode(rl.Stored(draws().xs, np.full(8, 0.5), 0.2, 5, (94,), src).encode())
    assert st.src == src
    sp = st.spread(full)
    away = int(base.team_ids[5])
    for wk in (0, 4):
        got, want = sp.rates(900, away, 94, wk), sp.rates(old, away, 94, wk)
        assert all(np.array_equal(x, y) for x, y in zip(got, want, strict=True))
    # the trained sides' draws are as without the copy
    plain = draws().spread(base)
    got, want = sp.rates(old, away, 94, 3), plain.rates(old, away, 94, 3)
    assert all(np.array_equal(x, y) for x, y in zip(got, want, strict=True))


def test_a_side_past_the_trained_ones_that_copies_none_is_refused() -> None:
    from dataclasses import replace

    base = a_fit()
    p = base.params
    odd = replace(base, team_ids=np.concatenate([base.team_ids, [900]]),
                     counts=np.concatenate([base.counts, [3]]),
                     params=replace(p, attack=np.concatenate([p.attack, [9.9]]),
                                       defence=np.concatenate([p.defence, [9.9]])))  # fmt: skip
    assert rl.own_sides(odd, 8) is None
    assert rl.own_sides(base, 8) == (base, ())
    assert rl.own_sides(base, 9) is None
