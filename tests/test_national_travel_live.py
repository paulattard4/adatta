"""D126 live (register O29, config/national_travel_gate.yml): the gate file matches the dev check,
the travel refits pair only with a passing served refit on the same data, and the T-24h shadow
pairs are written once, from the same as-of time, with the dev's x and nothing from the future.
Synthetic data only."""

from __future__ import annotations

import io
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import select
from test_national_serve import KICK, MONDAY, World, fake_post

from adatta.db import models
from adatta.features import national_travel as tv
from adatta.model import national as nt
from adatta.model import national_live as nl
from adatta.model import national_travel as ntr
from adatta.model import national_travel_live as tl
from adatta.sim import national_serve as ns
from adatta.sim import national_travel_shadow as nts

TICK = KICK - timedelta(hours=22)  # inside the T-24h window
BASE = {1: (50.0, 0.0), 2: (40.0, 20.0)}  # where sides 1 and 2 have hosted


# ------------------------------------------------------------------------------- the gate


def test_the_gate_file_matches_the_dev_check() -> None:
    g = tl.gate()
    assert g["register"] == "O29" and g["horizon"] == nts.HORIZON == "T-24h"
    assert tl.opens().weekday() == 0 and tl.opens() == datetime(2026, 12, 14, tzinfo=UTC)
    assert g["level"] == 0.975  # one family with O18 (D70)
    assert g["route2_upper"] == ntr.MARGIN and g["max_segment_rel"] == ntr.SEGMENT_MAX
    assert g["min_segment"] == nt.MIN_SEGMENT and g["tau_sd"] == nt.TAU_SD
    bands = [(k, -np.inf if lo is None else lo, np.inf if hi is None else hi)
             for k, lo, hi in g["bands"]]  # fmt: skip
    assert bands == list(ntr.BANDS)
    looks = [(datetime.fromisoformat(x["kickoffs_before"]), datetime.fromisoformat(x["read_on"]))
             for x in g["looks"]]  # fmt: skip
    assert len(looks) == 2 and looks[0][1] < looks[1][0]
    assert all(k < r for k, r in looks)


# ---------------------------------------------------------------------------- the world


def travel_post(seed: int = 5) -> dict[str, Any]:
    post = fake_post([1, 2, 3, 4], seed)
    post["tau"] = np.full(len(post["c"]), 0.05)
    return post


def add_travel(w: World, as_of: datetime, served: int, status: str = "ok") -> int:
    buf = io.BytesIO()
    np.savez_compressed(buf, **travel_post())
    key = tl.refit_key(as_of)
    w.store.put(key, buf.getvalue())
    r = models.ModelRun(
        model_name=tl.model_name(), component=tl.COMPONENT, status=status, created_at=as_of,
        as_of=as_of, window=tl.WINDOW, git_commit="x", config_hash=tl.config_hash(),
        lockfile_hash="x", data_snapshot_hash="d", seed=nt.SEED, trace_path=key,
        manifest={"n_months": 150, "served_run": served},
    )  # fmt: skip
    w.s.add(r)
    w.s.flush()
    return r.model_run_id


@pytest.fixture
def world(tmp_path: Path, monkeypatch: Any) -> World:
    """Sides 1 and 2 hosted at BASE before; the match ground is 1,000 km-ish from 1's base."""
    w = World(tmp_path)
    old = datetime(2026, 11, 14, 18, tzinfo=UTC)
    h1 = w.match(old, 1, 3, status="FT", score=(2, 0))
    h2 = w.match(old, 2, 4, status="FT", score=(1, 1))
    where = {h1: BASE[1], h2: BASE[2]}
    w.where = where  # type: ignore[attr-defined]
    monkeypatch.setattr(tv, "match_grounds", lambda s, ids, grounds=None: dict(where))
    real = nts.history  # no venues here, so no host roles: the listed home side hosted

    def hosted(*a: Any) -> pl.DataFrame:
        return real(*a).with_columns(role=pl.lit("home"))

    monkeypatch.setattr(nts, "history", hosted)
    return w


def target(w: World, kickoff: datetime = KICK) -> int:
    m = w.match(kickoff, 1, 2)
    w.where[m] = (45.0, 10.0)  # type: ignore[attr-defined]
    return m


def shadow(w: World, now: datetime) -> nts.Report:
    rep = nts.run(w.s, w.store, now)
    w.s.commit()
    return rep


def rows(w: World, m: int) -> dict[str, models.NationalShadow]:
    S = models.NationalShadow
    return {r.arm: r for r in w.s.scalars(select(S).where(S.match_id == m))}


# --------------------------------------------------------------------------- the pairs


def test_a_pair_is_written_once_inside_the_window_from_one_as_of(world: World) -> None:
    w = world
    m = target(w)
    served = w.refit(MONDAY)
    travel = add_travel(w, MONDAY, served)
    assert shadow(w, KICK - timedelta(hours=30)).written == {}  # before the window
    rep = shadow(w, TICK)
    assert rep.written == {"T-24h": 1} and rep.no_pair == 0
    got = rows(w, m)
    assert set(got) == {"travel", "served"}
    assert got["travel"].model_run_id == travel and got["served"].model_run_id == served
    assert got["travel"].refit_as_of.replace(tzinfo=UTC) == MONDAY
    cov = got["travel"].covariates
    want = (tv.km(BASE[2], (45.0, 10.0)) - tv.km(BASE[1], (45.0, 10.0))) / tv.UNIT_KM
    assert cov["has_trip"] and abs(cov["travel"] - want) < 1e-9
    fx = nl.upcoming(w.s, w.store, TICK, nts.OPEN).filter(pl.col("match_id") == m)
    base_row = fx.row(0, named=True)
    run = w.s.get(models.ModelRun, served)
    assert run is not None
    m_s = ns.matrix(nl.load(w.store, run), base_row, MONDAY, 150)
    np.testing.assert_allclose(got["served"].matrix, m_s.ravel(), atol=1e-12)
    m_t = ns.matrix(travel_post(), {**base_row, "travel": cov["travel"]}, MONDAY, 150)
    np.testing.assert_allclose(got["travel"].matrix, m_t.ravel(), atol=1e-12)
    assert abs(got["served"].p_home + got["served"].p_draw + got["served"].p_away - 1) < 1e-9
    assert shadow(w, TICK + timedelta(hours=1)).written == {}  # once


def test_no_pair_without_a_passing_travel_refit_of_the_same_served_one(world: World) -> None:
    w = world
    target(w)
    served = w.refit(MONDAY)
    assert shadow(w, TICK).no_pair == 1  # no travel refit
    add_travel(w, MONDAY, served, status="failed")
    assert shadow(w, TICK).no_pair == 1
    add_travel(w, MONDAY, served + 99)  # beside another served refit
    assert shadow(w, TICK).no_pair == 1
    S = models.NationalShadow
    assert w.s.scalars(select(S)).first() is None


def test_an_older_pair_is_used_only_while_current_and_never_one_from_the_future(
    world: World, tmp_path: Path
) -> None:
    w = world
    m = target(w)
    old = w.refit(MONDAY - timedelta(days=7))
    add_travel(w, MONDAY - timedelta(days=7), old)
    later = TICK + timedelta(minutes=30)
    s2 = w.refit(later)  # as of after the tick: never read
    add_travel(w, later, s2)
    assert shadow(w, TICK).written == {"T-24h": 1}
    assert {r.model_run_id for r in rows(w, m).values()} >= {old}
    w2 = World(tmp_path / "b")
    m2 = w2.match(KICK, 1, 2)
    stale = w2.refit(MONDAY - timedelta(days=14))
    add_travel(w2, MONDAY - timedelta(days=14), stale)
    rep = nts.run(w2.s, w2.store, TICK)
    assert rep.no_pair == 1 and rows(w2, m2) == {}


def test_kickoffs_before_the_window_opens_get_no_pair(world: World, monkeypatch: Any) -> None:
    monkeypatch.setattr(tl, "opens", lambda: KICK + timedelta(days=1))
    w = world
    target(w)
    served = w.refit(MONDAY)
    add_travel(w, MONDAY, served)
    assert shadow(w, TICK).written == {}


def test_bases_use_only_matches_final_by_the_matchs_monday(world: World) -> None:
    w = world
    m = target(w)
    # side 1 hosts twice elsewhere in the match's own week: not part of its base yet
    for d in (0, 1):
        x = w.match(MONDAY + timedelta(hours=12 + d), 1, 4, status="FT", score=(0, 0))
        w.where[x] = (10.0, 100.0)  # type: ignore[attr-defined]
    served = w.refit(MONDAY)
    add_travel(w, MONDAY, served)
    shadow(w, TICK)
    cov = rows(w, m)["travel"].covariates
    want = (tv.km(BASE[2], (45.0, 10.0)) - tv.km(BASE[1], (45.0, 10.0))) / tv.UNIT_KM
    assert abs(cov["travel"] - want) < 1e-9


def test_the_shadow_runs_without_the_model_group() -> None:
    code = (
        "import sys\n"
        "from adatta.sim import national_travel_shadow\n"
        "bad = [m for m in ('pymc', 'pytensor', 'jax', 'numpyro', 'arviz') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


# ---------------------------------------------------------------------------- the refits


def test_travel_refits_follow_passing_served_refits_and_their_data(
    world: World, monkeypatch: Any, tmp_path: Path
) -> None:
    w = world
    early = w.refit(tl.opens() - timedelta(days=14))  # before the lead: never due
    a = w.refit(MONDAY - timedelta(days=7))
    w.refit(MONDAY, status="failed")
    assert early and tl.due(w.s, MONDAY + timedelta(days=1)) == [MONDAY - timedelta(days=7)]
    with pytest.raises(SystemExit):
        tl.refit(w.s, w.store, MONDAY, now=MONDAY + timedelta(days=1))  # served failed

    seen: dict[str, Any] = {}

    def fake_fit(store: Any, tg: pl.DataFrame, t: datetime, fw: float, key: str = "",
                 **more: Any) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
        seen.update(more=more, cols=tg.columns, t=t)
        return travel_post(), {"failed": [], "n_train": 2, "n_teams": 4, "n_months": 150,
                               "train_max_kickoff": "x", "seconds": 1.0, "rhat": 1.0,
                               "divergences": 0}  # fmt: skip

    monkeypatch.setattr(nt, "cached_fit", fake_fit)
    as_of = MONDAY - timedelta(days=7)
    row = tl.refit(w.s, w.store, as_of, now=MONDAY)
    assert seen["more"] == {"tau_sd": nt.TAU_SD} and "travel" in seen["cols"]
    assert seen["t"] == as_of
    assert row.status == "failed"  # the fake served refit's data hash "d" is not these data
    assert "data differ from the served refit" in row.manifest["gate_failures"]
    assert row.manifest["served_run"] == a
    assert tl.recorded(w.s, as_of) is row and tl.due(w.s, MONDAY) == []
    # with the served refit's own data hash it passes
    w2 = World(tmp_path / "c")
    s2 = w2.refit(as_of)
    tg = tv.with_travel(nt.live_targets(w2.s, w2.store, as_of, w2.champion), dict(w.where))  # type: ignore[attr-defined]
    w2.s.get(models.ModelRun, s2).data_snapshot_hash = nl.training_hash(nt.training(tg, as_of))  # type: ignore[union-attr]
    w2.s.flush()
    assert tl.refit(w2.s, w2.store, as_of, now=MONDAY).status == "ok"
    with pytest.raises(ValueError):
        tl.refit(w2.s, w2.store, MONDAY + timedelta(days=30), now=MONDAY)  # the future


def test_the_api_never_reads_the_shadow_table() -> None:
    root = Path(__file__).resolve().parents[1] / "adatta" / "api"
    for f in root.rglob("*.py"):
        src = f.read_text()
        assert "national_shadow" not in src and "NationalShadow" not in src, f
        assert "national_travel" not in src, f
