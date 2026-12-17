"""D131: club ties' trial P(advance) (adatta.sim.tie_trial)."""

from __future__ import annotations

import ast
import dataclasses
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from adatta.api import knockouts as ko
from adatta.db import models
from adatta.db.models import Base
from adatta.eval import cup_terms
from adatta.eval import knockout as kb
from adatta.features import cup_ties, knockout
from adatta.sim import tie_trial as tt

sys.path.insert(0, str(Path(__file__).parent))
from test_knockouts import T0, A, B, row  # noqa: E402

NOW = T0 - timedelta(days=3)
ET = knockout.Rule(legs=1, replay=False, extra_time=True, away_goals=knockout.NONE)
TWO = knockout.Rule(legs=2, replay=False, extra_time=True, away_goals=knockout.NONE)


def _leg(k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lam, mu = rng.gamma(20, 1.5 / 20, k), rng.gamma(20, 1.1 / 20, k)
    rho, kap = rng.normal(-0.05, 0.02, k), rng.normal(0.05, 0.02, k)
    return cup_terms.matrices(lam, mu, rho, kap, kb.MAX_GOALS), lam, mu


def _played(i: int, kind: str, home: int, away: int, kick: datetime, status: str = "NS",
            nt: tuple[int, int] | None = None) -> knockout.Played:  # fmt: skip
    return knockout.Played(i, kind, home, away, kick, status, nt, (None, None), (None, None))


def _tie(*legs: knockout.Played) -> knockout.Tie:
    return knockout.Tie(137, 2026, "Semi-finals", A, B, list(legs))


# ----------------------------------------------------------------------- the arithmetic


def test_a_single_match_is_b3_with_its_fallbacks() -> None:
    rng = np.random.default_rng(1)
    m, lam, mu = _leg(400, rng)
    one = _played(1, cup_ties.SINGLE, A, B, T0)
    p = tt.tie_prob(tt.Stage(tt.SINGLE, one, (one,)), ET, {1: (m, lam, mu)})
    ph, pd = np.tril(m, -1).sum(axis=(-2, -1)), np.trace(m, axis1=-2, axis2=-1)
    eh, ed, _ = kb.et_probs(lam, mu, 1.0)
    assert p.a == pytest.approx(ph + pd * (eh + ed * 0.5))  # kb.single's form, B3's fallbacks
    total = sum(p.path.values())
    assert total == pytest.approx(np.ones_like(p.a))  # the path covers every way through


def test_between_legs_is_b3_on_the_leg_2_matrices() -> None:
    rng = np.random.default_rng(2)
    m2, lam2, mu2 = _leg(300, rng)  # leg 2: B at home
    l1 = _played(1, cup_ties.LEG1, A, B, T0 - timedelta(days=7), "FT", (2, 1))
    l2 = _played(2, cup_ties.LEG2, B, A, T0)
    p = tt.tie_prob(tt.Stage(tt.BETWEEN, l2, (l1, l2)), TWO, {2: (m2, lam2, mu2)})
    want, _ = kb.two_legs_m(m2, 2, 1, lam2, mu2, TWO, 1.0, 0.5)
    assert p.a == pytest.approx(want)


def test_before_leg_1_averages_between_legs_over_leg_1() -> None:
    rng = np.random.default_rng(3)
    m1, lam1, mu1 = _leg(50, rng)
    m2, lam2, mu2 = _leg(50, rng)
    l1, l2 = _played(1, cup_ties.LEG1, A, B, T0), _played(2, cup_ties.LEG2, B, A, T0 + timedelta(7))
    p = tt.tie_prob(
        tt.Stage(tt.BEFORE, l1, (l1, l2)), TWO, {1: (m1, lam1, mu1), 2: (m2, lam2, mu2)}
    )
    n = m1.shape[-1]
    want = sum(m1[:, x, y] * kb.two_legs_m(m2, x, y, lam2, mu2, TWO, 1.0, 0.5)[0]
               for x in range(n) for y in range(n))  # fmt: skip
    assert p.a == pytest.approx(want)
    assert set(tt.probs(p)) == {"a", "b", "path"}


def test_the_stage_follows_the_legs() -> None:
    l1, l2 = _played(1, cup_ties.LEG1, A, B, T0), _played(2, cup_ties.LEG2, B, A, T0 + timedelta(7))
    s = tt.stage_of(_tie(l1, l2), TWO, NOW)
    assert isinstance(s, tt.Stage) and (s.stage, s.next.match_id) == (tt.BEFORE, 1)
    assert tt.stage_of(_tie(l1, l2), TWO, T0 + timedelta(hours=1)) == tt.IN_PLAY
    done1 = _played(1, cup_ties.LEG1, A, B, T0, "FT", (0, 0))
    s = tt.stage_of(_tie(done1, l2), TWO, T0 + timedelta(days=1))
    assert isinstance(s, tt.Stage) and (s.stage, s.next.match_id) == (tt.BETWEEN, 2)
    assert tt.stage_of(_tie(done1, l2), TWO, T0 + timedelta(days=8)) is None  # leg 2 under way
    away = knockout.Rule(legs=2, replay=False, extra_time=True, away_goals=knockout.AFTER_90)
    assert tt.stage_of(_tie(l1, l2), away, NOW) == tt.UNSUPPORTED
    replay = knockout.Rule(legs=1, replay=True, extra_time=True, away_goals=knockout.NONE)
    one = _played(1, cup_ties.SINGLE, A, B, T0)
    assert tt.stage_of(_tie(one), replay, NOW) == tt.UNSUPPORTED
    assert tt.stage_of(_tie(_played(1, cup_ties.LEG1, B, A, T0), l2), TWO, NOW) == tt.IRREGULAR


# ------------------------------------------------------------------- writing and showing


def _session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return Session(engine)


def test_a_row_is_written_once_per_stage_and_inputs_and_shown_as_a_trial() -> None:
    rng = np.random.default_rng(4)
    scored = {1: _leg(200, rng), 2: _leg(200, rng)}
    inputs: dict[str, Any] = {"bundle": "italy", "model_run_id": 7,
                              "as_of": "2026-11-30T00:00:00+00:00"}  # fmt: skip
    calls = []

    def scorer(_: Session, legs: Sequence[knockout.Played]
               ) -> tuple[tt.Scored, dict[str, Any]] | str:  # fmt: skip
        calls.append([p.match_id for p in legs])
        return {p.match_id: scored[p.match_id] for p in legs}, inputs

    rows = [row(1, A, B, "NS", T0), row(2, B, A, "NS", T0 + timedelta(days=21))]
    found = ko.build(rows, {7: 2026}, {}, ko.load_rules(), set())
    s = _session()
    rep = tt.run_projection(s, found, NOW, {tt.CUP: scorer})
    assert rep.written == {tt.CUP: 1} and calls == [[1, 2]]
    tt.run_projection(s, found, NOW + timedelta(hours=1), {tt.CUP: scorer})  # nothing changed
    assert s.scalar(select(func.count()).select_from(models.TieTrial)) == 1
    assert s.scalar(select(func.count()).select_from(models.MarketProjection)) == 0
    got = tt.latest(s, [1])[1]
    assert (got.stage, got.team_a, got.team_b, got.kind) == (tt.BEFORE, A, B, tt.CUP)

    q, sides, why = ko.club_going_through(found[0], NOW, tt.latest(s, [1, 2]), {})
    assert why is None and q is not None and sides == ["T10", "T20"]
    assert q.trial == tt.NOTE and q.stage == "before leg 1"
    assert q.home.p == pytest.approx(got.probs["a"][0])
    assert q.home.p + q.away.p == pytest.approx(1.0)
    assert sum(x.p for x in q.path.values()) == pytest.approx(1.0)
    assert q.extra_time and q.label == tt.LABEL
    # a round with no extra time (the Coupe de France from 2020/21) says so on the card
    no_et = dataclasses.replace(found[0], rule=dataclasses.replace(ET, legs=2, extra_time=False))
    q, _, _ = ko.club_going_through(no_et, NOW, tt.latest(s, [1, 2]), {})
    assert q is not None and not q.extra_time and q.label == tt.LABEL_NO_ET

    # leg 1 played: the stored before-leg-1 row is not shown, and a between-legs row follows
    rows = [row(1, A, B, "FT", T0), row(2, B, A, "NS", T0 + timedelta(days=21))]
    res = {1: models.MatchResult(match_id=1, home_goals_nt=1, away_goals_nt=0)}
    found = ko.build(rows, {7: 2026}, res, ko.load_rules(), set())
    later = T0 + timedelta(days=10)
    q, _, why = ko.club_going_through(found[0], later, tt.latest(s, [1, 2]), {})
    assert q is None and why == tt.NOT_YET
    tt.run_projection(s, found, later, {tt.CUP: scorer})
    q, sides, _ = ko.club_going_through(found[0], later, tt.latest(s, [1, 2]), {})
    assert q is not None and q.stage == "between legs" and sides == ["T20", "T10"]
    assert q.away.p == pytest.approx(tt.latest(s, [2])[2].probs["a"][0])  # A is leg 2's away


def test_a_leg_that_cant_be_forecast_gives_its_reason() -> None:
    rows = [row(1, A, B, "NS", T0, round_="Round of 16")]
    found = ko.build(rows, {7: 2026}, {}, ko.load_rules(), set())
    why = "Not forecast: a side is not in the italy bundle this season (principle 8)."
    rep = tt.run_projection(_session(), found, NOW, {tt.CUP: lambda _s, _l: why})
    assert rep.skipped == {why: 1} and not rep.written
    q, _, got = ko.club_going_through(found[0], NOW, {}, {1: why})
    assert q is None and got == why
    _, _, got = ko.club_going_through(found[0], T0 - timedelta(days=30), {}, {})
    assert got == tt.EARLY


# --------------------------------------------------------------------------- kept apart


def _py(*dirs: str) -> list[Path]:
    return sorted(p for d in dirs for p in Path(d).rglob("*.py"))


def _mentions(path: Path) -> bool:
    """Whether a module's code names the trial rows (comments and docstrings apart)."""
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Attribute) and n.attr in ("TieTrial", "tie_trial"):
            return True
        if isinstance(n, ast.Name) and n.id in ("TieTrial", "tie_trial"):
            return True
        if isinstance(n, ast.Import) and any("tie_trial" in a.name for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom):
            names = [n.module or "", *(a.name for a in n.names)]
            if any("tie_trial" in x or x == "TieTrial" for x in names):
                return True
    return False


ALLOWED = {"adatta/db/models.py", "adatta/sim/tie_trial.py", "adatta/cli.py",
           "adatta/api/knockouts.py", "adatta/capture/jobs.py"}  # fmt: skip


def test_only_the_trials_own_modules_read_the_table() -> None:
    """Bets, edge, the live record, the monitors, Discord and every score (O5 included) can't
    see a club tie's trial P(advance)."""
    users = {str(p) for p in _py("adatta") if _mentions(p)}
    assert users <= ALLOWED, users - ALLOWED
    assert not [p for p in _py("adatta/eval", "adatta/monitor", "adatta/edge") if _mentions(p)]


def test_the_trial_reads_no_odds_and_the_tracker_computes_nothing() -> None:
    tree = ast.parse(Path("adatta/sim/tie_trial.py").read_text())
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not used & {"OddsSnapshot", "OddsSummary", "Odds", "summary_quotes"}
    assert not used & {"log_loss", "rps", "paired", "brier", "MatchResult"}
    tree = ast.parse(Path("adatta/api/knockouts.py").read_text())
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not used & {"b3", "two_legs", "two_legs_m", "tie_prob", "run_projection", "single",
                       "before_leg1", "between_legs", "et_probs", "judge"}  # fmt: skip
