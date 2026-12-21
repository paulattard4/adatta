"""D131: Team to qualify on club knockout ties now, as a trial (docs/BEYOND_LEAGUES_PLAN.md
"Team to qualify for every knockout, sooner"). Numpy and scipy only: it runs in the capture tick.

P(advance) of side A (the home side of the single match or of leg 1) per posterior draw, from
the legs' 90' score matrices and Stage B's B3 fallbacks (extra-time goals Poisson(kappa x rate
/ 3) with kappa = 1, and a coin-flip shoot-out), with its path, by `sim.ties`' arithmetic:
- **single match:** B3's closed form;
- **between legs:** leg 1's 90' score fixed, the leg-2 matrices (B3's form on dev);
- **before leg 1:** the two legs' goal differences convolved, then the same extra time and
  shoot-out (no away goals: every written rule from 2021 has none).

The legs' matrices are the forecasts the page shows beside them:
- **domestic cups:** the served model's, as A1 scores a cup tie (the bundle's latest passing
  refit, a swapped venue scored with the sides exchanged);
- **UEFA ties:** C1 v3's, the European trial (D111).

A row is written for the tie's next leg when its stage or inputs change, from HORIZON before
that leg. Rows go to `tie_trial`, never `market_projection`, so Bets, Edge, the live record,
the monitors and Discord can't see them, and nothing scores them: the cups' test is O5
(`eval.cups_live`), first read after 2027-03-07 (D63, D135), unchanged (tests/test_tie_trial.py
holds that). Rounds with
replays or away goals, and ties a leg of which can't be forecast, get a reason, never a
filled-in number (principle 8). No odds are read (principle 1).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import FINISHED
from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.features import cup_ties, knockout
from adatta.sim import serve, ties

Arr = NDArray[np.float64]
Scored = dict[int, tuple[Arr, Arr, Arr]]  # match id -> (matrices, home rate, away rate)

CUP, UEFA = "cup", "uefa"
SINGLE, BEFORE, BETWEEN = "single", "before_leg1", "between_legs"
STAGE_TEXT = {SINGLE: "single match", BEFORE: "before leg 1", BETWEEN: "between legs"}
LABEL = "Stage B's B3 on the 90' forecasts: extra time at κ = 1 and a coin-flip shoot-out"
LABEL_NO_ET = ("Stage B's B3 on the 90' forecasts. No extra time in this round: a level "
               "match goes straight to the shoot-out, a coin flip")  # fmt: skip
NOTE = ("Trial: going through on club ties is new (D131). The cups' test is first read after "
        "7 March 2027, and once more after 15 June if it fails (D63, D135); until then it is "
        "not bet on, scored or compared.")  # fmt: skip
UEFA_NOTE = ("Trial: from the European trial model (D111) with Stage B's extra time and "
             "shoot-out; not bet on, scored or compared.")  # fmt: skip
UNSUPPORTED = ("Not forecast: this round has replays, away goals or a seeded winner, which "
               "D131's tie arithmetic does not cover.")  # fmt: skip
NO_LEG2 = "Not forecast: the second leg is not listed yet."
IRREGULAR = "Not forecast: the legs' venues don't match the tie's rule."
IN_PLAY = "Not updated in play: the next forecast follows the result."
NOT_YET = "Not projected yet: the next capture tick writes it."
EARLY = (f"Not projected yet: going through is forecast from {serve.HORIZON.days} days "
         "before the next leg.")  # fmt: skip
NO_REFIT = "No passing refit for this tie's sides yet."
NO_FIT = "No current fit of the trial European model yet."


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


@dataclass(frozen=True)
class Stage:
    stage: str  # SINGLE | BEFORE | BETWEEN
    next: knockout.Played  # the leg to play next: the row is written for it
    legs: tuple[knockout.Played, ...]  # every leg of the tie, in order

    @property
    def need(self) -> list[knockout.Played]:
        """The legs whose matrices it reads."""
        return [self.legs[-1]] if self.stage == BETWEEN else list(self.legs)


def _final(p: knockout.Played) -> bool:
    return p.status in FINISHED and p.nt is not None


def stage_of(t: knockout.Tie, rule: knockout.Rule, now: datetime) -> Stage | str | None:
    """The tie's stage now with its next leg; a reason when it can't be forecast; None when
    there is nothing left to forecast (decided, or the last leg under way)."""
    if rule.level != knockout.PENALTIES:
        return UNSUPPORTED
    if rule.legs == 1:
        lead = t.matches[0]
        if _final(lead) or _utc(lead.kickoff) <= now:
            return None
        if rule.replay:
            return UNSUPPORTED
        return Stage(SINGLE, lead, (lead,)) if lead.home == t.a else IRREGULAR
    if rule.away_goals != knockout.NONE:
        return UNSUPPORTED
    l1, l2 = t.first(cup_ties.LEG1), t.first(cup_ties.LEG2)
    if l1 is None:
        return None
    if l2 is None:
        return NO_LEG2
    if (l1.home, l1.away, l2.home, l2.away) != (t.a, t.b, t.b, t.a):
        return IRREGULAR
    if _final(l2) or _utc(l2.kickoff) <= now:
        return None
    if _final(l1):
        return Stage(BETWEEN, l2, (l1, l2))
    if _utc(l1.kickoff) <= now:
        return IN_PLAY
    return Stage(BEFORE, l1, (l1, l2))


def tie_prob(s: Stage, rule: knockout.Rule, scored: Scored) -> ties.TieProb:
    """P(A advances) per draw. Each leg's matrices are [listed home goals, listed away goals]
    with the listed sides' rates: leg 1 and the single match have A at home, leg 2 B."""
    if s.stage == SINGLE:
        m, lam, mu = scored[s.next.match_id]
        return ties.single(m, lam, mu, rule.extra_time)
    l1, l2 = s.legs
    m2, lam2, mu2 = scored[l2.match_id]
    if s.stage == BETWEEN:
        assert l1.nt is not None
        return ties.between_legs(m2, l1.nt[0], l1.nt[1], lam2, mu2, rule.extra_time)
    m1 = scored[l1.match_id][0]
    return ties.before_leg1(m1, m2, lam2, mu2, rule.extra_time)


def _stat(x: Arr) -> list[float]:
    lo, hi = np.quantile(x, serve.INTERVAL)
    return [float(np.clip(x.mean(), 0, 1)), float(np.clip(lo, 0, 1)), float(np.clip(hi, 0, 1))]


def probs(p: ties.TieProb) -> dict[str, Any]:
    """Side A's and B's P(advance) and the path (mean, 5th, 95th percentile)."""
    return {"a": _stat(p.a), "b": _stat(1 - p.a),
            "path": {f"{s}_{h}": _stat(x) for (s, h), x in p.path.items()}}  # fmt: skip


# ------------------------------------------------------------------------------ scoring

Scorer = Callable[[Session, Sequence[knockout.Played]], tuple[Scored, dict[str, Any]] | str]


class CupScorer:
    """Domestic cup legs from the served model, as A1 scores them (serve.cup_ties)."""

    def __init__(self, store: RawStore, now: datetime, cups: dict[int, str],
                 bundles: dict[str, list[int]], runs: dict[str, models.ModelRun],
                 max_goals: int, walk: Any = None,
                 loader: Callable[[RawStore, models.ModelRun], serve.Refit] = serve.load_refit,
                 ) -> None:  # fmt: skip
        self.store, self.now, self.cups, self.bundles = store, now, cups, bundles
        self.runs, self.max_goals, self.walk, self.loader = runs, max_goals, walk, loader
        self._loaded: dict[int, serve.Refit] = {}

    def __call__(self, session: Session, legs: Sequence[knockout.Played]
                 ) -> tuple[Scored, dict[str, Any]] | str:  # fmt: skip
        got = serve.cup_ties(session, self.cups, self.bundles, [p.match_id for p in legs])
        by = {c.match_id: c for c in got}
        fx = []
        for p in legs:
            c = by.get(p.match_id)
            if c is None or c.fixture is None:
                return c.reason if c is not None and c.reason else NOT_YET
            fx.append(c.fixture)
        bundle = self.cups[by[legs[0].match_id].cup_id]
        run = self.runs.get(bundle)
        if run is None or run.as_of is None:
            return NO_REFIT
        if run.model_run_id not in self._loaded:
            refit = self.loader(self.store, run)
            if _utc(refit.as_of) > self.now:
                raise ValueError(f"refit {run.model_run_id} is from the future")  # never leak
            self._loaded[run.model_run_id] = refit
        r = self._loaded[run.model_run_id]
        out = serve.fixture_scored(r.draws, r.fd, fx, self.max_goals, self.walk)
        inputs = {"bundle": bundle, "model_run_id": run.model_run_id,
                  "as_of": _utc(r.as_of).isoformat()}  # fmt: skip
        return {p.match_id: x for p, x in zip(legs, out, strict=True)}, inputs


class UefaScorer:
    """UEFA legs from C1 v3, the European trial (`uefa_trial`): its scope, fit and refits."""

    def __init__(self, session: Session, store: RawStore, now: datetime,
                 strengths: Any = None) -> None:  # fmt: skip
        from adatta.model import continental_live as cl

        self.store, self.now, self._strengths = store, now, strengths
        self.fit, _ = cl.latest(session, now)
        self._post: dict[str, Any] | None = None
        self._st: Any = None

    def __call__(self, session: Session, legs: Sequence[knockout.Played]
                 ) -> tuple[Scored, dict[str, Any]] | str:  # fmt: skip
        from adatta.eval import cup_terms
        from adatta.model import continental as ct
        from adatta.model import continental_live as cl
        from adatta.sim import uefa_trial as ut

        M = models.Match
        scoped = ut.scope(session, [M.match_id.in_([p.match_id for p in legs])])
        fixtures = []
        for p in legs:
            s = scoped.get(p.match_id)
            if s is None or s.fixture is None:
                return s.reason if s is not None and s.reason else NOT_YET
            fixtures.append(s.fixture)
        if not ut.current(self.fit, self.now) or self.fit is None or self.fit.as_of is None:
            return NO_FIT
        if self._st is None:
            self._st = (self._strengths or ut.Strengths)(session, self.store, self.now)
        refits: dict[str, Any] = {}
        for f in fixtures:
            for side in (f.home, f.away):
                run = self._st.run(side.bundle)
                if run is None or run.as_of is None:
                    return NO_REFIT
                refits[side.bundle] = {"model_run_id": run.model_run_id,
                                       "as_of": _utc(run.as_of).isoformat()}  # fmt: skip
        if ut.inputs_as_of(self.fit.as_of, refits) > self.now:
            raise ValueError("a trial forecast's fit or refit is from the future")  # never leak
        if self._post is None:
            self._post = cl.load(self.store, self.fit)
        post, out = self._post, {}
        for p, f in zip(legs, fixtures, strict=True):
            euro = ut.gap(post, f.home.team, f.away.team, f.season)
            home, away = self._st.side(f.home), self._st.side(f.away)
            lam, mu, rho, kap = ut.rates(post, f.home.bundle, f.away.bundle, f.neutral, f.phase,
                                         home, away, euro)  # fmt: skip
            out[p.match_id] = (cup_terms.matrices(lam, mu, rho, kap, ct.MAX_GOALS), lam, mu)
        inputs = {"fit": self.fit.model_run_id, "fit_as_of": _utc(self.fit.as_of).isoformat(),
                  "refits": refits}  # fmt: skip
        return out, inputs


# ------------------------------------------------------------------------------ writing


def latest(session: Session, ids: Sequence[int]) -> dict[int, models.TieTrial]:
    """Per match, its newest trial row."""
    T = models.TieTrial
    out: dict[int, models.TieTrial] = {}
    ids = list(ids)
    for i in range(0, len(ids), 500):
        for r in session.scalars(select(T).where(T.match_id.in_(ids[i : i + 500]))
                                 .order_by(T.generated_at, T.tie_trial_id)):  # fmt: skip
            out[r.match_id] = r
    return out


@dataclass
class Report:
    written: Counter[str] = field(default_factory=Counter)  # kind -> ties
    skipped: Counter[str] = field(default_factory=Counter)  # reason -> ties
    problems: list[str] = field(default_factory=list)


def run_projection(session: Session, found: Sequence[Any], now: datetime,
                   scorers: dict[str, Scorer]) -> Report:  # fmt: skip
    """Write a row for every open club tie (the knockout tracker's `Found`, kind cup or uefa)
    whose next leg is within HORIZON and whose stage or inputs changed. Idempotent."""
    report = Report()
    todo = []
    for f in found:
        if f.comp.kind not in scorers or f.rule is None or f.done:
            continue
        s = stage_of(f.tie, f.rule, now)
        if not isinstance(s, Stage):
            if s is not None:
                report.skipped[s] += 1
            continue
        if _utc(s.next.kickoff) > now + serve.HORIZON:
            continue
        todo.append((f, s))
    have = latest(session, [s.next.match_id for _, s in todo])
    for f, s in todo:
        got = scorers[f.comp.kind](session, s.need)
        if isinstance(got, str):
            report.skipped[got] += 1
            continue
        scored, inputs = got
        prev = have.get(s.next.match_id)
        if prev is not None and prev.stage == s.stage and prev.inputs == inputs:
            continue
        p = tie_prob(s, f.rule, scored)
        session.add(models.TieTrial(
            match_id=s.next.match_id, generated_at=now, kind=f.comp.kind, stage=s.stage,
            team_a=f.tie.a, team_b=f.tie.b, inputs=inputs, probs=probs(p)))  # fmt: skip
        report.written[f.comp.kind] += 1
    session.flush()
    return report


def run(session: Session, store: RawStore, bundles: dict[str, list[int]], model_name: str,
        max_goals: int, now: datetime | None = None, walk: Any = None) -> Report:  # fmt: skip
    """The capture tick's step: the tracker's ties, then `run_projection`."""
    from adatta.api import knockouts as ko
    from adatta.api import views as v
    from adatta.eval import more_cups

    now = now or datetime.now(UTC)
    ctx = v.Context(bundles=bundles, model_name=model_name, max_goals=max_goals, store=store)
    found = ko.load(session, ctx, now)
    runs, _ = serve.latest_refits(session, now, model_name)  # the projector reports problems
    cups = cup_ties.cup_bundles() | more_cups.served()
    scorers: dict[str, Scorer] = {
        CUP: CupScorer(store, now, cups, bundles, runs, max_goals, walk),
        UEFA: UefaScorer(session, store, now),
    }
    return run_projection(session, found, now, scorers)
