"""D111: trial forecasts of UEFA club matches (docs/BEYOND_LEAGUES_PLAN.md "Trial European
forecasts on the dashboard"). Numpy only: it runs inside the capture tick.

The model is C1 v3 (D112): not promoted, since C1 failed the UEFA holdout on draws and this
version is judged by O4. Its forecasts are shown with a "Trial" mark and go to their own table
(`uefa_trial`), never `market_projection`, so Bets, Edge, the live record, the monitors and
Discord can't see them, and nothing scores them before O4 is read (tests/test_uefa_trial.py
holds that).

A match is forecast when its clubs play in two different bundles of the 13 and its round is
classed. Each side's strength is its bundle's latest passing refit, as league matches use; the
common scale and each club's European offset are the latest passing fit's
(`adatta.model.continental_live`), at most MAX_AGE old. Anything missing gives a reason, never
a filled-in forecast (principle 8). No odds are read (principle 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import func, select, union_all
from sqlalchemy.orm import Session

from adatta.adapters.normalize import SOURCE_ID
from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.model import continental as ct
from adatta.model import continental_live as cl
from adatta.model import continental_v3 as v3
from adatta.sim import complete, derived, serve

Arr = NDArray[np.float64]

NOTE = "Not proven: an earlier version of this model failed its test on draws."
MAX_AGE = timedelta(days=56)  # a fit serves this long after its as-of (two grid steps)
SHOWN_GOALS = 6  # the stored matrix, as the match page shows it
SUPER_CUP = 531  # D130: the UEFA Super Cup, a one-match final between two clubs of the 13
LEAGUES = (*(int(x) for x in ct.COMPS), SUPER_CUP)

NO_FIT = "No current fit of the trial European model yet."
NOT_YET = "Not projected yet: the next capture tick writes it."
MISSED = "No trial forecast was made before kickoff."
EARLY = f"Not projected yet: forecasts start {serve.HORIZON.days} days before kickoff."
SAME = ("Not forecast: both clubs play in one country's leagues, and the trial model rates "
        "matches between countries.")  # fmt: skip
SWAPPED = "Not forecast: the listed away side is at its own ground (swapped venue)."


def outside(names: list[str]) -> str:
    who = " and ".join(names)
    return (
        f"Not forecast: {who} {'is' if len(names) == 1 else 'are'} outside the leagues we forecast."
    )


def pending(names: list[str], countries: list[str]) -> str:
    """D136: clubs of served Phase 1a leagues, which C1 wide rates once it passes its tests."""
    who, where = " and ".join(names), " and ".join(sorted({country(c) for c in countries}))
    return (f"Not forecast yet: the European model is being extended to clubs from {where} "
            f"(D136); {who} {'is' if len(names) == 1 else 'are'} forecast once that passes its "
            "tests.")  # fmt: skip


def wide_groups(session: Session, season: int) -> dict[int, str]:
    """Team -> the D136 group (a served Phase 1a top flight) it plays in that season."""
    from adatta.model import continental_wide as cw

    grp = {name: [lg] for name, (_, lg) in cw.groups().items()}
    return {t: g for t, (g, _) in plays_in(session, grp, season).items()}


def country(group: str) -> str:
    return group.replace("_", " ").title()


@dataclass(frozen=True)
class Side:
    team: int
    bundle: str
    league: int  # provider id of the league it plays in this season


@dataclass(frozen=True)
class Fixture:
    match_id: int
    kickoff: datetime
    home: Side
    away: Side
    neutral: bool
    phase: str
    season: int


@dataclass(frozen=True)
class Scoped:
    fixture: Fixture | None
    reason: str | None  # why it is not forecast (fixture None)


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)  # milestone -> matches
    no_refit: int = 0  # forecastable matches with no current fit or side refit
    problems: list[str] = field(default_factory=list)


# -------------------------------------------------------------------------------- scope


def plays_in(session: Session, every: dict[str, list[int]], season: int
             ) -> dict[int, tuple[str, int]]:  # fmt: skip
    """Team -> (bundle, league) that season, as `serve.team_leagues` on each bundle, in one
    query of counts."""
    M, S, C = models.Match, models.Season, models.Competition
    refs = [str(x) for ls in every.values() for x in ls]
    count: dict[tuple[int, int], int] = {}
    sides = [select(t.label("team"), C.source_ref.label("league"), func.count().label("n"))
             .join(S, S.season_id == M.season_id)
             .join(C, C.competition_id == S.competition_id)
             .where(C.source_id == SOURCE_ID, C.source_ref.in_(refs), S.year == season)
             .group_by(t, C.source_ref)
             for t in (M.home_team_id, M.away_team_id)]  # fmt: skip
    for row in session.execute(union_all(*sides)):
        key = (int(row[0]), int(row[1]))
        count[key] = count.get(key, 0) + int(row[2])
    out: dict[int, tuple[str, int]] = {}
    for b, ls in every.items():
        best: dict[int, tuple[int, int]] = {}
        for (team, league), n in sorted(count.items()):
            if league in ls and (team not in best or n > best[team][1]):
                best[team] = (league, n)
        out |= {team: (b, league) for team, (league, _) in best.items()}
    return out


def scope(session: Session, where: list[Any]) -> dict[int, Scoped]:
    """Per UEFA club match: its fixture, or why it is not forecast. Called-off ones are left
    out."""
    from adatta.features import neutral

    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    rows = [r for r in session.execute(
        select(M, C.source_ref, S.year).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.is_national.is_(False),
               C.source_ref.in_([str(x) for x in LEAGUES]), *where)
        .order_by(M.kickoff_time, M.match_id)
    ).all() if r[0].status not in serve.NO_MATCH]  # fmt: skip
    if not rows:
        return {}
    every = ct.bundles()
    plays: dict[int, dict[int, tuple[str, int]]] = {}
    for year in {int(r[2]) for r in rows}:
        plays[year] = plays_in(session, every, year)
    roles = neutral.venue_roles(session, [r[0] for r in rows],
                                ct.league_competition_ids(session, every), neutral.load_rules(),
                                {r[0].season_id: int(r[1]) for r in rows})  # fmt: skip
    role = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
    teams = {t for r in rows for t in (r[0].home_team_id, r[0].away_team_id)}
    name = {int(i): str(n) for i, n in session.execute(
        select(T.team_id, T.name).where(T.team_id.in_(teams)))}  # fmt: skip
    out: dict[int, Scoped] = {}
    wide: dict[int, dict[int, str]] = {}  # D136's groups, read only when a club is outside
    for m, _, year in rows:
        tl, h, a = plays[int(year)], m.home_team_id, m.away_team_id
        phase = ct.phase_of(m.round)
        missing = [t for t in (h, a) if t not in tl]
        why = None
        if missing:
            if int(year) not in wide:
                wide[int(year)] = wide_groups(session, int(year))
            later = [wide[int(year)].get(t) for t in missing]
            never = [name[t] for t, g in zip(missing, later, strict=True) if not g]
            why = (outside(never) if never  # D136 covers the others; these, never
                   else pending([name[t] for t in missing], [g for g in later if g]))  # fmt: skip
        elif tl[h][0] == tl[a][0]:
            why = SAME
        elif phase is None:
            why = f"Not forecast: round {m.round!r} is not one the trial model knows."
        elif role.get(m.match_id) == "swapped":
            why = SWAPPED
        if why is not None or phase is None:
            out[m.match_id] = Scoped(None, why)
            continue
        out[m.match_id] = Scoped(
            Fixture(m.match_id, ct._utc(m.kickoff_time), Side(h, *tl[h]), Side(a, *tl[a]),
                    role.get(m.match_id) == "neutral", phase, int(year)), None)  # fmt: skip
    return out


# ----------------------------------------------------------------------------- forecast


def gap(post: dict[str, Any], home: int, away: int, season: int) -> Arr | float:
    """The clubs' European offsets, home less away (C1 v3, D112); 0 from a C1 v2 fit."""
    if "u" not in post:
        return 0.0
    return v3.offset(post, home, season) - v3.offset(post, away, season)


def rates(post: dict[str, Any], bundle_home: str, bundle_away: str, neutral: bool,
          phase: str, home: dict[str, Any], away: dict[str, Any],
          euro: Arr | float = 0.0) -> tuple[Arr, Arr, Arr, Arr]:  # fmt: skip
    """(lam, mu, rho, kappa) per draw, as `matrices` scores them (D131's extra time reads
    the rates)."""
    bi = {b: i for i, b in enumerate(ct.BUNDLE_ORDER)}
    dq = post["Q"][:, bi[bundle_home]] - post["Q"][:, bi[bundle_away]] + euro
    ah, dh = np.asarray(home["att"]), np.asarray(home["def"])
    aa, da = np.asarray(away["att"]), np.asarray(away["def"])
    lam = np.exp(post["c"] + post["h"] * (1 - float(neutral)) + ah - da + dq)
    mu = np.exp(post["c"] + aa - dh - dq)
    rho = post["rho_u"][:, ct.PHASES.index(phase)]
    return lam, mu, rho, np.asarray(home["kappa"])


def matrices(post: dict[str, Any], bundle_home: str, bundle_away: str, neutral: bool,
             phase: str, home: dict[str, Any], away: dict[str, Any],
             euro: Arr | float = 0.0) -> Arr:  # fmt: skip
    """(draws, n, n) score matrices: draw k of the fit with draw k of both sides, as
    `continental.predict` (acceptance 1 holds them equal). `euro` is the clubs' `gap`."""
    from adatta.eval import cup_terms

    lam, mu, rho, kappa = rates(post, bundle_home, bundle_away, neutral, phase, home, away, euro)
    return cup_terms.matrices(lam, mu, rho, kappa, ct.MAX_GOALS)


def _stat(x: Arr) -> list[float]:
    lo, hi = np.quantile(x, serve.INTERVAL)
    return [float(x.mean()), float(lo), float(hi)]


def selections(m: Arr) -> list[list[Any]]:
    """[market, line, selection, mean, 5th, 95th]: 1X2, over/under, both teams to score and
    correct score (D111 choice 1 (a))."""
    got = dict(serve.market_draws(m))
    # D158: every derived market and the half-time ones (pooled share), not checked
    got |= {k: np.asarray(x) for k, x in derived.probs(m).items()}
    got |= complete.half(m, complete.DEFAULT)
    return [[k[0], k[1], k[2], *_stat(x)] for k, x in got.items()]


def shown(m: Arr) -> dict[str, Any]:
    """The score matrix as the match page shows it."""
    k = SHOWN_GOALS + 1
    cells = [[_stat(m[:, i, j]) for j in range(k)] for i in range(k)]
    return {"cells": cells, "rest": _stat(1.0 - m[:, :k, :k].sum(axis=(1, 2)))}


class Strengths:
    """Each side's strength from its bundle's latest passing refit, loaded once."""

    def __init__(self, session: Session, store: RawStore, now: datetime) -> None:
        from adatta.eval import harness
        from adatta.model.backtest import production_spec
        from adatta.sim import c2_serve

        name = production_spec(harness.load_config()).model_name
        self.store, self._loaded = store, dict[str, Any]()
        self.five, _ = serve.latest_refits(session, now, name)
        self.c2, _ = c2_serve.latest(session, now, c2_serve.C2)

    def run(self, bundle: str) -> models.ModelRun | None:
        return self.five.get(bundle) or self.c2.get(bundle)

    def side(self, s: Side) -> dict[str, Any]:
        from adatta.model import c2_live

        run = self.run(s.bundle)
        if run is None:
            raise KeyError(s.bundle)
        five = s.bundle in self.five
        if s.bundle not in self._loaded:
            load: Any = serve.load_refit if five else c2_live.load
            self._loaded[s.bundle] = load(self.store, run)
        got = self._loaded[s.bundle]
        return cl.five_side(got, s.team, s.league) if five else ct.c2_side(got, s.team, s.league)


# ------------------------------------------------------------------------------- writing


def stored(session: Session, ids: list[int]) -> dict[int, list[models.UefaTrial]]:
    """Per match, its trial forecasts, oldest first."""
    U = models.UefaTrial
    out: dict[int, list[models.UefaTrial]] = {}
    for i in range(0, len(ids), 500):
        for r in session.scalars(select(U).where(U.match_id.in_(ids[i : i + 500]))
                                 .order_by(U.generated_at, U.uefa_trial_id)):  # fmt: skip
            out.setdefault(r.match_id, []).append(r)
    return out


def current(run: models.ModelRun | None, now: datetime) -> bool:
    return run is not None and run.as_of is not None and now - ct._utc(run.as_of) <= MAX_AGE


def inputs_as_of(fit_as_of: datetime, refits: dict[str, Any]) -> datetime:
    """The newest as-of among a forecast's fit and its two sides' refits."""
    return max(ct._utc(fit_as_of),
               *(ct._utc(datetime.fromisoformat(r["as_of"])) for r in refits.values()))  # fmt: skip


def run_projection(session: Session, store: RawStore, now: datetime | None = None,
                   strengths: Any = Strengths) -> Report:  # fmt: skip
    """Write the due milestones of every forecastable UEFA match in the horizon: the usual
    ones, and a fresh forecast when a newer fit or refit passes (as D41), or another fit of
    the same date (a new model version). Idempotent."""
    now = now or datetime.now(UTC)
    report, M = Report(), models.Match
    fit, report.problems = cl.latest(session, now)
    if fit is None:  # nothing is forecast before the first fit
        return report
    scoped = scope(session, [M.kickoff_time > now, M.kickoff_time <= now + serve.HORIZON])
    fixtures = [s.fixture for s in scoped.values() if s.fixture is not None]
    if not fixtures:
        return report
    have = stored(session, [f.match_id for f in fixtures])
    st = strengths(session, store, now)
    post: dict[str, Any] | None = None
    for f in fixtures:
        rows = have.get(f.match_id, [])
        done = {r.milestone for r in rows}
        runs = {s: st.run(side.bundle) for s, side in (("home", f.home), ("away", f.away))}
        due = serve.due_milestones(f.kickoff, now, done)
        ready = current(fit, now) and all(r is not None and r.as_of for r in runs.values())
        if not ready:
            report.no_refit += bool(due)
            continue
        assert fit.as_of is not None
        refits = {s: {"bundle": side.bundle, "model_run_id": r.model_run_id,
                      "as_of": ct._utc(r.as_of).isoformat()}
                  for s, side, r in (("home", f.home, runs["home"]),
                                     ("away", f.away, runs["away"]))
                  if r is not None and r.as_of is not None}  # fmt: skip
        newest = inputs_as_of(fit.as_of, refits)
        if newest > now:
            raise ValueError("a trial forecast's fit or refit is from the future")  # never leak
        if not due and rows:
            used = max(inputs_as_of(r.fit_as_of, r.refits) for r in rows)
            label = serve.refit_label(newest)
            refitted = rows[-1].model_run_id != fit.model_run_id
            if (newest > used or refitted) and label not in done:
                due = [label]
        if not due:
            continue
        if post is None:
            post = cl.load(store, fit)
        m = matrices(post, f.home.bundle, f.away.bundle, f.neutral, f.phase, st.side(f.home),
                     st.side(f.away), gap(post, f.home.team, f.away.team, f.season))  # fmt: skip
        sels, mat = selections(m), shown(m)
        for ms in due:
            report.written[ms] = report.written.get(ms, 0) + 1
            session.add(models.UefaTrial(
                match_id=f.match_id, milestone=ms, generated_at=now,
                model_run_id=fit.model_run_id, fit_as_of=fit.as_of, refits=refits,
                selections=sels, matrix=mat))  # fmt: skip
    session.flush()
    return report


def reason(s: Scoped | None, kickoff: datetime, fit: models.ModelRun | None, now: datetime
           ) -> str | None:  # fmt: skip
    """Why a match has no trial forecast."""
    if s is not None and s.reason is not None:
        return s.reason
    if kickoff <= now:
        return MISSED
    if kickoff > now + serve.HORIZON:
        return EARLY
    return NOT_YET if current(fit, now) else NO_FIT
