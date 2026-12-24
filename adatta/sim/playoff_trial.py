"""D129: trial forecasts of play-offs between two modelled sides (docs/BEYOND_LEAGUES_PLAN.md
"Play-offs between two modelled sides"). Numpy only: it runs inside the capture tick.

The model is unchanged, as A1 serves cup ties: a play-off match between two sides of one
fit is scored as a league fixture of the listed home side's league that season (a "swapped"
venue, the listed away side at its own ground, with the sides exchanged), from
- the five bundles: the bundle's latest passing weekly refit, the served model's own;
- a served baseline league (C2, Phase 6 waves A and B): its bundle's latest passing Phase 1a
  refit, a point forecast with no interval, where both sides are in that fit's leagues;
- a play-off competition stored apart from its league (D155: Serie C's promotion play-offs
  and play-out, `apart` in config/playoff_rules.yml): its league's bundle, as the baseline
  leagues, once that bundle is served. Its own population and look (O50), not D129's.

Its forecasts are shown with a "Trial" mark and go to their own table (`playoff_trial`),
never `market_projection`, so Bets, Edge, the live record, the monitors and Discord can't see
them, and nothing scores them before the look after the 2026/27 play-offs
(config/playoffs_live_gate.yml; tests/test_playoff_trial.py holds that). Anything missing
gives a reason, never a filled-in forecast (principle 8). No odds are read (principle 1).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import SOURCE_ID
from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.features.playoff_apart import apart, regular_leagues
from adatta.sim import complete, derived, serve

Arr = NDArray[np.float64]

FIVE = "bundles"  # the family of the five bundles' full model
# the baseline families in the trial's registered population (config/playoffs_live_gate.yml:
# C2 and Phase 6 waves A and B); the women's club leagues (D119), served later, are not in it
TRIAL_FAMILIES = ("c2", "p6a", "p6b")
NOTE = ("Trial: play-off forecasts are new and are read once after the 2026/27 play-offs "
        "(D129); until then they are not bet on, scored or compared.")  # fmt: skip
SHOWN_GOALS = 6
OTHER_LEAGUE = "Not forecast: a play-off against a side from another league."
NO_REFIT = "No passing refit for this play-off's leagues yet."
NOT_YET = "Not projected yet: the next capture tick writes it."
MISSED = "No trial forecast was made before kickoff."
EARLY = f"Not projected yet: forecasts start {serve.HORIZON.days} days before kickoff."
PLAYOFF_REASONS = ("A play-off against a side from another league.",
                   "A play-off tie, not a league match.", "Not a league match.")  # fmt: skip


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo is not None else t.replace(tzinfo=UTC)


@dataclass(frozen=True)
class Fixture:
    fx: serve.Fixture  # league_id: the league it is scored as; swapped as served cup ties
    family: str  # FIVE or a baseline family's name
    bundle: str

    @property
    def match_id(self) -> int:
        return self.fx.match_id


@dataclass(frozen=True)
class Scoped:
    fixture: Fixture | None
    reason: str | None  # why it is not forecast (fixture None)


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)  # milestone -> matches
    no_refit: int = 0
    problems: list[str] = field(default_factory=list)


# -------------------------------------------------------------------------------- scope


def _five_regular(_: int, rnd: str) -> bool:
    return rnd.startswith("Regular Season")


def _candidates(session: Session, five: dict[str, list[int]], where: list[Any]
                ) -> list[tuple[Any, str, str, list[int], Callable[[int, str], bool]]]:  # fmt: skip
    """(match row, family, bundle, the bundle's fitted leagues, regular-round test) for each
    play-off match of a five-bundle league or a served baseline bundle's league."""
    from adatta.eval import c2
    from adatta.sim import c2_serve as cs

    M, S, C = models.Match, models.Season, models.Competition
    out: list[tuple[Any, str, str, list[int], Callable[[int, str], bool]]] = []
    of = {lg: b for b, ls in five.items() for lg in ls}
    rows = session.execute(
        select(M, C.source_ref, S.year).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in of]), *where)
        .order_by(M.kickoff_time, M.match_id)
    ).all()  # fmt: skip
    out += [(r, FIVE, of[int(r[1])], five[of[int(r[1])]], _five_regular) for r in rows
            if not _five_regular(0, r[0].round or "")]  # fmt: skip
    for fam in cs.families():
        if fam.name not in TRIAL_FAMILIES:
            continue
        conf, bundle_of, _ = fam.served(session)
        served = sorted(set(bundle_of.values()))
        if not served:
            continue
        league_b = {lg: b for b in served for lg in conf.bundles[b]}
        raw = cs._rows(session, sorted(league_b), where)
        if not raw:
            continue
        scoped = cs.scope(session, raw, conf)

        classes: dict[int, dict[str, str]] = {int(k): dict(x) for k, x in conf.rounds.items()}

        def regular(lg: int, rnd: str, classes: dict[int, dict[str, str]] = classes) -> bool:
            return classes.get(lg, {}).get(c2.family(rnd)) == "regular"

        want = {mid for mid, s in scoped.items() if s.reason in PLAYOFF_REASONS}
        if not want:
            continue
        rows = session.execute(
            select(M, C.source_ref, S.year).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id).where(M.match_id.in_(want))
            .order_by(M.kickoff_time, M.match_id)
        ).all()  # fmt: skip
        out += [(r, fam.name, league_b[int(r[1])], list(conf.bundles[league_b[int(r[1])]]),
                 regular) for r in rows]  # fmt: skip
    out += _apart_candidates(session, where)
    return out


Candidate = tuple[Any, str, str, list[int], Callable[[int, str], bool]]


def _apart_candidates(session: Session, where: list[Any]) -> list[Candidate]:
    """D155: each match of a play-off competition stored apart whose bundle is served."""
    from adatta.eval import c2
    from adatta.sim import c2_serve as cs

    M, S, C = models.Match, models.Season, models.Competition
    fams = {f.name: f for f in cs.families()}
    out: list[Candidate] = []
    for comp, a in sorted(apart().items()):
        fam = fams.get(a.family)
        if fam is None:
            continue
        conf, bundle_of, _ = fam.served(session)
        if a.bundle not in set(bundle_of.values()):
            continue  # nothing is forecast before the bundle is served
        classes: dict[int, dict[str, str]] = {int(k): dict(x) for k, x in conf.rounds.items()}

        def regular(lg: int, rnd: str, classes: dict[int, dict[str, str]] = classes) -> bool:
            return classes.get(lg, {}).get(c2.family(rnd)) == "regular"

        rows = session.execute(
            select(M, C.source_ref, S.year).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .where(C.source_id == SOURCE_ID, C.source_ref == str(comp), *where)
            .order_by(M.kickoff_time, M.match_id)
        ).all()  # fmt: skip
        out += [(r, fam.name, a.bundle, list(conf.bundles[a.bundle]), regular) for r in rows]
    return out


def scope(session: Session, five: dict[str, list[int]], where: list[Any]) -> dict[int, Scoped]:
    """Per play-off match of a modelled league: its fixture (both sides play a league of the
    one fit that season), or why it is not forecast. Called-off ones are left out."""
    from adatta.features import neutral
    from adatta.model import continental as ct

    cands = [c for c in _candidates(session, five, where) if c[0][0].status not in serve.NO_MATCH]
    if not cands:
        return {}
    every = {b: ls for _, _, b, ls, _ in cands} | five
    roles = neutral.venue_roles(session, [c[0][0] for c in cands],
                                ct.league_competition_ids(session, every), neutral.load_rules(),
                                {c[0][0].season_id: int(c[0][1]) for c in cands})  # fmt: skip
    role = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
    plays: dict[tuple[str, int], dict[int, int]] = {}
    out: dict[int, Scoped] = {}
    for (m, _, year), fam, b, ls, regular in cands:
        key = (fam + "/" + b, int(year))
        if key not in plays:
            plays[key] = regular_leagues(session, ls, int(year), regular)
        tl = plays[key]
        if m.home_team_id not in tl or m.away_team_id not in tl:
            out[m.match_id] = Scoped(None, OTHER_LEAGUE)
            continue
        sw = role.get(m.match_id) == "swapped"
        at_home = m.away_team_id if sw else m.home_team_id
        fx = serve.Fixture(m.match_id, _utc(m.kickoff_time), tl[at_home], m.home_team_id,
                           m.away_team_id, int(year), swapped=sw)  # fmt: skip
        out[m.match_id] = Scoped(Fixture(fx, fam, b), None)
    return out


# ----------------------------------------------------------------------------- forecast


def _stat(x: Arr, point: bool) -> list[float | None]:
    if point:
        return [float(np.asarray(x).reshape(-1)[0]), None, None]
    lo, hi = np.quantile(x, serve.INTERVAL)
    return [float(x.mean()), float(lo), float(hi)]


def selections(m: Arr, point: bool) -> list[list[Any]]:
    """[market, line, selection, mean, 5th, 95th] from (draws, n, n) matrices (one draw for
    a point forecast, whose 5th and 95th are null): 1X2, over/under, both teams to score and
    correct score, as the European trial shows."""
    got = dict(serve.market_draws(m))
    # D158: every derived market and the half-time ones (pooled share), not checked
    got |= {k: np.asarray(x) for k, x in derived.probs(m).items()}
    got |= complete.half(m, complete.DEFAULT)
    return [[k[0], k[1], k[2], *_stat(x, point)] for k, x in got.items()]


def shown(m: Arr, point: bool) -> dict[str, Any]:
    k = SHOWN_GOALS + 1
    cells = [[_stat(m[:, i, j], point) for j in range(k)] for i in range(k)]
    return {"cells": cells, "rest": _stat(1.0 - m[:, :k, :k].sum(axis=(1, 2)), point)}


class Fits:
    """Each family's latest passing refits, and each refit loaded once."""

    def __init__(self, session: Session, store: RawStore, now: datetime, model_name: str,
                 max_goals: int, walk: Any = None) -> None:  # fmt: skip
        from adatta.sim import c2_serve as cs

        self.store, self.max_goals, self.walk = store, max_goals, walk
        self.problems: list[str] = []
        self.runs: dict[str, dict[str, models.ModelRun]] = {}
        self.runs[FIVE], _ = serve.latest_refits(session, now, model_name)
        for fam in cs.families():
            self.runs[fam.name], _ = cs.latest(session, now, fam)
        self._loaded: dict[tuple[str, str], Any] = {}
        self.now = now

    def run(self, f: Fixture) -> models.ModelRun | None:
        return self.runs.get(f.family, {}).get(f.bundle)

    def matrices(self, f: Fixture) -> tuple[Arr, bool] | None:
        """(draws, n, n) matrices in the listed orientation and whether a point forecast;
        None (with a problem) where the fit can't score the fixture."""
        from adatta.model import c2_live

        run = self.run(f)
        assert run is not None
        key = (f.family, f.bundle)
        if key not in self._loaded:
            load: Any = serve.load_refit if f.family == FIVE else c2_live.load
            got = load(self.store, run)
            if _utc(got.as_of) > self.now:
                raise ValueError(f"refit {run.model_run_id} is from the future")  # never leak
            self._loaded[key] = got
        got = self._loaded[key]
        if f.family == FIVE:
            return serve.fixture_matrices(got.draws, got.fd, [f.fx], self.max_goals,
                                          self.walk)[0], False  # fmt: skip
        if f.fx.league_id not in got.leagues:
            self.problems.append(f"play-off trial: match {f.match_id}: league "
                                 f"{f.fx.league_id} is not in the {f.bundle} fit")  # fmt: skip
            return None
        cfg = c2_live.scoring_config()
        home, away = (f.fx.away, f.fx.home) if f.fx.swapped else (f.fx.home, f.fx.away)
        m, tail = got.matrix(home, away, f.fx.league_id, cfg.max_goals)
        if tail >= c2_live.TAIL_MAX:
            self.problems.append(f"play-off trial: match {f.match_id} tail {tail:.1e}")
            return None
        return (m.T if f.fx.swapped else m)[None], True


# ------------------------------------------------------------------------------- writing


def stored(session: Session, ids: list[int]) -> dict[int, list[models.PlayoffTrial]]:
    """Per match, its trial forecasts, oldest first."""
    P = models.PlayoffTrial
    out: dict[int, list[models.PlayoffTrial]] = {}
    for i in range(0, len(ids), 500):
        for r in session.scalars(select(P).where(P.match_id.in_(ids[i : i + 500]))
                                 .order_by(P.generated_at, P.playoff_trial_id)):  # fmt: skip
            out.setdefault(r.match_id, []).append(r)
    return out


def run_projection(session: Session, store: RawStore, five: dict[str, list[int]],
                   model_name: str, max_goals: int, now: datetime | None = None,
                   walk: Any = None, fits: Any = Fits) -> Report:  # fmt: skip
    """Write the due milestones of every forecastable play-off match in the horizon: the
    usual ones, and a fresh forecast when a newer refit passes (as D41). Idempotent."""
    now = now or datetime.now(UTC)
    report, M = Report(), models.Match
    scoped = scope(session, five, [M.kickoff_time > now, M.kickoff_time <= now + serve.HORIZON])
    fixtures = [s.fixture for s in scoped.values() if s.fixture is not None]
    if not fixtures:
        return report
    have = stored(session, [f.match_id for f in fixtures])
    st = fits(session, store, now, model_name, max_goals, walk)
    for f in fixtures:
        rows = have.get(f.match_id, [])
        done = {r.milestone for r in rows}
        due = serve.due_milestones(f.fx.kickoff, now, done)
        run = st.run(f)
        if run is None or run.as_of is None:
            report.no_refit += bool(due)
            continue
        as_of = _utc(run.as_of)
        if as_of > now:
            raise ValueError("a trial forecast's refit is from the future")  # never leak
        if not due and rows:  # D41: a newer passing refit gives a fresh forecast
            label = serve.refit_label(as_of)
            if as_of > max(_utc(r.fit_as_of) for r in rows) and label not in done:
                due = [label]
        if not due:
            continue
        got = st.matrices(f)
        if got is None:
            continue
        m, point = got
        sels, mat = selections(m, point), shown(m, point)
        for ms in due:
            report.written[ms] = report.written.get(ms, 0) + 1
            session.add(models.PlayoffTrial(
                match_id=f.match_id, milestone=ms, generated_at=now, family=f.family,
                bundle=f.bundle, model_run_id=run.model_run_id, fit_as_of=as_of,
                league_id=f.fx.league_id, swapped=f.fx.swapped, point=point, selections=sels,
                matrix=mat))  # fmt: skip
    report.problems += st.problems
    session.flush()
    return report


def reason(s: Scoped | None, kickoff: datetime, has_refit: bool, now: datetime) -> str | None:
    """Why a play-off match has no trial forecast."""
    if s is not None and s.reason is not None:
        return s.reason
    if kickoff <= now:
        return MISSED
    if kickoff > now + serve.HORIZON:
        return EARLY
    return NOT_YET if has_refit else NO_REFIT
