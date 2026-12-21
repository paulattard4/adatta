"""Knockout and tournament tracker (§16.10; D94, docs/DASHBOARD_TASKS.md "Knockout and
tournament tracker"). Read-only, no requests: one card per knockout tie of the five domestic
cups' and the UEFA club competitions' current seasons, and of the national knockout rounds
around now.

- **Ties** are grouped as the cup models group them (`cup_ties.label`, `knockout.group`: by
  competition, season, round and pair; side A is the home side of the single match or of
  leg 1). The rule comes from `config/cup_formats.yml` (cups), `config/uefa_knockouts.yml`
  (UEFA; read for the state only, no model reads it) or `config/tournament_formats.yml`
  `ties` (national). A round with no written rule shows its results only.
- **The state** is explicit (`state`), from the stored 90', extra-time and penalty scores.
- **Going through.** National ties show the stored `Qualify` rows (the match page's panel).
  Domestic cup and UEFA ties show the stored trial (D131, `sim.tie_trial`: B3 on the legs'
  forecasts), marked as one: the cups' test is D63's live window, first read after 7
  March 2027 (D135), and nothing here computes P(advance).
- **Leg forecasts** are the stored 1X2 of the latest milestone (the fixture list's headline),
  or why there is none.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import FINISHED
from adatta.api import schemas as sc
from adatta.api import views as v
from adatta.db import models
from adatta.features import cup_ties, knockout
from adatta.sim import serve, ties

UEFA_PATH = Path("config/uefa_knockouts.yml")
CUP, UEFA, NATIONAL = "cup", "uefa", "national"
OPEN_FOR = timedelta(days=14)  # a finished round stays open this long after its last match
NATIONAL_BACK, NATIONAL_AHEAD = timedelta(days=60), timedelta(days=200)
IN_PLAY = {"1H", "HT", "2H", "ET", "BT", "P", "LIVE", "INT"}
STOPPED = {"PST", "CANC", "ABD", "SUSP"}
AWARDED = {"AWD", "WO"}
GROUP_WORDS = ("group", "league stage", "league phase", "regular season")

UEFA_NONE = ("On trial: the European model is not proven (D111; its test is read after 30 "
             "June 2027), so its legs and going-through probabilities (D131) are marked as a "
             "trial.")  # fmt: skip
NO_RULE = "No written rule for this round: its results only, never a state the rule decides."
NOT_AVAILABLE = [
    sc.Unavailable(panel="UEFA league phase", reason="No league-phase simulator, so no "
                   "qualification probabilities for the 36-team tables."),
    sc.Unavailable(panel="CONCACAF Nations League", reason="No written tie rule (it needs the "
                   "regulations themselves): its rounds show results only."),
]  # fmt: skip


# ----------------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class Rules:
    formats: dict[int, str]  # second_meeting per provider id (cups, UEFA, national)
    cup: dict[int, list[knockout.Entry]]
    uefa: dict[int, list[knockout.Entry]]
    national: dict[str, list[ties.Entry]]

    def rule(self, kind: str, league: int, season: int, round_: str) -> knockout.Rule | None:
        rnd = cup_ties.base_round(round_)
        if kind == NATIONAL:
            return ties.rule_for(self.national, str(league), season, rnd)
        return knockout.rule_for(self.cup if kind == CUP else self.uefa, league, season, rnd)


def load_rules(uefa_path: Path | str = UEFA_PATH) -> Rules:
    national = ties.load_rules()
    formats = {**cup_ties.load_formats(), **cup_ties.load_formats(uefa_path)}
    return Rules(formats, knockout.load_rules(), knockout.load_rules(uefa_path), national)


def is_tie_round(kind: str, round_: str | None) -> bool:
    r = (round_ or "").lower()
    if kind == NATIONAL:
        return ties.is_knockout_round(round_)
    return not any(w in r for w in GROUP_WORDS)


AWAY_TEXT = {knockout.NONE: "away goals not used",
             knockout.AFTER_90: "away goals count after 90' of leg 2",
             knockout.ALSO_ET: "away goals count, also in extra time"}  # fmt: skip


def rule_text(rule: knockout.Rule | None) -> str | None:
    if rule is None:
        return None
    then = "extra time, then penalties" if rule.extra_time else "straight to penalties"
    if rule.legs == 2:
        away = AWAY_TEXT[rule.away_goals]
        return f"Two legs; level on aggregate: {then}; {away}"
    if rule.replay:
        return f"One match; level: a replay at the other ground, then {then}"
    return f"One match; level: {then}"


# ----------------------------------------------------------------------------------- state


@dataclass(frozen=True)
class State:
    code: str  # not_started in_play leg1 awaiting_replay decided no_rule postponed awarded
    #            irregular unclear no_score
    aggregate: tuple[int, int] | None = None  # side A, side B (two legs; after extra time)
    winner: int | None = None
    how: str | None = None  # 90 aggregate away_goals extra_time penalties replay
    pens: tuple[int, int] | None = None  # side A, side B
    away: tuple[int, int] | None = None  # away goals, side A, side B (rules that use them)


def _final(m: knockout.Played) -> bool:
    return m.status in FINISHED and m.nt is not None


def _ab(m: knockout.Played, a: int, x: tuple[int | None, int | None] | None
        ) -> tuple[int, int] | None:  # fmt: skip
    """A (home, away) pair of match m as (side A, side B)."""
    if x is None or x[0] is None or x[1] is None:
        return None
    return (int(x[0]), int(x[1])) if m.home == a else (int(x[1]), int(x[0]))


def _sum(*xs: tuple[int, int] | None) -> tuple[int, int]:
    return (sum(x[0] for x in xs if x), sum(x[1] for x in xs if x))


def _won(t: knockout.Tie, x: tuple[int, int]) -> int:
    return t.a if x[0] > x[1] else t.b


def _single(t: knockout.Tie, m: knockout.Played, replay: bool) -> State:
    """A decided single match (the first, or the replay that decided it)."""
    n = _ab(m, t.a, m.nt)
    assert n is not None
    if n[0] != n[1]:
        return State("decided", winner=_won(t, n), how="replay" if replay else "90")
    if m.status in ("AET", "PEN"):
        tot = _sum(n, _ab(m, t.a, m.et))
        if tot[0] != tot[1]:
            return State("decided", winner=_won(t, tot), how="extra_time")
    p = _ab(m, t.a, m.pens)
    if m.status == "PEN" and p is not None and p[0] != p[1]:
        return State("decided", winner=_won(t, p), how="penalties", pens=p)
    return State("unclear")


def _two(t: knockout.Tie, rule: knockout.Rule) -> State:
    ms = t.matches
    l1 = t.first(cup_ties.LEG1) or (ms[0] if len(ms) == 1 else None)
    l2 = t.first(cup_ties.LEG2)
    if l1 is None or l1.home != t.a:
        return State("irregular")
    if not _final(l1):
        return State("not_started")
    n1 = _ab(l1, t.a, l1.nt)
    use_away = rule.away_goals != knockout.NONE
    if l2 is None or not _final(l2):
        assert n1 is not None
        return State("leg1", aggregate=n1, away=(0, n1[1]) if use_away else None)
    n2 = _ab(l2, t.a, l2.nt)
    agg = _sum(n1, n2)
    assert n1 is not None and n2 is not None
    away = (n2[0], n1[1])  # A scores away in leg 2, B in leg 1
    shown = away if use_away else None
    if agg[0] != agg[1]:
        return State("decided", agg, _won(t, agg), "aggregate", away=shown)
    if use_away and away[0] != away[1]:
        return State("decided", agg, _won(t, away), "away_goals", away=shown)
    if l2.status == "FT":
        return State("unclear", agg, away=shown)
    et = _ab(l2, t.a, l2.et)
    agg = _sum(agg, et)
    if agg[0] != agg[1]:
        return State("decided", agg, _won(t, agg), "extra_time", away=shown)
    if rule.away_goals == knockout.ALSO_ET and et is not None:
        away = (away[0] + et[0], away[1])  # extra time is in leg 2, where A is away
        shown = away
        if away[0] != away[1]:
            return State("decided", agg, _won(t, away), "away_goals", away=shown)
    p = _ab(l2, t.a, l2.pens)
    if l2.status == "PEN" and p is not None and p[0] != p[1]:
        return State("decided", agg, _won(t, p), "penalties", p, away=shown)
    return State("unclear", agg, away=shown)


def state(t: knockout.Tie, rule: knockout.Rule | None, irregular: bool = False) -> State:
    """The tie's state from its stored scores under its rule (none: results only)."""
    ms = t.matches
    finals = [m for m in ms if _final(m)]
    agg = _sum(*(_ab(m, t.a, m.nt) for m in finals)) if finals else None
    if any(m.status in IN_PLAY for m in ms):
        return State("in_play", agg if rule is not None and rule.legs == 2 else None)
    if any(m.status in AWARDED for m in ms):
        return State("awarded")
    if any(m.status in STOPPED for m in ms) and not all(_final(m) for m in ms):
        return State("postponed")
    if any(m.status in FINISHED and m.nt is None for m in ms):
        return State("no_score")
    if rule is None:
        return State("no_rule")
    if irregular:
        return State("irregular")
    if rule.legs == 2:
        return _two(t, rule)
    first = t.first(cup_ties.SINGLE) or ms[0]
    if not _final(first):
        return State("not_started")
    n = _ab(first, t.a, first.nt)
    assert n is not None
    if n[0] != n[1] or not (rule.replay and first.status == "FT"):
        return _single(t, first, False)
    replays = [m for m in ms if m.kind == cup_ties.REPLAY]
    if not replays or not _final(replays[-1]):
        return State("awaiting_replay")
    return _single(t, replays[-1], True)


HOW = {"90": "in normal time", "away_goals": "on away goals", "extra_time": "in extra time",
       "replay": "in the replay"}  # fmt: skip


def describe(s: State, a: str, b: str, names: Mapping[int, str]) -> str:
    agg = f"{a} {s.aggregate[0]}-{s.aggregate[1]} {b} on aggregate" if s.aggregate else ""
    if s.code == "decided":
        w = names.get(s.winner or 0, "?")
        if s.how == "aggregate":
            return f"{w} through on aggregate: {agg}"
        if s.how == "penalties":
            assert s.pens is not None
            return f"{w} through on penalties ({a} {s.pens[0]}-{s.pens[1]} {b})"
        return f"{w} through {HOW.get(s.how or '', '')}" + (f": {agg}" if agg else "")
    return {
        "not_started": "Not started",
        "in_play": "In play" + (f": {agg} before this leg" if agg else ""),
        "leg1": f"Leg 1 played: {agg}",
        "awaiting_replay": "Level after 90': a replay is due",
        "no_rule": "No written rule: results only",
        "postponed": "Postponed or stopped: waiting for the new date",
        "awarded": "Awarded by the organiser",
        "irregular": "The stored fixtures don't form a regular tie",
        "unclear": "The stored result doesn't fit the rule",
        "no_score": "Finished, but a 90' score isn't stored",
    }[s.code]


# ------------------------------------------------------------------------------- loading


@dataclass(frozen=True)
class Comp:
    competition_id: int
    league_id: int
    name: str
    country: str
    tier: str
    kind: str


@dataclass
class Found:
    """A tie with what the card needs: its rule, its matches' rows and its state."""

    comp: Comp
    season: int
    tie: knockout.Tie
    rule: knockout.Rule | None
    rows: list[v.MatchRow]
    state: State

    @property
    def key(self) -> str:
        return f"{self.comp.league_id}-{self.season}-{self.tie.a}-{self.tie.b}-" + \
            "".join(c if c.isalnum() else "_" for c in self.tie.round)  # fmt: skip

    @property
    def done(self) -> bool:
        return self.state.code in ("decided", "awarded")


def _kind(league_id: int, rules: Rules, national: bool) -> str:
    if national:
        return NATIONAL
    return UEFA if league_id in rules.uefa else CUP


def club_season_ids(session: Session, refs: Sequence[str], now: datetime) -> list[int]:
    """Each club competition's current season: the latest year with a match by now plus the
    national horizon."""
    S, C, M = models.Season, models.Competition, models.Match
    latest = session.execute(
        select(C.competition_id, func.max(S.year)).join(S, S.competition_id == C.competition_id)
        .join(M, M.season_id == S.season_id)
        .where(C.source_ref.in_(list(refs)), M.kickoff_time <= now + NATIONAL_AHEAD)
        .group_by(C.competition_id)
    ).all()  # fmt: skip
    if not latest:
        return []
    want = {(c, y) for c, y in latest}
    rows = session.execute(select(S.season_id, S.competition_id, S.year)).all()
    return [s for s, c, y in rows if (c, y) in want]


def _results(session: Session, ids: Sequence[int]) -> dict[int, models.MatchResult]:
    R = models.MatchResult
    out: dict[int, models.MatchResult] = {}
    for i in range(0, len(ids), 500):
        for r in session.scalars(select(R).where(R.match_id.in_(list(ids[i : i + 500])),
                                                 R.superseded_at.is_(None))):  # fmt: skip
            out[r.match_id] = r
    return out


def _pair(h: int | None, a: int | None) -> tuple[int, int] | None:
    return None if h is None or a is None else (int(h), int(a))


def _played(match_id: int, home: int, away: int, kickoff: datetime, status: str,
            r: models.MatchResult | None) -> knockout.Played:  # fmt: skip
    """A match as Stage B's `Played` (any status; scores where stored), kind set later."""
    if r is None:
        return knockout.Played(match_id, "", home, away, kickoff, status, None, (None, None),
                               (None, None))  # fmt: skip
    return knockout.Played(match_id, "", home, away, kickoff, status,
                           _pair(r.home_goals_nt, r.away_goals_nt),
                           (r.home_goals_et, r.away_goals_et),
                           (r.home_pens, r.away_pens))  # fmt: skip


def build(rows: Sequence[v.MatchRow], years: Mapping[int, int],
          results: Mapping[int, models.MatchResult], rules: Rules,
          national_ids: set[int]) -> list[Found]:  # fmt: skip
    """Ties from match rows (any status), grouped as the cup models group them."""
    comps: dict[int, Comp] = {}
    pairs: list[tuple[cup_ties.CupMatch, knockout.Played]] = []
    by_id: dict[int, v.MatchRow] = {}
    for m in rows:
        kind = _kind(m.league_id, rules, m.competition_id in national_ids)
        if not is_tie_round(kind, m.round):
            continue
        comps.setdefault(m.league_id, Comp(m.competition_id, m.league_id, m.competition,
                                           m.country, m.tier, kind))  # fmt: skip
        r = results.get(m.match_id)
        pairs.append(
            (
                cup_ties.CupMatch(
                    m.match_id,
                    m.league_id,
                    years[m.season_id],
                    m.round or "",
                    m.home_id,
                    m.away_id,
                    m.kickoff,
                ),
                _played(m.match_id, m.home_id, m.away_id, m.kickoff, m.status, r),
            )
        )
        by_id[m.match_id] = m
    formats = {**{c.league_id: cup_ties.LEG for c in comps.values() if c.kind == NATIONAL},
               **rules.formats}  # fmt: skip
    labels, _ = cup_ties.label([c for c, _ in pairs], formats)
    pairs = [(c, knockout.Played(p.match_id, labels[c.match_id].kind, p.home, p.away, p.kickoff,
                                 p.status, p.nt, p.et, p.pens)) for c, p in pairs]  # fmt: skip
    grouped, irregular = knockout.group(pairs, formats)
    odd = set(irregular)
    out = []
    for t in grouped:
        comp = comps[t.cup]
        rule = rules.rule(comp.kind, t.cup, t.season, t.round)
        st = state(t, rule, any(m.match_id in odd for m in t.matches))
        out.append(Found(comp, t.season, t, rule, [by_id[m.match_id] for m in t.matches], st))
    return out


def load(session: Session, ctx: v.Context, now: datetime, rules: Rules | None = None,
         competition_id: int | None = None) -> list[Found]:  # fmt: skip
    """Every tie of the club competitions' current seasons and of the national knockout
    rounds from 60 days back to 200 days ahead (of one competition, when given)."""
    rules = rules or load_rules()
    M, S, C = models.Match, models.Season, models.Competition
    one = [] if competition_id is None else [C.competition_id == competition_id]
    club = [str(x) for x in rules.formats]
    rows = v._matches(session, ctx, [M.season_id.in_(club_season_ids(session, club, now)), *one],
                      leagues=[int(x) for x in club])  # fmt: skip
    nat = [m for m in v._matches(session, ctx, [M.kickoff_time >= now - NATIONAL_BACK,
                                                M.kickoff_time < now + NATIONAL_AHEAD, *one],
                                 national=True) if ties.is_knockout_round(m.round)]  # fmt: skip
    every = [*rows, *nat]
    sids = {m.season_id for m in every}
    years = dict(session.execute(select(S.season_id, S.year).where(S.season_id.in_(sids))).all())
    results = _results(session, [m.match_id for m in every])
    return build(every, years, results, rules, {m.competition_id for m in nat})


# --------------------------------------------------------------------------------- cards


def _score(m: v.MatchRow, r: models.MatchResult | None) -> str | None:
    if r is None or m.status not in FINISHED or r.home_goals_nt is None:
        return None
    nt = _pair(r.home_goals_nt, r.away_goals_nt)
    if nt is None:
        return None
    s = f"{nt[0]}-{nt[1]}"
    et = _pair(r.home_goals_et, r.away_goals_et)
    if m.status in ("AET", "PEN") and et is not None:
        s += f" (aet {nt[0] + et[0]}-{nt[1] + et[1]})"
    if m.status == "PEN" and r.home_pens is not None:
        s += f", {r.home_pens}-{r.away_pens} pens"
    return s


LEG_LABEL = {cup_ties.LEG1: "leg 1", cup_ties.LEG2: "leg 2", cup_ties.SINGLE: "match",
             cup_ties.REPLAY: "replay"}  # fmt: skip


def cards(session: Session, ctx: v.Context, found: Sequence[Found], now: datetime
          ) -> list[sc.KnockoutTie]:  # fmt: skip
    """The cards of these ties: leg forecasts and reasons, and going through where served."""
    ids = [m.match_id for f in found for m in f.rows]
    proj = v._projections(session, ids)
    results = _results(session, ids)
    cup_ids = [m.match_id for f in found if f.comp.kind == CUP for m in f.rows]
    cup_why = v._cup_reasons(session, ctx, cup_ids)
    nat_ids = [m.match_id for f in found if f.comp.kind == NATIONAL for m in f.rows]
    nat_why: dict[int, str] = {}
    if nat_ids:
        from adatta.sim import national_serve as ns

        nat_why = ns.reason(session, ctx.store, nat_ids, now)
    from adatta.api import uefa
    from adatta.sim import uefa_trial

    uefa_ids = [m.match_id for f in found if f.comp.kind == UEFA for m in f.rows]
    trial = uefa.leg_headlines(session, uefa_ids)
    uefa_why = uefa.leg_reasons(session, [i for i in uefa_ids if i not in trial], now)
    uefa_why_all = {i: w for i, w in uefa_why.items() if w}
    from adatta.sim import tie_trial as tt

    trial_rows = tt.latest(session, cup_ids + uefa_ids)  # D131
    out = []
    for f in found:
        t, names = f.tie, {r.home_id: r.home for r in f.rows} | {r.away_id: r.away for r in f.rows}
        a, b = names.get(t.a, str(t.a)), names.get(t.b, str(t.b))
        legs = []
        for p, m in zip(t.matches, f.rows, strict=True):
            by_ms = proj.get(m.match_id)
            head = None
            if by_ms:
                ms = v._latest_milestone(by_ms)
                if any(r.market_type == "1X2" for r in by_ms[ms]):
                    head = v._headline(ms, by_ms[ms], v._any_p)
            on_trial = f.comp.kind == UEFA
            if on_trial:  # D111
                head = trial.get(m.match_id)
            why = None
            if head is None:
                why = uefa_why.get(m.match_id) if on_trial else _leg_reason(
                    f.comp.kind, m, now, cup_why, nat_why)  # fmt: skip
            legs.append(sc.KnockoutLeg(
                match_id=m.match_id, kind=LEG_LABEL.get(p.kind, p.kind), kickoff=m.kickoff,
                status=m.status, home=m.home, away=m.away, home_id=m.home_id,
                away_id=m.away_id, score=_score(m, results.get(m.match_id)),
                linked=True, forecast=head, no_forecast=why,
                trial=uefa_trial.NOTE if on_trial and head is not None else None))  # fmt: skip
        q, sides, note = None, None, None
        if not f.done:
            q, sides, note = _going_through(session, f, proj, nat_why, now, trial_rows,
                                            cup_why | uefa_why_all)  # fmt: skip
        s = f.state
        out.append(sc.KnockoutTie(
            key=f.key, competition_id=f.comp.competition_id, season=f.season, round=t.round,
            a=a, b=b, a_id=t.a, b_id=t.b, rule=rule_text(f.rule), state=s.code,
            state_text=describe(s, a, b, names), aggregate=list(s.aggregate) if s.aggregate
            else None, away_goals=list(s.away) if s.away else None,
            winner=names.get(s.winner) if s.winner else None, how=s.how, legs=legs,
            qualify=q, qualify_sides=sides, going_through=note))  # fmt: skip
    return out


def _leg_reason(kind: str, m: v.MatchRow, now: datetime, cup_why: Mapping[int, str],
                nat_why: Mapping[int, str]) -> str:  # fmt: skip
    from adatta.sim import national_serve as ns

    if kind == CUP and m.match_id in cup_why:
        return cup_why[m.match_id]
    played = m.status in FINISHED or m.status in IN_PLAY
    if kind == NATIONAL and m.match_id in nat_why and not (played and nat_why[m.match_id] ==
                                                           ns.NOT_YET):  # fmt: skip
        return nat_why[m.match_id]
    if played:
        return "No forecast was published before kickoff."
    if m.kickoff > now + serve.HORIZON:
        return f"Not projected yet: forecasts start {serve.HORIZON.days} days before kickoff."
    return "Not projected yet: the next capture tick writes it."


def _going_through(session: Session, f: Found,
                   proj: Mapping[int, dict[str, list[models.MarketProjection]]],
                   nat_why: Mapping[int, str], now: datetime,
                   trial_rows: Mapping[int, models.TieTrial] | None = None,
                   leg_why: Mapping[int, str] | None = None,
                   ) -> tuple[sc.Qualify | None, list[str] | None, str | None]:  # fmt: skip
    """The going-through panel where there is one (national ties: the match page's panel,
    from the next leg to play, else the last; club ties: D131's stored trial), its leg's
    listed sides, or why there is none."""
    if f.rule is None:
        return None, None, NO_RULE
    if f.comp.kind in (CUP, UEFA):
        return club_going_through(f, now, trial_rows or {}, leg_why or {})
    from adatta.api import national
    from adatta.sim import national_serve as ns

    t = f.tie
    tie = ties.Tie(str(t.cup), t.season, t.round, t.a, t.b, f.rule, [
        ties.Leg(p.match_id, p.home, p.away, p.kickoff, "", p.status, p.nt, _pair(*p.et),
                 _pair(*p.pens)) for p in t.matches])  # fmt: skip
    nxt = next((m for m in f.rows if m.status not in FINISHED), f.rows[-1])
    names = {m.home_id: m.home for m in f.rows} | {m.away_id: m.away for m in f.rows}
    q = national.panel(session, tie, names, proj.get(nxt.match_id, {}))
    if q is None:
        return None, None, nat_why.get(nxt.match_id, ns.NOT_YET)
    return q, [nxt.home, nxt.away], None


def _leg_score(p: knockout.Played) -> str | None:
    if p.nt is None or p.status not in FINISHED:
        return None
    s = f"{p.nt[0]}-{p.nt[1]}"
    et, pens = _pair(*p.et), _pair(*p.pens)
    if et is not None and p.status in ("AET", "PEN"):
        s += f" (aet {p.nt[0] + et[0]}-{p.nt[1] + et[1]})"
    if pens is not None and p.status == "PEN":
        s += f", {pens[0]}-{pens[1]} pens"
    return s


def club_going_through(f: Found, now: datetime, trial_rows: Mapping[int, models.TieTrial],
                       leg_why: Mapping[int, str]
                       ) -> tuple[sc.Qualify | None, list[str] | None, str | None]:  # fmt: skip
    """D131: a club tie's stored trial P(advance) for its stage now, relative to the next
    leg's listed sides, or why there is none. Reads stored rows only, computes nothing."""
    from adatta.sim import tie_trial as tt

    assert f.rule is not None
    s = tt.stage_of(f.tie, f.rule, now)
    if s is None:
        return None, None, tt.IN_PLAY
    if isinstance(s, str):
        return None, None, s
    row = trial_rows.get(s.next.match_id)
    if row is None or row.stage != s.stage or (row.team_a, row.team_b) != (f.tie.a, f.tie.b):
        why = next((leg_why[p.match_id] for p in s.need if p.match_id in leg_why), None)
        if why is None:
            why = tt.EARLY if s.next.kickoff > now + serve.HORIZON else tt.NOT_YET
        return None, None, why
    names = {m.home_id: m.home for m in f.rows} | {m.away_id: m.away for m in f.rows}
    home_is_a = s.next.home == f.tie.a
    side = {"a": "home" if home_is_a else "away", "b": "away" if home_is_a else "home"}

    def prob(x: Sequence[float]) -> sc.Prob:
        return sc.Prob(p=x[0], lo=x[1], hi=x[2])

    pr = row.probs
    by_side = {side["a"]: prob(pr["a"]), side["b"]: prob(pr["b"])}
    path = {f"{side[k[0]]}_{k[2:]}": prob(x) for k, x in pr["path"].items()}
    legs = [sc.QualifyLeg(match_id=p.match_id, home=names.get(p.home, str(p.home)),
                          away=names.get(p.away, str(p.away)), kickoff=p.kickoff,
                          score=_leg_score(p)) for p in f.tie.matches]  # fmt: skip
    et = f.rule.extra_time
    q = sc.Qualify(milestone="Trial", generated_at=v._utc(row.generated_at),
                   label=tt.LABEL if et else tt.LABEL_NO_ET, extra_time=et,
                   stage=tt.STAGE_TEXT[s.stage], home=by_side["home"], away=by_side["away"],
                   path=path, legs=legs, round=f.tie.round,
                   trial=tt.NOTE if f.comp.kind == CUP else tt.UEFA_NOTE)  # fmt: skip
    return q, [names.get(s.next.home, "?"), names.get(s.next.away, "?")], None


# ---------------------------------------------------------------------------------- views


class Cache:
    """Views kept for five minutes: the stored rows they read change on the capture tick
    (every 15 minutes), and a fresh overview takes about 3 seconds."""

    def __init__(self, ttl: timedelta = timedelta(minutes=5)) -> None:
        self.ttl = ttl
        self._kept: dict[Any, tuple[datetime, Any]] = {}

    def get(self, key: Any, now: datetime, make: Any) -> Any:
        hit = self._kept.get(key)
        if hit is not None and timedelta(0) <= now - hit[0] < self.ttl:
            return hit[1]
        out = make()
        self._kept[key] = (now, out)
        return out


PENDING = ("not_started", "in_play", "leg1", "awaiting_replay", "postponed")


def _round_open(fs: Sequence[Found], now: datetime) -> bool:
    """Open: a tie still to be played (or resumed), or a match in the last 14 days."""
    last = max(m.kickoff for f in fs for m in f.rows)
    return any(f.state.code in PENDING for f in fs) or last >= now - OPEN_FOR


def _rounds(fs: Sequence[Found]) -> dict[tuple[int, str], list[Found]]:
    by: dict[tuple[int, str], list[Found]] = {}
    for f in fs:
        by.setdefault((f.season, f.tie.round), []).append(f)
    return by


ORDER = {CUP: 0, UEFA: 1, NATIONAL: 2}


def overview(session: Session, ctx: v.Context, now: datetime) -> sc.KnockoutList:
    """Every competition's rounds, newest first: open rounds with their cards, finished
    rounds as a summary (`round_view` gives their cards)."""
    from adatta.sim import tournament_serve as ts

    found = load(session, ctx, now)
    by_comp: dict[int, list[Found]] = {}
    for f in found:
        by_comp.setdefault(f.comp.competition_id, []).append(f)
    grouped = {cid: _rounds(fs) for cid, fs in by_comp.items()}
    opened = [f for rs in grouped.values() for rf in rs.values() if _round_open(rf, now)
              for f in rf]  # fmt: skip
    made = {c.key: c for c in cards(session, ctx, opened, now)}  # one pass for every round
    comps = []
    for cid, rs in grouped.items():
        fs = by_comp[cid]
        c = fs[0].comp
        rounds = [_round(season, rnd, rf, made if _round_open(rf, now) else None)
                  for (season, rnd), rf in rs.items()]  # fmt: skip
        rounds.sort(key=lambda r: r.first, reverse=True)
        comps.append(sc.KnockoutCompetition(
            competition_id=c.competition_id, name=c.name, country=c.country, kind=c.kind,
            tier=c.tier, season=max(f.season for f in fs), rounds=rounds,
            note=UEFA_NONE if c.kind == UEFA else None))  # fmt: skip
    comps.sort(key=lambda c: (ORDER[c.kind], c.country, c.name))
    return sc.KnockoutList(
        generated_at=now, competitions=comps,
        tournaments=[sc.TournamentEntry(**x) for x in ts.served(session)],
        not_available=NOT_AVAILABLE)  # fmt: skip


def _round(season: int, rnd: str, rf: Sequence[Found],
           made: Mapping[str, sc.KnockoutTie] | None) -> sc.KnockoutRound:  # fmt: skip
    """A round's summary, with its cards (from `made`, by tie key) when it is open."""
    rf = sorted(rf, key=lambda f: (min(m.kickoff for m in f.rows), f.tie.a))
    kicks = [m.kickoff for f in rf for m in f.rows]
    rules = Counter(rule_text(f.rule) for f in rf)
    return sc.KnockoutRound(
        season=season, round=rnd, first=min(kicks), last=max(kicks), ties=len(rf),
        decided=sum(f.done for f in rf), open=made is not None,
        rule=rules.most_common(1)[0][0],
        items=[made[f.key] for f in rf] if made is not None else [])  # fmt: skip


def round_view(session: Session, ctx: v.Context, now: datetime, competition_id: int,
               season: int, round_: str) -> sc.KnockoutRound | None:  # fmt: skip
    rf = [f for f in load(session, ctx, now, competition_id=competition_id)
          if f.season == season and f.tie.round == round_]  # fmt: skip
    if not rf:
        return None
    return _round(season, round_, rf, {c.key: c for c in cards(session, ctx, rf, now)})


def _found(session: Session, ctx: v.Context, match_id: int, now: datetime) -> Found | None:
    m = session.get(models.Match, match_id)
    season = session.get(models.Season, m.season_id) if m is not None else None
    if season is None:
        return None
    return next((f for f in load(session, ctx, now, competition_id=season.competition_id)
                 if any(x.match_id == match_id for x in f.rows)), None)  # fmt: skip


def club_qualify(session: Session, ctx: v.Context, match_id: int, now: datetime
                 ) -> sc.Qualify | None:  # fmt: skip
    """D131: the match page's trial going-through panel for a club tie's leg, shown on the
    leg it was written for (the next to play), with the listed sides as the page's."""
    f = _found(session, ctx, match_id, now)
    if f is None or f.comp.kind not in (CUP, UEFA) or f.rule is None or f.done:
        return None
    from adatta.sim import tie_trial as tt

    q, _, _ = club_going_through(f, now, tt.latest(session, [match_id]), {})
    if q is None:
        return None
    s = tt.stage_of(f.tie, f.rule, now)
    return q if isinstance(s, tt.Stage) and s.next.match_id == match_id else None


def strip(session: Session, ctx: v.Context, match_id: int, now: datetime) -> sc.TieStrip | None:
    """The match page's line for a knockout leg: which leg, the tie's state, and its card."""
    found = _found(session, ctx, match_id, now)
    if found is None:
        return None
    t = found.tie
    names = {r.home_id: r.home for r in found.rows} | {r.away_id: r.away for r in found.rows}
    i = next(i for i, m in enumerate(found.rows) if m.match_id == match_id)
    p = t.matches[i]
    two = found.rule is not None and found.rule.legs == 2
    leg = (f"Leg {1 if p.kind == cup_ties.LEG1 else 2} of 2" if two and p.kind != cup_ties.SINGLE
           else "Leg 1 of 2" if two else LEG_LABEL.get(p.kind, p.kind).capitalize())  # fmt: skip
    return sc.TieStrip(
        key=found.key, competition_id=found.comp.competition_id, season=found.season,
        round=t.round, leg=leg, rule=rule_text(found.rule),
        state_text=describe(found.state, names.get(t.a, "?"), names.get(t.b, "?"), names),
    )  # fmt: skip


# ---------------------------------------------------------------------------------- check


def check(
    session: Session,
    seasons: Sequence[int] = (*range(2016, 2024), 2026),
    path: Path | str = UEFA_PATH,
) -> dict[str, Any]:
    """Every finished stored UEFA tie of `seasons` (no holdout) against its written rule
    (`knockout.check`, as Stage B0 checks the cups): problems counted by competition and
    listed."""
    from adatta.eval import knockout as ek

    rules = knockout.load_rules(path)
    formats = cup_ties.load_formats(path)
    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    pairs: list[tuple[cup_ties.CupMatch, knockout.Played]] = []
    for lg in formats:
        q = (select(M, S.year, R).join(S, S.season_id == M.season_id)
             .join(C, C.competition_id == S.competition_id)
             .outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
             .where(C.source_ref == str(lg), S.year.in_(list(seasons)),
                    M.status.in_(list(FINISHED))))  # fmt: skip
        for m, y, r in session.execute(q).all():
            if not is_tie_round(UEFA, m.round):
                continue
            k = v._utc(m.kickoff_time)
            pairs.append(
                (
                    cup_ties.CupMatch(
                        m.match_id, lg, int(y), m.round or "", m.home_team_id, m.away_team_id, k
                    ),
                    _played(m.match_id, m.home_team_id, m.away_team_id, k, m.status, r),
                )
            )
    labels, _ = cup_ties.label([c for c, _ in pairs], formats)
    pairs = [(c, ek._with_kind(p, labels[c.match_id].kind)) for c, p in pairs]
    found, irregular = knockout.group(pairs, formats)
    by: dict[int, Counter[str]] = {}
    listed = []
    for t in found:
        why = knockout.check(t, knockout.rule_for(rules, t.cup, t.season, t.round))
        c = by.setdefault(t.cup, Counter())
        c["ties"] += 1
        if why is not None:
            c[f"problem: {why}"] += 1
            listed.append(f"{t.cup} {t.season} {t.round}: {why} "
                          f"(matches {[m.match_id for m in t.matches]})")  # fmt: skip
    return {"by_competition": {k: dict(x) for k, x in by.items()}, "problems": listed,
            "irregular": len(irregular)}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    import json

    from adatta.db.session import get_session

    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["check"]:
        raise SystemExit("usage: python -m adatta.api.knockouts check")
    with get_session() as s:
        print(json.dumps(check(s), indent=1))


if __name__ == "__main__":
    main()
