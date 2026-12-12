"""D115 live: the regulars arm's lineups-known shadow forecasts beside the served model's, in
the capture tick (register O18, config/national_regulars_gate.yml).

For every servable national match kicking off from the gate's `opens`, once before kickoff: on
the first tick that sees both sides' announced XIs (`lineup_snapshot`), or else at the last
call (LAST_CALL before kickoff) with what is announced then. The latest as-of time at which
both the served model's live refit and the regulars refit (`adatta.model.national_regulars_live`)
passed, a refit of the match's week or the week before, projects the match twice from the stored
draws: the regulars arm with the match's x (each side's from its announced XI against its own
history, `adatta.features.regulars`; 0 without an XI or enough history) and the served arm
without. Rows go to `national_shadow`, append-only; nothing is shown before the gate's looks. A
match without a pair is counted, never imputed. Numpy and polars only; no odds (principle 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.features import regulars as rg
from adatta.model import national as nt
from adatta.model import national_live as nl
from adatta.model import national_regulars_live as rl
from adatta.sim import national_serve as ns
from adatta.sim import national_travel_shadow as nts

CHALLENGER = "regulars"
HORIZON = "lk"
SERVED = "served"
LAST_CALL = timedelta(minutes=20)
LOOKAHEAD = timedelta(hours=6)  # announced XIs come about an hour before kickoff


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)  # horizon -> matches
    no_pair: int = 0
    problems: list[str] = field(default_factory=list)


def _utc(t: datetime) -> datetime:
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def pairs(session: Session, now: datetime) -> list[tuple[models.ModelRun, models.ModelRun]]:
    """(regulars, served) refits that both passed at the same as-of time, newest first."""
    MR = models.ModelRun
    mine = session.scalars(
        select(MR).where(MR.component == rl.COMPONENT, MR.window == rl.WINDOW,
                         MR.config_hash == rl.config_hash(), MR.status == "ok", MR.as_of <= now)
        .order_by(MR.as_of.desc(), MR.model_run_id.desc())
    ).all()  # fmt: skip
    out = []
    for t in mine:
        s = nl.recorded(session, _utc(t.as_of))  # type: ignore[arg-type]
        if s is not None and s.status == "ok" and s.model_run_id == t.manifest["served_run"]:
            out.append((t, s))
    return out


def announced(session: Session, ids: list[int], now: datetime
              ) -> dict[tuple[int, int], models.LineupSnapshot]:  # fmt: skip
    """The XI first seen per (match, team), observed by now."""
    L = models.LineupSnapshot
    out: dict[tuple[int, int], models.LineupSnapshot] = {}
    for r in session.scalars(select(L).where(L.match_id.in_(ids), L.observed_at <= now)):
        k = (r.match_id, r.team_id)
        if k not in out or _utc(r.observed_at) < _utc(out[k].observed_at):
            out[k] = r
    return out


def side_x(session: Session, store: RawStore, r: dict[str, Any],
           snaps: dict[tuple[int, int], models.LineupSnapshot],
           now: datetime) -> dict[str, Any]:  # fmt: skip
    """Each side's x (None without an announced XI or enough history), regulars, and the
    match's x: the home side's less the away side's, a missing one counting as 0."""
    sides = {"home": r["home"], "away": r["away"]}
    hist, fallback = rg.side_rows(session, store, sides.values(), now)
    competitive = r["league_id"] != nt.FRIENDLY
    new = []
    for team in sides.values():
        snap = snaps.get((r["match_id"], team))
        if snap is not None:
            xi = rg.announced_starters(session, snap.starters)
            new.append(rg.TeamMatch(r["match_id"], team, r["kickoff"], competitive, xi))
    got = rg.measure([*hist, *new]).filter(pl.col("match_id") == r["match_id"])
    by = {t: (x, n) for t, x, n in got.select("team_id", "x", "regulars").iter_rows()}
    out: dict[str, Any] = {"from_announced": fallback}
    for side, team in sides.items():
        x, n = by.get(team, (None, None))
        out[f"x_{side}"], out[f"regulars_{side}"] = x, n
        out[f"xi_{side}"] = (r["match_id"], team) in snaps
    out["x"] = (out["x_home"] or 0.0) - (out["x_away"] or 0.0)
    out["has_x"] = out["x_home"] is not None or out["x_away"] is not None
    return out


def run(session: Session, store: RawStore, now: datetime | None = None,
        loader: Any = None) -> Report:  # fmt: skip
    """Write the due pairs (idempotent: a match already written is never written again)."""
    now = now or datetime.now(UTC)
    report = Report()
    start = rl.opens()
    if now + LOOKAHEAD < start:
        return report
    fx = nl.upcoming(session, store, now, LOOKAHEAD)
    fx = fx.filter(pl.col("kickoff") >= start) if fx.height else fx
    if fx.is_empty():
        return report
    S = models.NationalShadow
    ids = fx["match_id"].to_list()
    done = set(session.scalars(
        select(S.match_id).where(S.match_id.in_(ids), S.challenger == CHALLENGER,
                                 S.horizon == HORIZON)
    ))  # fmt: skip
    snaps = announced(session, ids, now)
    todo = [r for r in fx.iter_rows(named=True) if r["match_id"] not in done and (
        all((r["match_id"], t) in snaps for t in (r["home"], r["away"]))
        or now >= r["kickoff"] - LAST_CALL)]  # fmt: skip
    if not todo:
        return report
    found = pairs(session, now)
    load = loader or (lambda run_: nl.load(store, run_))
    cache: dict[int, dict[str, Any]] = {}
    rows = []
    for r in todo:
        pair = next(((t, s) for t, s in found if ns.current(t, r["kickoff"])), None)
        if pair is None:
            report.no_pair += 1
            continue
        t, s = pair
        for run_ in (t, s):
            if run_.model_run_id not in cache:
                cache[run_.model_run_id] = load(run_)
        as_of = _utc(t.as_of)  # type: ignore[arg-type]
        if as_of > now:
            raise ValueError(f"refit {t.model_run_id} is from the future")  # never leak
        cov = side_x(session, store, r, snaps, now)
        m_t = ns.matrix(cache[t.model_run_id], {**r, "x": cov["x"]}, as_of,
                        int(t.manifest["n_months"]))  # fmt: skip
        m_s = ns.matrix(cache[s.model_run_id], {**r, "x": None}, as_of,
                        int(s.manifest["n_months"]))  # fmt: skip
        rows += [nts.shadow_row(r["match_id"], arm, run_, now, cov, m, CHALLENGER, HORIZON)
                 for arm, run_, m in ((CHALLENGER, t, m_t), (SERVED, s, m_s))]  # fmt: skip
        report.written[HORIZON] = report.written.get(HORIZON, 0) + 1
    session.add_all(rows)
    session.flush()
    return report
