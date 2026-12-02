"""Team profile (spec §16.9; D89): the champion's strength trajectory refit by refit (the
summary table of `adatta.sim.team_profile` plus any newer live refit), the current
parameters with intervals and ranks, recent 90' results, the manager and his formations.
The five bundles' teams only (D89 (1)). Read-only; 0 API-Football requests."""

from __future__ import annotations

import io
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import polars as pl
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import FINISHED, SOURCE_ID
from adatta.adapters.storage import RawStore, try_get
from adatta.api import schemas as sc
from adatta.db import models
from adatta.sim import team_profile as tp

REFRESH_S = 3600  # newer live refits are picked up at most hourly per process
FORMATIONS = "players/lineups/v1"
RECENT = 10
NOT_AVAILABLE = [
    sc.TeamNotAvailable(term="Form", reason="Not in the production model: the AR(1) form term "
                        "failed its dev gate on mixing and accuracy, with no sign of form "
                        "(PHASE1B_TASKS \"AR(1) form\", run 42267331196)."),
    sc.TeamNotAvailable(term="Q_league context", reason="Not in the production model: C1 "
                        "(strength across leagues) failed its dev gate (D45)."),
    sc.TeamNotAvailable(term="Manager-change widening", reason="Not in the production model: "
                        "it failed its dev gate on accuracy (PHASE1B_TASKS \"Manager-change "
                        "widening\", run 42367775370). A change is marked on the chart but "
                        "does not widen the interval."),
]  # fmt: skip
HISTORY_NOTE = ("Each point is one weekly refit of the champion as it stood then, fitted on "
                "results observable at its date: no hindsight. The band is the 90% interval; "
                "it widens for 16 weeks at a season start (the reset, D21).")  # fmt: skip


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


@dataclass
class Teams:
    store: RawStore
    model_name: str
    _table: pl.DataFrame | None = None
    _at: float = 0.0
    _formations: pl.DataFrame | None = None
    _names: dict[int, str] = field(default_factory=dict)

    def table(self, session: Session) -> pl.DataFrame:
        if self._table is not None and time.monotonic() - self._at < REFRESH_S:
            return self._table
        base = self._table
        if base is None:
            raw = try_get(self.store, tp.KEY)
            base = pl.read_parquet(io.BytesIO(raw)) if raw is not None else pl.DataFrame()
        # live refits newer than the table, as the model saw them (the table is rebuilt by
        # `python -m adatta.sim.team_profile build`)
        last = ({b: _utc(t) for b, t in base.group_by("bundle").agg(pl.col("as_of").max())
                 .iter_rows()} if base.height else {})  # fmt: skip
        newer = tp.live_refits(session, self.store, self.model_name, last)
        self._table = tp.merge(base, tp.live_rows(newer)) if newer else base
        self._at = time.monotonic()
        return self._table

    def formations(self) -> pl.DataFrame:
        if self._formations is None:
            raw = try_get(self.store, f"{FORMATIONS}/latest.json")
            digest = next(iter(json.loads(raw).values())) if raw else None
            data = try_get(self.store, f"{FORMATIONS}/{digest}/formations.parquet") if digest \
                else None  # fmt: skip
            self._formations = (pl.read_parquet(io.BytesIO(data))
                                .select("match_id", "team_id", "kickoff", "formation")
                                if data else pl.DataFrame())  # fmt: skip
        return self._formations


def _term(r: dict[str, Any], k: str) -> sc.TeamTerm:
    return sc.TeamTerm(mean=r[k], lo=r[f"{k}_lo"], hi=r[f"{k}_hi"])


def _point(r: dict[str, Any]) -> sc.TeamPoint:
    return sc.TeamPoint(
        as_of=r["as_of"], source=r["source"], league_id=r["league_id"], n_train=r["n_train"],
        prior_dominated=r["n_train"] < tp.PRIOR_DOMINATED,
        attack=_term(r, "attack"), defence=_term(r, "defence"), home=_term(r, "home"),
        strength=_term(r, "strength"), rank_attack=r.get("rank_attack"),
        rank_defence=r.get("rank_defence"), rank_strength=r.get("rank_strength"),
        n_league=r.get("n_league"),
    )  # fmt: skip


def _league_names(session: Session, ids: list[int]) -> dict[str, str]:
    C = models.Competition
    return {str(r[0]): str(r[1]) for r in session.execute(
        select(C.source_ref, C.name).where(C.source_id == SOURCE_ID,
                                           C.source_ref.in_([str(i) for i in ids])))}  # fmt: skip


def listing(session: Session, t: Teams) -> sc.TeamList:
    """Each team's latest point, active teams of the latest refit of each bundle."""
    tab = t.table(session)
    latest = tab.group_by("bundle").agg(pl.col("as_of").max())
    cur = tab.join(latest, on=["bundle", "as_of"]).filter(pl.col("active"))
    T = models.Team
    ids = cur["team_id"].to_list()
    names = {int(i): str(n) for i, n in session.execute(
        select(T.team_id, T.name).where(T.team_id.in_(ids)))}  # fmt: skip
    leagues = _league_names(session, cur["league_id"].unique().to_list())
    rows = [sc.TeamListRow(team_id=r["team_id"], name=names.get(r["team_id"], str(r["team_id"])),
                           bundle=r["bundle"], league_id=r["league_id"],
                           league=leagues.get(str(r["league_id"]), str(r["league_id"])),
                           rank_strength=r["rank_strength"], n_league=r["n_league"],
                           strength=_term(r, "strength"), as_of=r["as_of"])
            for r in cur.sort("bundle", "league_id", "rank_strength")
            .iter_rows(named=True)]  # fmt: skip
    return sc.TeamList(teams=rows, scope="The five bundles' teams (D89): the champion's latest "
                       "refit. C2 and national teams are later items.")  # fmt: skip


def profile(session: Session, t: Teams, team_id: int) -> sc.TeamProfile | None:
    tab = t.table(session)
    mine = tab.filter(pl.col("team_id") == team_id).sort("as_of")
    team = session.get(models.Team, team_id)
    if mine.height == 0 or team is None:
        return None
    points = [_point(r) for r in mine.iter_rows(named=True)]
    cur = mine.row(-1, named=True)
    leagues = _league_names(session, mine["league_id"].unique().to_list())
    first = _utc(mine["as_of"].to_list()[0])
    return sc.TeamProfile(
        team_id=team_id, name=team.name, country=team.country, team_level=team.team_level,
        bundle=cur["bundle"], league=leagues.get(str(cur["league_id"]), str(cur["league_id"])),
        model=t.model_name, current=points[-1], trajectory=points,
        markers=_markers(session, team_id, mine["league_id"].unique().to_list(), first),
        league_names=leagues, recent=_recent(session, team_id),
        manager=_manager(session, t, team_id), not_available=NOT_AVAILABLE,
        history_note=HISTORY_NOTE,
    )  # fmt: skip


def _markers(session: Session, team_id: int, leagues: list[int],
             since: datetime) -> list[sc.TeamMarker]:  # fmt: skip
    M, S, C = models.Match, models.Season, models.Competition
    out = []
    for year, start in session.execute(
        select(S.year, func.min(M.kickoff_time)).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in leagues]),
               or_(M.home_team_id == team_id, M.away_team_id == team_id))
        .group_by(S.year)):  # fmt: skip
        if start is not None and _utc(start) >= since:
            out.append(sc.TeamMarker(at=_utc(start), kind="season",
                                     label=f"{year}/{(year + 1) % 100:02d} starts"))  # fmt: skip
    T, G = models.ManagerTenure, models.Manager
    for name, kick in session.execute(
        select(G.name, M.kickoff_time).join(T, T.manager_id == G.manager_id)
        .join(M, M.match_id == T.first_match_id)
        .where(T.team_id == team_id, T.superseded_at.is_(None))):  # fmt: skip
        if kick is not None and _utc(kick) >= since:
            out.append(sc.TeamMarker(at=_utc(kick), kind="manager",
                                     label=f"{name or 'new manager'} takes over"))  # fmt: skip
    return sorted(out, key=lambda m: m.at)


def _recent(session: Session, team_id: int) -> list[sc.TeamResult]:
    M, R, S, C, T = models.Match, models.MatchResult, models.Season, models.Competition, models.Team
    rows = session.execute(
        select(M.match_id, M.kickoff_time, C.name, M.home_team_id, M.away_team_id,
               R.home_goals_nt, R.away_goals_nt)
        .join(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(or_(M.home_team_id == team_id, M.away_team_id == team_id),
               M.status.in_(FINISHED), R.home_goals_nt.is_not(None))
        .order_by(M.kickoff_time.desc()).limit(RECENT)).all()  # fmt: skip
    opp_ids = {r[4] if r[3] == team_id else r[3] for r in rows}
    names = {int(i): str(n) for i, n in session.execute(
        select(T.team_id, T.name).where(T.team_id.in_(opp_ids)))}  # fmt: skip
    out = []
    for mid, kick, comp, h, a, hg, ag in rows:
        home = h == team_id
        gf, ga = (int(hg or 0), int(ag or 0)) if home else (int(ag or 0), int(hg or 0))
        out.append(sc.TeamResult(
            match_id=mid, kickoff=_utc(kick), competition=comp, venue="home" if home else "away",
            opponent=names.get(a if home else h, "?"), goals_for=gf, goals_against=ga,
            result="W" if gf > ga else "D" if gf == ga else "L"))  # fmt: skip
    return out


def _manager(session: Session, t: Teams, team_id: int) -> sc.TeamManager | None:
    """The latest spell in `manager_tenure`, and the formations of the team's lineups since
    it began (the stored lineup table, then the captured lineups)."""
    T, G, M = models.ManagerTenure, models.Manager, models.Match
    row = session.execute(
        select(G.name, M.kickoff_time, T.n_matches).join(T, T.manager_id == G.manager_id)
        .join(M, M.match_id == T.first_match_id)
        .where(T.team_id == team_id, T.superseded_at.is_(None))
        .order_by(M.kickoff_time.desc()).limit(1)).first()  # fmt: skip
    if row is None:
        return None
    name, since, n = row[0], _utc(row[1]) if row[1] else None, int(row[2])
    seen: dict[int, str] = {}
    f = t.formations()
    if f.height and since is not None:
        for mid, form in f.filter((pl.col("team_id") == team_id) & (pl.col("kickoff") >= since)
                                  & pl.col("formation").is_not_null()).select(
                                      "match_id", "formation").iter_rows():  # fmt: skip
            seen[int(mid)] = str(form)
    L = models.LineupSnapshot
    q = (
        select(L.match_id, L.formation)
        .join(M, M.match_id == L.match_id)
        .where(L.team_id == team_id, L.formation.is_not(None))
    )
    if since is not None:
        q = q.where(M.kickoff_time >= since)
    for mid, form in session.execute(q):
        seen[int(mid)] = str(form)
    return sc.TeamManager(name=name, since=since, matches=n,
                          formations=Counter(seen.values()).most_common())  # fmt: skip
