"""Player profile (spec §16.9; D91): the current P3-d0 rates against the cold-start prior
(`adatta.sim.player_rates`), the season record, slot codes, ramps and last squads
(`adatta.sim.player_profile`), the next match's selection projection and the status history
from the database. Every stored player; rates for the ten bundle leagues (D91 (2)). Youth
players are shown like senior ones (D60). Read-only; 0 API-Football requests."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import polars as pl
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.api import schemas as sc
from adatta.db import models
from adatta.features import rates as fr
from adatta.sim import player_profile as pp
from adatta.sim import player_rates as pr

REFRESH_S = 3600  # a newer build or fit is picked up at most hourly per process
SEARCH_LIMIT = 50
MOSTLY_PRIOR = 0.5
STAT_LABEL = {
    "goals": "Goals",
    "assists": "Assists",
    "shots_on": "Shots on target",
    "key_passes": "Key passes",
    "tackles": "Tackles",
    "yellow": "Yellow cards",
}
LINE_NAME = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Forward"}
RATES_NOTE = ("Per 90 minutes, for a start in the player's usual position and latest league, "
              "from the current fit of the player-rate model (P3-d0: validated on dev, not "
              "judged live), on appearances in the 730 days before its date. The prior is "
              "the rate the model gives a new player in that position and league; the data "
              "weight says how far this player's own record has moved the estimate (0: the "
              "prior alone; near 1: their record). Intervals are 90%.")  # fmt: skip
NOT_AVAILABLE = [
    sc.TeamNotAvailable(term="WOWY partnerships", reason="With-or-without-you terms are a "
                        "backlog item (§16.9): not built."),
    sc.TeamNotAvailable(term="Cohesion partnerships", reason="Cohesion terms are a backlog "
                        "item (§16.9): not built."),
    sc.TeamNotAvailable(term="Scorer forecasts", reason="Goalscorer and assist forecasts "
                        "(P3-e) are not shown before their live verdict, read once after "
                        "2027-06-15, as on the match page."),
    sc.TeamNotAvailable(term="Market value", reason="Transfermarkt values wait for the "
                        "licensing review."),
    sc.TeamNotAvailable(term="Rates by slot", reason="The rates are by line (G/D/M/F): the "
                        "slot-code variant needs positional grids for every season of the "
                        "window, which the stored lineups lack from mid-2024."),
]  # fmt: skip


@dataclass
class Players:
    store: RawStore
    _prof: pp.Profile | None = None
    _rates: tuple[pl.DataFrame, dict[str, Any]] | None = None
    _at: float = 0.0
    _names: dict[str, dict[Any, str]] = field(default_factory=dict)

    def data(self) -> tuple[pp.Profile | None, tuple[pl.DataFrame, dict[str, Any]] | None]:
        if self._at == 0.0 or time.monotonic() - self._at > REFRESH_S:
            self._prof = pp.load(self.store) or self._prof
            self._rates = pr.load(self.store) or self._rates
            self._at = time.monotonic()
        return self._prof, self._rates


def _teams(session: Session, ids: set[int]) -> dict[int, str]:
    T = models.Team
    if not ids:
        return {}
    return {int(i): str(n) for i, n in session.execute(
        select(T.team_id, T.name).where(T.team_id.in_(ids))).all()}  # fmt: skip


def _comps(session: Session, refs: set[str]) -> dict[str, str]:
    C = models.Competition
    if not refs:
        return {}
    rows = session.execute(select(C.source_ref, C.name, C.country)
                           .where(C.source_ref.in_(refs))).all()  # fmt: skip
    return {str(r): f"{n}" + (f" ({c})" if c else "") for r, n, c in rows}


def _current(seasons: pl.DataFrame) -> pl.DataFrame:
    """Each player's latest team and competition (by last appearance), with that season's
    appearances and minutes there."""
    return (
        seasons.sort("last")
        .group_by("player_id")
        .agg(pl.all().last())
        .with_columns(
            line=pl.concat_list([f"n_{x}" for x in fr.LINES])
            .list.arg_max()
            .replace_strict(dict(enumerate(fr.LINES)), return_dtype=pl.Utf8)
        )
    )


def _row(r: dict[str, Any], name: str, teams: dict[int, str],
         comps: dict[str, str]) -> sc.PlayerListRow:  # fmt: skip
    tid = r.get("team_id")
    has = r.get("apps") is not None and (r.get("apps") or 0) > 0
    return sc.PlayerListRow(player_id=int(r["player_id"]), name=name,
                            team_id=int(tid) if tid is not None else None,
                            team=teams.get(int(tid)) if tid is not None else None,
                            competition=comps.get(str(r.get("league_ref"))),
                            season=r.get("season"), apps=int(r.get("apps") or 0),
                            minutes=int(r.get("minutes") or 0),
                            line=LINE_NAME.get(r.get("line") or "") if has else None)  # fmt: skip


def match_rank(name: str, q: str) -> int:
    """How well a name matches the search: 0 the whole name or one of its words, 1 the start
    of the name or of a word, 2 anywhere else ("Saka" ranks B. Saka before A. Wan-Bissaka)."""
    n, q = name.lower(), q.lower().strip()
    words = [w for w in re.split(r"[\s.\-']+", n) if w]
    if n == q or q in words:
        return 0
    return 1 if n.startswith(q) or any(w.startswith(q) for w in words) else 2


def search(session: Session, p: Players, q: str) -> sc.PlayerList:
    q = q.strip()
    if len(q) < 2:
        return sc.PlayerList(q=q, players=[], note="Type at least two letters of a name.")
    P = models.Player
    found = session.execute(select(P.player_id, P.name).where(P.name.ilike(f"%{q}%"))
                            .limit(500)).all()  # fmt: skip
    prof, _ = p.data()
    names = {int(i): str(n) for i, n in found}
    cur = (_current(prof.tables["seasons"].filter(pl.col("player_id").is_in(list(names))))
           if prof else pl.DataFrame())  # fmt: skip
    by = {int(r["player_id"]): r for r in cur.iter_rows(named=True)} if cur.height else {}
    teams = _teams(session, {int(r["team_id"]) for r in by.values()})
    comps = _comps(session, {str(r["league_ref"]) for r in by.values()})
    epoch = datetime(1900, 1, 1, tzinfo=UTC)
    last = {i: by[i]["last"] if i in by else epoch for i in names}
    order = sorted(names, key=lambda i: (last[i], names[i]), reverse=True)  # latest first
    order.sort(key=lambda i: match_rank(names[i], q))  # closest matches first, stable
    rows = [_row(by.get(i, {"player_id": i}), names[i], teams, comps) for i in order]
    if not rows:
        note = ("No player matches. Names are stored as the provider gives them, often an "
                "initial and a surname (B. Saka): try the surname.")  # fmt: skip
    elif len(rows) == 1:
        note = "1 player matches"
    elif len(rows) <= SEARCH_LIMIT:
        note = f"{len(rows)} players match"
    else:
        note = (f"{len(rows)}{'+' if len(found) == 500 else ''} match; the first {SEARCH_LIMIT} "
                "are shown: whole words first, then the most recently active")  # fmt: skip
    return sc.PlayerList(q=q, players=rows[:SEARCH_LIMIT], note=note)


def squad(session: Session, p: Players, team_id: int) -> list[sc.PlayerListRow]:
    """This season's players with minutes for the team (its latest season in the record)."""
    prof, _ = p.data()
    if prof is None:
        return []
    s = prof.tables["seasons"].filter(pl.col("team_id") == team_id)
    if s.is_empty():
        return []
    s = s.filter(pl.col("season") == s["season"].max())
    s = (s.group_by("player_id").agg(pl.col("apps", "minutes").sum(), pl.col("season").first(),
                                     *[pl.col(f"n_{x}").sum() for x in fr.LINES])
         .filter(pl.col("apps") > 0).with_columns(team_id=pl.lit(team_id),
                                                 league_ref=pl.lit(None, pl.Utf8))
         .with_columns(line=pl.concat_list([f"n_{x}" for x in fr.LINES]).list.arg_max()
                       .replace_strict(dict(enumerate(fr.LINES)), return_dtype=pl.Utf8))
         .sort("minutes", descending=True))  # fmt: skip
    P = models.Player
    names = {
        int(i): str(n)
        for i, n in session.execute(
            select(P.player_id, P.name).where(P.player_id.in_(s["player_id"].to_list()))
        ).all()
    }
    teams = _teams(session, {team_id})
    return [_row(r, names.get(int(r["player_id"]), "?"), teams, {})
            for r in s.iter_rows(named=True)]  # fmt: skip


def _rates(player_id: int, rates: tuple[pl.DataFrame, dict[str, Any]] | None,
           comps: dict[str, str]) -> sc.PlayerRates:  # fmt: skip
    if rates is None:
        return sc.PlayerRates(as_of=None, league=None, line=None, rates=[], note=RATES_NOTE,
                              reason="No current fit of the rate model is stored yet.")  # fmt: skip
    df, meta = rates
    mine = df.filter(pl.col("player_id") == player_id)
    as_of = datetime.fromisoformat(meta["as_of"])
    if mine.is_empty():
        return sc.PlayerRates(as_of=as_of, league=None, line=None, rates=[], note=RATES_NOTE,
                              reason="No rate: no appearance in the rate model's ten leagues "
                                     "(the five bundles' top two divisions) in the 730 days "
                                     "before the fit.")  # fmt: skip
    order = {s: i for i, s in enumerate(fr.STATS)}
    rows = sorted(mine.iter_rows(named=True), key=lambda r: order.get(r["stat"], 99))
    first = rows[0]
    return sc.PlayerRates(
        as_of=as_of, league=comps.get(str(first["league_ref"]), str(first["league_ref"])),
        line=LINE_NAME.get(first["line"]), note=RATES_NOTE, reason=None,
        rates=[sc.PlayerRate(stat=r["stat"], label=STAT_LABEL.get(r["stat"], r["stat"]),
                             rate=r["rate"], lo=r["rate_lo"], hi=r["rate_hi"],
                             prior=r["prior"], prior_lo=r["prior_lo"], prior_hi=r["prior_hi"],
                             weight=r["weight"], count=int(r["Y"]), nineties=r["E90"],
                             fixed=bool(r["fixed"]),
                             mostly_prior=bool(r["weight"] < MOSTLY_PRIOR) and not r["fixed"])
               for r in rows],
    )  # fmt: skip


def profile(session: Session, p: Players, player_id: int) -> sc.PlayerProfile | None:
    P = models.Player
    me = session.execute(select(P.name, P.birth_date).where(P.player_id == player_id)).first()
    if me is None:
        return None
    prof, rates = p.data()
    t = prof.tables if prof else {}
    seasons = t["seasons"].filter(pl.col("player_id") == player_id) if t else pl.DataFrame()
    slots = t["slots"].filter(pl.col("player_id") == player_id) if t else pl.DataFrame()
    recent = t["recent"].filter(pl.col("player_id") == player_id) if t else pl.DataFrame()
    ramp = t["ramps"].filter(pl.col("player_id") == player_id) if t else pl.DataFrame()
    now = datetime.now(UTC)
    nxt = _next(session, player_id, now)
    status = _status(session, player_id)
    team_ids = ({int(x) for x in seasons["team_id"].to_list()} if seasons.height else set()) \
        | ({int(x) for x in recent["team_id"].to_list()} if recent.height else set()) \
        | ({int(x) for x in ramp["team_id"].to_list()} if ramp.height else set()) \
        | {s[1] for s in status}  # fmt: skip
    if rates is not None:
        team_ids |= {int(x) for x in rates[0].filter(pl.col("player_id") == player_id)
                     ["team_id"].to_list()}  # fmt: skip
    refs = ({str(x) for x in seasons["league_ref"].to_list()} if seasons.height else set()) | (
        {str(x) for x in recent["league_ref"].to_list()} if recent.height else set()
    )
    if rates is not None:
        refs |= {str(x) for x in rates[0].filter(pl.col("player_id") == player_id)
                 ["league_ref"].to_list()}  # fmt: skip
    teams, comps = _teams(session, team_ids), _comps(session, refs)
    cur = _current(seasons).row(0, named=True) if seasons.height else None
    bd = me[1]
    age = None
    if bd is not None:
        b = bd.astimezone(UTC).date()
        age = now.year - b.year - ((now.month, now.day) < (b.month, b.day))
    return sc.PlayerProfile(
        player_id=player_id, name=str(me[0]), birth_date=bd, age=age,
        team_id=int(cur["team_id"]) if cur else None,
        team=teams.get(int(cur["team_id"])) if cur else None,
        line=LINE_NAME.get(cur["line"]) if cur and cur["apps"] else None,
        built_at=prof.built_at if prof else None,
        rates=_rates(player_id, rates, comps),
        seasons=[sc.PlayerSeason(
            season=r["season"], team_id=r["team_id"], team=teams.get(r["team_id"], "?"),
            competition=comps.get(str(r["league_ref"]), str(r["league_ref"])), apps=r["apps"],
            starts=r["starts"], bench=r["bench"], minutes=r["minutes"] or 0,
            goals=r["goals"] or 0, assists=r["assists"] or 0, yellow=r["yellow"] or 0,
            red=r["red"] or 0, lines={x: r[f"n_{x}"] for x in fr.LINES if r[f"n_{x}"]},
        ) for r in seasons.sort("first", descending=True).iter_rows(named=True)],
        slots=[sc.PlayerSlots(season=int(s), positional=bool(g["positional"].any()),
                              slots={str(c): int(n) for c, n in
                                     g.group_by("slot").agg(pl.col("n").sum())
                                     .sort("n", descending=True).iter_rows()})
               for (s,), g in slots.group_by(["season"]) if g.height]
        if slots.height else [],
        ramp=_ramp(ramp, teams),
        next=nxt, status=[x[0] for x in status],
        recent=[sc.PlayerApp(
            match_id=r["match_id"], kickoff=r["kickoff"], team=teams.get(r["team_id"], "?"),
            competition=comps.get(str(r["league_ref"]), str(r["league_ref"])),
            started=bool(r["started"]), minutes=int(r["minutes"] or 0), pos=r["pos"],
            goals=int(r["goals"] or 0), assists=int(r["assists"] or 0),
            yellow=int(r["yellow"] or 0), red=int(r["red"] or 0),
        ) for r in recent.sort("kickoff", descending=True).iter_rows(named=True)],
        not_available=NOT_AVAILABLE,
    )  # fmt: skip


def _ramp(ramp: pl.DataFrame, teams: dict[int, str]) -> sc.PlayerRamp | None:
    if ramp.is_empty():
        return None
    r = ramp.row(0, named=True)
    return sc.PlayerRamp(team=teams.get(int(r["team_id"]), "?"), new_club=bool(r["new_club"]),
                         new_n=r["new_n"] if r["new_club"] else None, new_of=fr.NEW_CLUB_N,
                         ret=bool(r["ret"]), ret_n=r["ret_n"] if r["ret"] else None,
                         ret_of=fr.RETURN_N)  # fmt: skip


def _next(session: Session, player_id: int, now: datetime) -> list[sc.PlayerNext]:
    """Upcoming matches' latest selection projection (P3-b, served)."""
    L, M, T = models.LineupProjection, models.Match, models.Team
    latest = (select(L.match_id, func.max(L.generated_at).label("g"))
              .join(M, M.match_id == L.match_id)
              .where(L.player_id == player_id, M.kickoff_time > now)
              .group_by(L.match_id).subquery())  # fmt: skip
    H, A = T.__table__.alias("h"), T.__table__.alias("a")
    rows = session.execute(
        select(L.match_id, M.kickoff_time, H.c.name, A.c.name, L.p_start, L.p_bench, L.p_out,
               L.emin, L.status, L.generated_at)
        .join(latest, (latest.c.match_id == L.match_id) & (latest.c.g == L.generated_at))
        .join(M, M.match_id == L.match_id)
        .join(H, H.c.team_id == M.home_team_id).join(A, A.c.team_id == M.away_team_id)
        .where(L.player_id == player_id).order_by(M.kickoff_time).limit(3)
    ).all()  # fmt: skip
    return [sc.PlayerNext(match_id=r[0], kickoff=r[1], home=r[2], away=r[3], p_start=r[4],
                          p_bench=r[5], p_out=r[6], emin=r[7], status=r[8], generated_at=r[9])
            for r in rows]  # fmt: skip


def _status(session: Session, player_id: int) -> list[tuple[sc.PlayerStatus, int]]:
    """Status changes from the captured injury feed (since 2026-11-05): one row per distinct
    (status, reason, team), at its first sighting, newest first."""
    S, T = models.PlayerStatusSnapshot, models.Team
    rows = session.execute(
        select(S.observed_at, S.published_at, S.status, S.reason, S.expected_return, S.team_id,
               T.name, S.match_id)
        .join(T, T.team_id == S.team_id).where(S.player_id == player_id)
        .order_by(S.observed_at)
    ).all()  # fmt: skip
    out: list[tuple[sc.PlayerStatus, int]] = []
    last: tuple[Any, ...] | None = None
    for r in rows:
        key = (r[2], r[3], r[5])
        if key == last:
            continue
        last = key
        out.append(
            (
                sc.PlayerStatus(
                    seen=r[1] or r[0],
                    status=r[2],
                    reason=r[3],
                    expected_return=r[4],
                    team=r[6],
                    match_id=r[7],
                ),
                int(r[5]),
            )
        )
    return out[::-1]
