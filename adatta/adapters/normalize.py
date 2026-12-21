"""Turn API-Football fixture payloads into normalised rows. Idempotent upserts by source_ref."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Any, NamedTuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.db import models

SOURCE_ID = "api_football"
FINISHED = {"FT", "AET", "PEN"}
# The provider says the match has not been played (not started, postponed, cancelled): a
# current result on it is withdrawn, as when an abandoned match listed FT is re-dated for a
# replay (Wales Premier League fixture 1576031, December 2026)
UNPLAYED = {"TBD", "NS", "PST", "CANC", "Canc"}

# League rounds as the provider labels them: "Regular Season - n", and in leagues split into
# groups under one id each "Girone A - n" (Serie C) or "Group 1 - n" (Primera RFEF), either
# with an optional "2nd Phase". Play-offs, play-outs, deciders and UEFA's lettered
# "Group A - n" are not league rounds. Also usable as a Polars `str.contains` pattern.
REGULAR_ROUND = r"^(Regular Season|Girone [A-Z] - |Group [0-9]+ - )"
SECOND_PHASE = " - 2nd Phase - "
_REGULAR_ROUND = re.compile(REGULAR_ROUND)


def is_regular_round(label: str | None) -> bool:
    return bool(label) and _REGULAR_ROUND.match(str(label)) is not None


def is_second_phase(label: str | None) -> bool:
    return SECOND_PHASE in (label or "")


# A national side's level and gender from its name (docs/BEYOND_LEAGUES_PLAN.md, team level,
# gender as its own field): a final U15-U23 (or U-20) and a women's W in either order ("Canada W
# U17", "Canada U20 W"), a final B. Clubs in domestic leagues are not classified: a reserve side
# plays a senior league.
_AGE = re.compile(r"\s+U-?(1[5-9]|2[0-3])$")
_WOMEN = re.compile(r"\s+W$")
_B_SIDE = re.compile(r"\s+B$")


def _profile(name: str) -> tuple[str, str]:
    rest = name.strip()
    women = _WOMEN.search(rest) is not None
    rest = _WOMEN.sub("", rest)
    age = _AGE.search(rest)
    if age:
        rest = rest[: age.start()]
        women = women or _WOMEN.search(rest) is not None
        rest = _WOMEN.sub("", rest)
    level = f"u{age.group(1)}" if age else "b" if _B_SIDE.search(rest) else "senior"
    return ("women" if women else "men"), level


def team_level_of(name: str) -> str:
    """`senior`, `b` or `u15`-`u23` (levels only; gender is `gender_of`)."""
    return _profile(name)[1]


def gender_of(name: str) -> str:
    """`women` for a name with a women's W, else `men`."""
    return _profile(name)[0]


def ensure_source(session: Session) -> None:
    if session.get(models.Source, SOURCE_ID) is None:
        session.add(models.Source(source_id=SOURCE_ID, description="API-Football v3"))
        session.flush()


def ensure_competition(
    session: Session, *, league_id: int, name: str, country: str, level: str, tier: str,
    is_national: bool = False, gender: str = "men",
) -> models.Competition:  # fmt: skip
    comp = session.scalar(
        select(models.Competition).where(
            models.Competition.source_id == SOURCE_ID,
            models.Competition.source_ref == str(league_id),
        )
    )
    if comp is None:
        comp = models.Competition(
            source_id=SOURCE_ID,
            source_ref=str(league_id),
            name=name,
            country=country,
            level=level,
            tier=tier,
            is_national=is_national,
            gender=gender,
        )
        session.add(comp)
        session.flush()
    else:
        if is_national and not comp.is_national:
            comp.is_national = True
        if gender != "men" and comp.gender != gender:
            comp.gender = gender  # classed from the config, never back to men
    return comp


def ensure_season(session: Session, competition_id: int, year: int) -> models.Season:
    season = session.scalar(
        select(models.Season).where(
            models.Season.competition_id == competition_id, models.Season.year == year
        )
    )
    if season is None:
        season = models.Season(competition_id=competition_id, year=year)
        session.add(season)
        session.flush()
    return season


def ensure_team(session: Session, ref: str, name: str, country: str = "") -> models.Team:
    return _team(session, {"id": ref, "name": name}, country)


def ensure_player(session: Session, ref: str, name: str) -> models.Player:
    player = session.scalar(
        select(models.Player).where(
            models.Player.source_id == SOURCE_ID, models.Player.source_ref == ref
        )
    )
    if player is None:
        player = models.Player(source_id=SOURCE_ID, source_ref=ref, name=name)
        session.add(player)
        session.flush()
    return player


def _team(session: Session, t: dict[str, Any], country: str) -> models.Team:
    ref = str(t["id"])
    team = session.scalar(
        select(models.Team).where(models.Team.source_id == SOURCE_ID, models.Team.source_ref == ref)
    )
    if team is None:
        team = models.Team(source_id=SOURCE_ID, source_ref=ref, name=t["name"], country=country)
        session.add(team)
        session.flush()
    return team


class ScoreSplit(NamedTuple):
    home_goals_ht: int | None
    away_goals_ht: int | None
    home_goals_nt: int | None
    away_goals_nt: int | None
    home_goals_et: int | None
    away_goals_et: int | None
    home_pens: int | None
    away_pens: int | None


NT_PROVIDER, NT_EVENTS = "provider", "events"  # match_result.nt_basis


def keeps_events_split(cur: models.MatchResult, new: ScoreSplit, fx: dict[str, Any]) -> bool:
    """A 90' score taken from the goal events (Stage A, A0) stays through a fixture re-ingest
    while the provider's half-time, shootout and total goals still agree with it."""
    if cur.nt_basis != NT_EVENTS:
        return False
    goals = fx.get("goals") or {}
    if goals.get("home") is None or goals.get("away") is None:
        return False
    hn, he, an, ae = cur.home_goals_nt, cur.home_goals_et, cur.away_goals_nt, cur.away_goals_et
    if hn is None or he is None or an is None or ae is None:
        return False
    rest = (cur.home_goals_ht, cur.away_goals_ht, cur.home_pens, cur.away_pens)
    same_rest = rest == (new.home_goals_ht, new.away_goals_ht, new.home_pens, new.away_pens)
    return same_rest and (hn + he, an + ae) == (int(goals["home"]), int(goals["away"]))


def _score_of(r: models.MatchResult) -> ScoreSplit:
    return ScoreSplit(
        r.home_goals_ht,
        r.away_goals_ht,
        r.home_goals_nt,
        r.away_goals_nt,
        r.home_goals_et,
        r.away_goals_et,
        r.home_pens,
        r.away_pens,
    )


def _side(score: dict[str, Any], key: str, side: str) -> int | None:
    part = score.get(key) or {}
    v = part.get(side)
    return int(v) if v is not None else None


def _normal_time(goals: int | None, ft: int | None, et: int | None) -> int | None:
    """90' goals. `goals` is the provider's total (incl. ET); `score.fulltime` should be the
    90' score [verify in audit]. Accept fulltime only if it reconciles with goals and ET;
    otherwise return None rather than guess (principle 8: no imputed fiction)."""
    et0 = et or 0
    if ft is not None and goals is not None:
        if ft + et0 == goals:
            return ft
        if ft == goals and et is not None:  # provider reported fulltime cumulatively
            return goals - et0
        return None
    if ft is not None:
        return ft
    if goals is not None and et is not None:
        return goals - et
    return None


def split_score(fx: dict[str, Any]) -> ScoreSplit:
    """Separate normal-time, extra-time (ET-only) and shootout scores from a fixture payload."""
    status = fx["fixture"]["status"]["short"]
    score = fx.get("score") or {}
    goals = fx.get("goals") or {}
    went_et = status in {"AET", "PEN"}
    out: list[int | None] = []
    for side in ("home", "away"):
        g = goals.get(side)
        g = int(g) if g is not None else None
        et = _side(score, "extratime", side) if went_et else None
        if went_et and et is None and g is not None:
            nt = None  # cannot separate ET from the total
        elif went_et:
            nt = _normal_time(g, _side(score, "fulltime", side), et)
        else:  # no extra time played: total goals are the 90' score
            ft = _side(score, "fulltime", side)
            if g is None:
                nt = ft
            elif ft is None or ft == g:
                nt = g
            else:
                nt = None  # total and 90' disagree with no ET: don't guess
        out += [_side(score, "halftime", side), nt, et]
    h_ht, h_nt, h_et, a_ht, a_nt, a_et = out
    pens_h = _side(score, "penalty", "home") if status == "PEN" else None
    pens_a = _side(score, "penalty", "away") if status == "PEN" else None
    return ScoreSplit(h_ht, a_ht, h_nt, a_nt, h_et, a_et, pens_h, pens_a)


def chunks(xs: list[Any], n: int = 500) -> Iterator[list[Any]]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def _in_men_clubs(session: Session, team_ids: list[int]) -> set[int]:
    """The teams among `team_ids` with a match in a men's club competition."""
    M, S, C = models.Match, models.Season, models.Competition
    found: set[int] = set()
    for part in chunks(team_ids):
        for col in (M.home_team_id, M.away_team_id):
            found |= set(session.scalars(
                select(col).distinct().join(S, S.season_id == M.season_id)
                .join(C, C.competition_id == S.competition_id)
                .where(C.gender == "men", C.is_national.is_(False), col.in_(part))
            ))  # fmt: skip
    return found


def _known_clubs(session: Session, teams: list[models.Team]) -> set[int]:
    """The teams among `teams` (none national) that a national-team competition must not flag
    national: those with a match in a club competition, and those the provider was asked about
    (`adatta teams-level`, a stored /teams payload) that stayed clubs. A club that plays a
    national side (a friendly) stays a club; before 2026-12-19 such loads re-flagged clubs
    `teams-level` had cleared."""
    if not teams:
        return set()
    M, S, C, R = models.Match, models.Season, models.Competition, models.RawPayload
    ids = [t.team_id for t in teams]
    found: set[int] = set()
    for part in chunks(ids):
        for col in (M.home_team_id, M.away_team_id):
            found |= set(session.scalars(
                select(col).distinct().join(S, S.season_id == M.season_id)
                .join(C, C.competition_id == S.competition_id)
                .where(C.is_national.is_(False), col.in_(part))
            ))  # fmt: skip
    params = session.scalars(select(R.params).where(R.endpoint == "/teams"))
    asked = {str(p.get("id")) for p in params if isinstance(p, dict)}
    return found | {t.team_id for t in teams if t.source_ref in asked}


def _club_level(name: str, level: str) -> str:
    """A youth club side's level: from its name if it carries one, else its competition's."""
    own = team_level_of(name)
    return own if own != "senior" else level


def teams_by_ref(
    session: Session,
    teams: dict[str, str],
    country: str = "",
    national: bool = False,
    gender: str = "men",
    level: str = "senior",
) -> dict[str, models.Team]:
    """Bulk get-or-create teams from {source_ref: name}: one SELECT per 500 refs, one flush.
    National sides (teams of a national-team competition) are stored with is_national, their
    own name as country, and a gender and team_level from the name; an existing row is
    upgraded, never downgraded, unless it is a known club (`_known_clubs`). Clubs take
    `gender` from their competition (D119): a club seen in a women's competition is a women's
    club; a men's competition never changes a club. Likewise a club first seen in a youth
    competition (`level` in YOUTH_LEVELS) takes its level from its name ("Arsenal U21") or else
    the competition's; a club with no age in its name already in a senior club competition keeps
    "senior" (a provider slip), and a senior competition never changes a club's level."""
    T = models.Team
    out: dict[str, models.Team] = {}
    for part in chunks(sorted(teams)):
        out.update(
            (t.source_ref, t)
            for t in session.scalars(
                select(T).where(T.source_id == SOURCE_ID, T.source_ref.in_(part))
            )
        )
    if national:
        kept = _known_clubs(session, [t for t in out.values() if not t.is_national])
        for t in out.values():
            if not t.is_national and t.team_id not in kept:
                t.is_national, t.country = True, t.name
                t.gender, t.team_level = _profile(t.name)
    elif gender != "men":
        # A club already in a men's club competition keeps its class: a women's fixture that
        # carries a men's club id is a provider slip (Sassuolo, Serie A Women 2018), D119 (c).
        men = _in_men_clubs(session, [t.team_id for t in out.values()])
        for t in out.values():
            if not t.is_national and t.gender != gender and t.team_id not in men:
                t.gender = gender
    youth = level in YOUTH_LEVELS and not national
    if youth:
        senior = _in_senior_clubs(
            session,
            [t.team_id for t in out.values() if not t.is_national and t.team_level == "senior"],
        )
        for t in out.values():
            if t.is_national or t.team_level != "senior":
                continue
            own = team_level_of(t.name)  # an age in the name always wins ("Newcastle U21")
            if own != "senior" or t.team_id not in senior:
                t.team_level = own if own != "senior" else level
    new = [
        T(source_id=SOURCE_ID, source_ref=ref, name=name,
          country=name if national else country, is_national=national,
          team_level=(team_level_of(name) if national
                      else _club_level(name, level) if youth else "senior"),
          gender=gender_of(name) if national else gender)
        for ref, name in teams.items()
        if ref not in out
    ]  # fmt: skip
    if new:
        session.add_all(new)
        session.flush()
        out.update((t.source_ref, t) for t in new)
    return out


def venue_key(fx: dict[str, Any]) -> tuple[str, str, str | None] | None:
    """(name, city, provider id) of a fixture's listed venue, or None when no name is given."""
    v = (fx.get("fixture") or {}).get("venue") or {}
    name = (v.get("name") or "").strip()
    if not name:
        return None
    ref = str(v["id"]) if v.get("id") is not None else None
    return name, (v.get("city") or "").strip(), ref


def name_key(text: str) -> str:
    """Accents, case, spaces and punctuation stripped: 'St. James’ Park' == 'St James Park'."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return "".join(ch for ch in plain.casefold() if ch.isalnum())


INTERNATIONAL = frozenset({"Europe", "World"})  # competition countries that are not one


def venues_by_key(
    session: Session, venues: dict[tuple[str, str], str | None], country: str
) -> dict[tuple[str, str], models.Venue]:
    """Bulk get-or-create venues from {(name, city): provider id}. A known venue gains the
    provider id if it had none; nothing else is overwritten (coordinates are geocoded later)."""
    V = models.Venue
    out: dict[tuple[str, str], models.Venue] = {}
    names = sorted({name for name, _ in venues})
    for part in chunks(names):
        out.update(
            ((v.name, v.city), v)
            for v in session.scalars(select(V).where(V.source_id == SOURCE_ID, V.name.in_(part)))
            if (v.name, v.city) in venues
        )
    now = datetime.now(UTC)
    for key, ref in venues.items():
        known = out.get(key)
        if known is None:
            out[key] = V(source_id=SOURCE_ID, source_ref=ref, name=key[0], city=key[1],
                         country=country, geocode_status="pending", observed_at=now)  # fmt: skip
            session.add(out[key])
        else:
            if known.source_ref is None and ref is not None:
                known.source_ref = ref
            # A domestic ground first seen in a European fixture list takes the domestic
            # country, so geocoding can filter by it.
            if (
                known.country in INTERNATIONAL
                and country not in INTERNATIONAL
                and known.geocode_status == "pending"
            ):
                known.country = country
    session.flush()
    return out


def players_by_ref(session: Session, players: dict[str, str]) -> dict[str, models.Player]:
    """Bulk get-or-create players from {source_ref: name}."""
    P = models.Player
    out: dict[str, models.Player] = {}
    for part in chunks(sorted(players)):
        out.update(
            (p.source_ref, p)
            for p in session.scalars(
                select(P).where(P.source_id == SOURCE_ID, P.source_ref.in_(part))
            )
        )
    new = [P(source_id=SOURCE_ID, source_ref=r, name=n) for r, n in players.items() if r not in out]
    if new:
        session.add_all(new)
        session.flush()
        out.update((p.source_ref, p) for p in new)
    return out


def matches_by_ref(session: Session, refs: Iterable[str]) -> dict[str, models.Match]:
    M = models.Match
    out: dict[str, models.Match] = {}
    for part in chunks(sorted(set(refs))):
        out.update(
            (m.source_ref, m)
            for m in session.scalars(
                select(M).where(M.source_id == SOURCE_ID, M.source_ref.in_(part))
            )
        )
    return out


YOUTH_LEVELS = frozenset(f"u{n}" for n in range(15, 24))  # a competition's `level` for youth


def _in_senior_clubs(session: Session, team_ids: list[int]) -> set[int]:
    """The teams among `team_ids` with a match in a senior club competition."""
    M, S, C = models.Match, models.Season, models.Competition
    found: set[int] = set()
    for part in chunks(team_ids):
        for col in (M.home_team_id, M.away_team_id):
            found |= set(session.scalars(
                select(col).distinct().join(S, S.season_id == M.season_id)
                .join(C, C.competition_id == S.competition_id)
                .where(C.is_national.is_(False), C.level.not_in(YOUTH_LEVELS), col.in_(part))
            ))  # fmt: skip
    return found


def ingest_fixtures(
    session: Session, season: models.Season, fixtures: list[dict[str, Any]], country: str
) -> int:
    """Upsert matches; add a new MatchResult version only when the score changed, and
    withdraw (supersede) the current result of a match the provider now lists as unplayed.

    Lookups are batched (a handful of queries per call, not per fixture): against a remote
    database, per-row round trips made a 380-fixture season take minutes.
    """
    now = datetime.now(UTC)
    C = models.Competition
    found = session.execute(
        select(C.is_national, C.gender, C.level).where(
            C.competition_id == season.competition_id)).first()  # fmt: skip
    national, gender, level = found if found is not None else (False, "men", "senior")
    teams = teams_by_ref(
        session,
        {str(fx["teams"][side]["id"]): fx["teams"][side]["name"] for fx in fixtures
         for side in ("home", "away")},
        country, bool(national), gender or "men", level or "senior",
    )  # fmt: skip
    matches = matches_by_ref(session, (str(fx["fixture"]["id"]) for fx in fixtures))
    keys = {str(fx["fixture"]["id"]): venue_key(fx) for fx in fixtures}
    venues = venues_by_key(
        session, {(k[0], k[1]): k[2] for k in keys.values() if k is not None}, country
    )
    for fx in fixtures:
        ref = str(fx["fixture"]["id"])
        kickoff = datetime.fromisoformat(fx["fixture"]["date"])
        match = matches.get(ref)
        if match is None:
            match = models.Match(
                source_id=SOURCE_ID,
                source_ref=ref,
                season_id=season.season_id,
                home_team_id=teams[str(fx["teams"]["home"]["id"])].team_id,
                away_team_id=teams[str(fx["teams"]["away"]["id"])].team_id,
                kickoff_time=kickoff,
            )
            session.add(match)
            matches[ref] = match
        match.status = fx["fixture"]["status"]["short"]
        match.kickoff_time = kickoff
        match.round = (fx.get("league") or {}).get("round") or match.round
        if (k := keys[ref]) is not None:
            match.venue_id = venues[(k[0], k[1])].venue_id
    session.flush()
    finished = [fx for fx in fixtures if fx["fixture"]["status"]["short"] in FINISHED]
    R = models.MatchResult
    ids = [matches[str(fx["fixture"]["id"])].match_id for fx in finished]
    current: dict[int, models.MatchResult] = {}
    for part in chunks(ids):
        current.update(
            (r.match_id, r)
            for r in session.scalars(
                select(R).where(R.match_id.in_(part), R.superseded_at.is_(None))
            )
        )
    n = 0
    for fx in finished:
        match = matches[str(fx["fixture"]["id"])]
        new = split_score(fx)
        cur = current.get(match.match_id)
        if cur is not None:
            if _score_of(cur) == new or keeps_events_split(cur, new, fx):
                continue
            cur.superseded_at = now
            cur.valid_to = now
        session.add(
            R(match_id=match.match_id, source_id=SOURCE_ID, observed_at=now, **new._asdict())
        )
        n += 1
    unplayed = [matches[str(fx["fixture"]["id"])].match_id for fx in fixtures
                if fx["fixture"]["status"]["short"] in UNPLAYED]  # fmt: skip
    for part in chunks(unplayed):
        for r in session.scalars(select(R).where(R.match_id.in_(part), R.superseded_at.is_(None))):
            r.superseded_at = r.valid_to = now
    session.flush()
    return n


def ingest_team_stats(
    session: Session, match_id: int, rows: list[dict[str, Any]], storage_key: str,
    observed_at: datetime, new_match: bool = False,
    teams: dict[str, models.Team] | None = None,
) -> int:  # fmt: skip
    """Insert team_match_stat rows for one match; supersede a current row whose values
    differ, skip identical ones. Returns rows added. `new_match=True` (caller guarantees the
    match has no rows yet) skips the lookup and `teams` (pre-resolved refs) the team lookup, for
    bulk rebuilds."""
    if not rows:
        return 0
    T = models.TeamMatchStat
    if teams is None or any(r["team_ref"] not in teams for r in rows):
        teams = teams_by_ref(session, {r["team_ref"]: r["team_ref"] for r in rows})
    if new_match:
        current: dict[int, models.TeamMatchStat] = {}
    else:
        current = {
            t.team_id: t
            for t in session.scalars(
                select(T).where(T.match_id == match_id, T.superseded_at.is_(None))
            )
        }
    added = 0
    for r in rows:
        team_id = teams[r["team_ref"]].team_id
        values = {k: v for k, v in r.items() if k != "team_ref"}
        cur = current.get(team_id)
        if cur is not None:
            if cur.stats == values["stats"]:
                continue
            cur.superseded_at = observed_at
            cur.valid_to = observed_at
        session.add(
            T(match_id=match_id, team_id=team_id, source_id=SOURCE_ID, storage_key=storage_key,
              observed_at=observed_at, valid_from=observed_at, **values)
        )  # fmt: skip
        added += 1
    return added


def ingest_match_coaches(
    session: Session, match_id: int, rows: list[dict[str, Any]], storage_key: str,
    observed_at: datetime, new_match: bool = False,
    teams: dict[str, models.Team] | None = None,
) -> int:  # fmt: skip
    """Insert match_coach rows for one match; supersede a current row naming a different
    coach, skip identical ones. Returns rows added (same contract as ingest_team_stats)."""
    if not rows:
        return 0
    C = models.MatchCoach
    if teams is None or any(r["team_ref"] not in teams for r in rows):
        teams = teams_by_ref(session, {r["team_ref"]: r["team_ref"] for r in rows})
    current: dict[int, models.MatchCoach] = {} if new_match else {
        c.team_id: c
        for c in session.scalars(select(C).where(C.match_id == match_id,
                                                 C.superseded_at.is_(None)))
    }  # fmt: skip
    added = 0
    for r in rows:
        team_id = teams[r["team_ref"]].team_id
        cur = current.get(team_id)
        if cur is not None:
            if cur.coach_ref == r["coach_ref"]:
                continue
            cur.superseded_at = observed_at
            cur.valid_to = observed_at
        session.add(
            C(match_id=match_id, team_id=team_id, source_id=SOURCE_ID, storage_key=storage_key,
              coach_ref=r["coach_ref"], coach_name=r["coach_name"], observed_at=observed_at,
              valid_from=observed_at)
        )  # fmt: skip
        added += 1
    return added
