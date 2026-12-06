"""API-Football payload parsing for snapshot capture (task 5). Provider shape lives here only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

# Markets normalised into odds_snapshot. Everything else stays in the raw payload (R2) and can
# be rebuilt later: one snapshot carries ~3,700 prices across ~10 books, too many to normalise.
# Phase 1a markets (spec §19.3): 1X2, over/under 2.5, both teams to score.
NORMALISED_MARKETS: dict[str, str] = {
    "Match Winner": "1X2",
    "Goals Over/Under": "OU",
    "Both Teams Score": "BTTS",
}
OU_LINES: frozenset[float] = frozenset({2.5})

NOT_PLAYED = {"TBD", "NS", "PST"}  # statuses that still have a pre-match window
NO_MATCH = {"PST", "CANC", "ABD", "AWD", "WO"}  # no kickoff will happen at this time


@dataclass(frozen=True)
class FixtureState:
    fixture_id: int
    kickoff: datetime
    status: str
    referee: str | None
    venue_ref: str | None
    round: str | None


@dataclass(frozen=True)
class Price:
    bookmaker: str
    market: str
    line: float | None
    selection: str
    decimal_odds: float


@dataclass(frozen=True)
class Absence:
    player_ref: str
    player_name: str
    team_ref: str
    team_name: str
    fixture_id: int
    fixture_kickoff: datetime
    status: str  # missing / questionable
    reason: str | None


@dataclass(frozen=True)
class Lineup:
    team_ref: str
    formation: str | None
    coach_ref: str | None
    coach_name: str | None
    starters: list[dict[str, Any]]
    substitutes: list[dict[str, Any]]


def current_season(seasons: list[dict[str, Any]]) -> int | None:
    years = [int(s["year"]) for s in seasons if s.get("current")]
    return max(years) if years else None


def fixture_state(fx: dict[str, Any]) -> FixtureState:
    f = fx["fixture"]
    venue = f.get("venue") or {}
    return FixtureState(
        fixture_id=int(f["id"]),
        kickoff=datetime.fromisoformat(f["date"]),
        status=f["status"]["short"],
        referee=f.get("referee") or None,
        venue_ref=str(venue["id"]) if venue.get("id") is not None else None,
        round=(fx.get("league") or {}).get("round"),
    )


def _line(value: str) -> tuple[str, float | None]:
    """'Over 2.5' -> ('Over', 2.5); 'Home' -> ('Home', None)."""
    head, _, tail = value.rpartition(" ")
    try:
        return head, float(tail)
    except ValueError:
        return value, None


def odds_published_at(odds: dict[str, Any]) -> datetime | None:
    upd = odds.get("update")
    return datetime.fromisoformat(upd) if upd else None


SCORER_MARKET = "Anytime Goal Scorer"  # P3-e (f): read from kept raw snapshots, Edge only


def parse_scorer_odds(payload: dict[str, Any]) -> list[Price]:
    """Anytime goalscorer prices from a stored /odds payload (raw snapshot), one Price per
    bookmaker x player (selection = the provider's player name). Never a model input
    (principle 1): read only for P3-e's market comparison."""
    out: list[Price] = []

    def items(o: Any) -> Any:
        if isinstance(o, dict):
            if "bookmakers" in o:
                yield o
            for v in o.values():
                yield from items(v)
        elif isinstance(o, list):
            for v in o:
                yield from items(v)

    for it in items(payload):
        for book in it.get("bookmakers") or []:
            for bet in book.get("bets") or []:
                if bet.get("name") != SCORER_MARKET:
                    continue
                for v in bet.get("values") or []:
                    try:
                        price = float(v["odd"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    name = v.get("value")
                    if name and price > 1.0:
                        out.append(Price(str(book.get("name")), "ANYTIME", None, str(name), price))
    return out


def parse_odds(odds: dict[str, Any]) -> list[Price]:
    """Normalised prices for NORMALISED_MARKETS from one /odds?fixture response item."""
    out: list[Price] = []
    for book in odds.get("bookmakers") or []:
        for bet in book.get("bets") or []:
            market = NORMALISED_MARKETS.get(bet.get("name", ""))
            if market is None:
                continue
            for v in bet.get("values") or []:
                try:
                    price = float(v["odd"])
                except (KeyError, TypeError, ValueError):
                    continue
                selection, line = str(v.get("value")), None
                if market == "OU":
                    selection, line = _line(selection)
                    if line not in OU_LINES:
                        continue
                out.append(Price(str(book["name"]), market, line, selection, price))
    return out


# D81: the served markets beyond the three above, summarised per capture into odds_summary
# (adatta.capture.odds_summary), in our names: (market_type, line, selection) as
# adatta.sim.derived and the half split write them. Only the lines we serve.
_SIDE = {"Home": "home", "Away": "away", "Draw": "draw"}
_HT = {"Home": "1", "Draw": "X", "Away": "2"}
EXTRA_LINES: dict[str, frozenset[float]] = {
    "OU": frozenset({0.5, 1.5, 3.5, 4.5}), "AH": frozenset({-2.5, -1.5, -0.5, 0.5, 1.5, 2.5}),
    "EH": frozenset({1.0}), "HTOU": frozenset({1.5}), "TTH": frozenset({0.5, 1.5, 2.5}),
    "TTA": frozenset({0.5, 1.5, 2.5}),
}  # fmt: skip


def _extra(bet: str, value: str) -> tuple[str, float | None, str] | None:
    """One provider value in our (market, line, selection), or None if not served."""
    head, line = _line(value)
    over = {"Over": "over", "Under": "under"}
    out: tuple[str, float | None, str] | None = None
    if bet == "Goals Over/Under" and head in over:
        out = ("OU", line, over[head])
    elif bet == "Double Chance":
        out = {"Home/Draw": ("DC", None, "1X"), "Home/Away": ("DC", None, "12"),
               "Draw/Away": ("DC", None, "X2")}.get(value)  # fmt: skip
    elif bet == "Home/Away" and value in ("Home", "Away"):  # draw no bet
        out = ("DNB", None, _SIDE[value])
    elif bet == "Asian Handicap" and head in ("Home", "Away") and line is not None:
        # Both legs carry the home side's line, like "Handicap Result": "Home -1.5" and
        # "Away -1.5" are one market (home at -1.5, away at +1.5). Seen in the stored
        # payloads, e.g. Bet365 "Home -1.5" 6.00 / "Away -1.5" 1.12; "Away +1.5" 5.90 is the
        # away side at -1.5. Until 2026-12-06 the away leg's sign was flipped here.
        out = ("AH", line, _SIDE[head])
    elif bet == "Handicap Result" and head in _SIDE and line is not None:
        out = ("EH", line, _SIDE[head])  # the home side's handicap, three-way
    elif bet == "Exact Score" and ":" in value:
        h, _, a = value.partition(":")
        out = ("SCORE", None, f"{int(h)}-{int(a)}") if h.isdigit() and a.isdigit() else None
    elif bet == "First Half Winner" and value in _HT:
        out = ("HT1X2", None, _HT[value])
    elif bet == "HT/FT Double" and "/" in value:
        a, _, b = value.partition("/")
        out = ("HTFT", None, f"{_HT[a]}/{_HT[b]}") if a in _HT and b in _HT else None
    elif bet == "Goals Over/Under First Half" and head in over:
        out = ("HTOU", line, over[head])
    elif bet in ("Total - Home", "Total - Away") and head in over:
        out = ("TTH" if bet.endswith("Home") else "TTA", line, over[head])
    elif bet in ("Clean Sheet - Home", "Clean Sheet - Away") and value in ("Yes", "No"):
        out = ("CLEANH" if bet.endswith("Home") else "CLEANA", None, value.lower())
    if out is None:
        return None
    lines = EXTRA_LINES.get(out[0])
    return out if lines is None or out[1] in lines else None


def parse_extra_odds(odds: dict[str, Any]) -> list[Price]:
    """Per-bookmaker prices of the D81 markets (EXTRA_LINES) from one /odds?fixture item, in
    our market names; the caller summarises them (odds_summary)."""
    out: list[Price] = []
    for book in odds.get("bookmakers") or []:
        for bet in book.get("bets") or []:
            name = bet.get("name", "")
            for v in bet.get("values") or []:
                try:
                    price = float(v["odd"])
                except (KeyError, TypeError, ValueError):
                    continue
                key = _extra(name, str(v.get("value")))
                if key is not None and price > 1.0:
                    out.append(Price(str(book["name"]), key[0], key[1], key[2], price))
    return out


def odds_items(payload: Any) -> list[dict[str, Any]]:
    """The /odds response items (each with "bookmakers") in a stored raw payload."""
    out: list[dict[str, Any]] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if "bookmakers" in o:
                out.append(o)
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(payload)
    return out


def n_bookmakers(odds: dict[str, Any] | None) -> int:
    return len((odds or {}).get("bookmakers") or [])


@dataclass(frozen=True)
class SquadEntry:
    player_ref: str
    player_name: str
    number: int | None
    position: str | None  # Goalkeeper / Defender / Midfielder / Attacker


def parse_squad(rows: list[dict[str, Any]]) -> list[SquadEntry]:
    """/players/squads?team: the team's current squad. The provider's `age` and photo are
    not kept (not needed, and personal data is kept to what the model uses)."""
    out: list[SquadEntry] = []
    for r in rows:
        for p in r.get("players") or []:
            if p.get("id") is None:
                continue
            num = p.get("number")
            out.append(SquadEntry(player_ref=str(p["id"]), player_name=str(p.get("name") or ""),
                                  number=int(num) if isinstance(num, int) else None,
                                  position=p.get("position") or None))  # fmt: skip
    return out


def parse_injuries(rows: list[dict[str, Any]]) -> list[Absence]:
    out: list[Absence] = []
    for r in rows:
        p, t, f = r["player"], r["team"], r["fixture"]
        kind = (p.get("type") or "").lower()
        status = "questionable" if kind == "questionable" else "missing"
        out.append(
            Absence(
                player_ref=str(p["id"]),
                player_name=str(p.get("name") or ""),
                team_ref=str(t["id"]),
                team_name=str(t.get("name") or ""),
                fixture_id=int(f["id"]),
                fixture_kickoff=datetime.fromisoformat(f["date"]),
                status=status,
                reason=p.get("reason") or None,
            )
        )
    return out


def _players(entries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out = []
    for e in entries or []:
        pl = e.get("player") or {}
        out.append(
            {
                "player_ref": str(pl.get("id")) if pl.get("id") is not None else None,
                "name": pl.get("name"),
                "number": pl.get("number"),
                "pos": pl.get("pos"),
                "grid": pl.get("grid"),
            }
        )
    return out


def parse_lineups(fx: dict[str, Any]) -> list[Lineup]:
    """Lineups from a /fixtures?ids detail item; empty until the provider publishes them."""
    out: list[Lineup] = []
    for lu in fx.get("lineups") or []:
        starters = _players(lu.get("startXI"))
        if len(starters) < 11:
            continue  # partial lineup: not yet confirmed
        coach = lu.get("coach") or {}
        out.append(
            Lineup(
                team_ref=str(lu["team"]["id"]),
                formation=lu.get("formation"),
                coach_ref=str(coach["id"]) if coach.get("id") is not None else None,
                coach_name=coach.get("name"),
                starters=starters,
                substitutes=_players(lu.get("substitutes")),
            )
        )
    return out
