"""Bookmakers' first odds, posted to a private Discord channel (D124 part A;
docs/DASHBOARD_TASKS.md "Odds-release alerts on Discord").

Each capture tick posts the fixtures whose odds have just been released: a first market
(`odds_capture` kind `initial`) found in the last LOOKBACK, for a fixture we had already asked
about and found unpriced (a "no market yet" try before it), so a fixture first seen with its
market long open (a newly covered league, say) is not announced as new. Posts are Discord embeds,
one per league, grouped by country and ordered by tier: the country's flag, the league and its
tier, then each match's kickoff in the reader's time zone and a small table per market (the
best price and its bookmaker, and our fair price, 1 / probability, where we serve a forecast; a
price above it is starred). A `capture_log` row (job `odds_alert`) marks a fixture as posted, so
a rerun never posts it twice. Without a webhook nothing is sent and nothing is marked.

Downstream only: this reads odds and forecasts side by side for a person, and nothing here feeds
a model (principle 1). The repo is public, so its Actions logs are too: only counts are printed;
match detail goes to the webhook alone.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.config import Settings
from adatta.db import models

JOB = "odds_alert"
Probs = dict[tuple[str, float | None, str], float]  # (market, line, selection) -> probability
Labels = dict[tuple[str, float | None], str]  # (market, line) -> its label
# Odds found longer ago than this are not posted (a failed post is retried for a few ticks only)
LOOKBACK = timedelta(hours=1)
# (market, line, header, ((odds_snapshot selection, forecast selection, column), ...))
MARKETS: tuple[tuple[str, float | None, str, tuple[tuple[str, str, str], ...]], ...] = (
    ("1X2", None, "1X2", (("Home", "home", "Home"), ("Draw", "draw", "Draw"),
                          ("Away", "away", "Away"))),
    ("OU", 2.5, "O/U2.5", (("Over", "over", "Over"), ("Under", "under", "Under"))),
    ("BTTS", None, "BTTS", (("Yes", "yes", "Yes"), ("No", "no", "No"))),
)  # fmt: skip
# Discord's limits: embeds per message, characters across them, fields per embed
EMBEDS, CHARS, FIELDS = 10, 6000, 25
SHORT = {"Marathonbet": "Marath", "BetVictor": "BetVic", "Betfair": "Bfair",
         "William Hill": "WHill", "Pinnacle": "Pinn", "Dafabet": "Dafa", "Unibet": "Unibet",
         "Bwin": "Bwin", "10Bet": "10Bet", "888Sport": "888"}  # fmt: skip
FOOTER = ("* best price above our fair price · fair = 1 / our probability · untested: never "
          "tested for that market · failed: failed its test, forecast all the same")  # fmt: skip
# D158 part 7: a market's label (adatta.sim.market_status) as the alert shows it; checked: none
TAGS = {"not_checked": "untested", "failed": "failed"}

# API-Football's country names -> flag; the home nations and the regions by name
_TAG = {"England": "eng", "Scotland": "sct", "Wales": "wls"}
_REGION = {"World": "🌍", "Europe": "🇪🇺", "Africa": "🌍", "Asia": "🌏", "South-America": "🌎",
           "North-America": "🌎", "Oceania": "🌏"}  # fmt: skip
ISO2 = {
    "Albania": "AL", "Algeria": "DZ", "Andorra": "AD", "Argentina": "AR", "Armenia": "AM",
    "Australia": "AU",
    "Austria": "AT", "Azerbaijan": "AZ", "Belarus": "BY", "Belgium": "BE", "Bolivia": "BO",
    "Bosnia": "BA", "Brazil": "BR", "Bulgaria": "BG", "Canada": "CA", "Chile": "CL",
    "China": "CN", "Colombia": "CO", "Costa-Rica": "CR", "Croatia": "HR", "Cyprus": "CY",
    "Czech-Republic": "CZ", "Denmark": "DK", "Ecuador": "EC", "Egypt": "EG", "Estonia": "EE",
    "Faroe-Islands": "FO", "Finland": "FI", "France": "FR", "Georgia": "GE", "Germany": "DE",
    "Ghana": "GH", "Gibraltar": "GI", "Greece": "GR", "Hungary": "HU", "Iceland": "IS",
    "India": "IN", "Indonesia": "ID", "Iran": "IR", "Ireland": "IE", "Israel": "IL",
    "Italy": "IT", "Japan": "JP", "Kazakhstan": "KZ", "Kosovo": "XK", "Latvia": "LV",
    "Lithuania": "LT", "Luxembourg": "LU", "Macedonia": "MK", "Malta": "MT", "Mexico": "MX",
    "Moldova": "MD",
    "Montenegro": "ME", "Morocco": "MA", "Netherlands": "NL", "New-Zealand": "NZ",
    "Nigeria": "NG", "North-Macedonia": "MK", "Northern-Ireland": "GB", "Norway": "NO",
    "Paraguay": "PY", "Peru": "PE", "Poland": "PL", "Portugal": "PT", "Qatar": "QA",
    "Romania": "RO", "Russia": "RU", "San-Marino": "SM", "Saudi-Arabia": "SA", "Serbia": "RS",
    "Slovakia": "SK", "Slovenia": "SI", "South-Africa": "ZA", "South-Korea": "KR",
    "Spain": "ES", "Sweden": "SE", "Switzerland": "CH", "Tunisia": "TN", "Turkey": "TR",
    "Ukraine": "UA", "United-Arab-Emirates": "AE", "Uruguay": "UY", "USA": "US",
    "Venezuela": "VE",
    # wave D (D120), added 2026-12-20: Central America, the Caribbean and Asia
    "El-Salvador": "SV", "Guatemala": "GT", "Honduras": "HN", "Jamaica": "JM", "Nicaragua": "NI",
    "Panama": "PA", "Bangladesh": "BD", "Lebanon": "LB", "Malaysia": "MY", "Thailand": "TH",
    "Uzbekistan": "UZ", "Vietnam": "VN",
}  # fmt: skip
# Embed colour by tier: gold, silver, bronze, grey; cups blue; internationals green
COLOURS = {"1": 0xD4AF37, "2": 0xA8A9AD, "3": 0xCD7F32, "4": 0x7F8C8D, "cup": 0x3498DB,
           "national": 0x2ECC71}  # fmt: skip


def flag(country: str) -> str:
    """The country's flag emoji (the home nations by their tag sequences), else a white flag."""
    if country in _TAG:
        tag = "".join(chr(0xE0000 + ord(c)) for c in "gb" + _TAG[country])
        return f"\U0001f3f4{tag}\U000e007f"
    if country in _REGION:
        return _REGION[country]
    code = ISO2.get(country)
    if code is None:
        return "🏳️"
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in code)


def tier_label(tier: str, level: str) -> str:
    base = {"national": "Internationals", "cup": "Cup"}.get(tier, f"Tier {tier}" if tier else "")
    return f"{base} · {level.upper()}" if level and level != "senior" else base


def _tier_rank(tier: str) -> tuple[int, str]:
    return (int(tier), "") if tier.isdigit() else (9, tier)


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def pending(session: Session, now: datetime) -> list[tuple[int, int]]:
    """(match_id, capture_id) of odds just released: a first market found in the last LOOKBACK
    after an earlier try found none, for fixtures that haven't kicked off or been posted."""
    C, M = models.OddsCapture, models.Match
    found = session.execute(
        select(C.match_id, C.capture_id, C.observed_at, M.kickoff_time)
        .join(M, M.match_id == C.match_id)
        .where(C.snapshot_kind == "initial", C.status == "captured", C.observed_at > now - LOOKBACK)
        .order_by(M.kickoff_time, C.match_id)
    ).all()
    rows = [(int(m), int(c), _utc(o)) for m, c, o, k in found if _utc(k) > now]
    ids = [m for m, _, _ in rows]
    posted, empty = _posted(session, ids), _first_empty_try(session, ids)
    return [(m, c) for m, c, o in rows if m not in posted and m in empty and empty[m] < o]


def _posted(session: Session, ids: list[int]) -> set[int]:
    L = models.CaptureLog
    out: set[int] = set()
    for part in normalize.chunks([str(i) for i in ids]):
        q = select(L.scope).where(L.job == JOB, L.outcome == "ok", L.scope.in_(part))
        out.update(int(s) for s in session.scalars(q))
    return out


def _first_empty_try(session: Session, ids: list[int]) -> dict[int, datetime]:
    """Per match, its first first-market try that found no market (capture.jobs.capture_odds)."""
    L = models.CaptureLog
    out: dict[int, datetime] = {}
    for part in normalize.chunks([str(i) for i in ids]):
        q = select(L.scope, L.run_at).where(L.job == "odds_initial", L.detail == "no market yet",
                                            L.scope.in_(part))  # fmt: skip
        for scope, t in session.execute(q):
            mid, t = int(scope), _utc(t)
            out[mid] = min(out.get(mid, t), t)
    return out


def _forecasts(session: Session, ids: list[int], labels: dict[int, Labels] | None = None
               ) -> dict[int, dict[tuple[str, float | None, str], float]]:  # fmt: skip
    """Each market's latest published probabilities per match (the projection run that wrote
    it last, as the dashboard shows it); with `labels`, each market's label is filled in too
    (D158 part 7)."""
    MP = models.MarketProjection
    rows: dict[int, list[models.MarketProjection]] = defaultdict(list)
    for part in normalize.chunks(ids):
        q = select(MP).where(MP.match_id.in_(part), MP.market_type.in_([m[0] for m in MARKETS]))
        for r in session.scalars(q):
            rows[r.match_id].append(r)
    out: dict[int, dict[tuple[str, float | None, str], float]] = {}
    for mid, rs in rows.items():
        last = {
            mt: max(r.projection_run_id for r in rs if r.market_type == mt)
            for mt in {r.market_type for r in rs}
        }  # each market's latest run
        out[mid] = {(r.market_type, r.line, r.selection): r.probability
                    for r in rs if r.projection_run_id == last[r.market_type]}  # fmt: skip
        if labels is not None:
            labels[mid] = {(r.market_type, r.line): r.status for r in rs
                           if r.projection_run_id == last[r.market_type] and r.status}  # fmt: skip
    return out


def _prices(session: Session, capture_ids: list[int]
            ) -> dict[int, list[models.OddsSnapshot]]:  # fmt: skip
    S = models.OddsSnapshot
    out: dict[int, list[models.OddsSnapshot]] = defaultdict(list)
    for part in normalize.chunks(capture_ids):
        for r in session.scalars(select(S).where(S.capture_id.in_(part))):
            out[int(r.capture_id or 0)].append(r)
    return out


def _row(label: str, cells: Iterable[str]) -> str:
    return f"{label:<6}" + "".join(f"{c:>7}" for c in cells)


def table(prices: list[models.OddsSnapshot],
          probs: dict[tuple[str, float | None, str], float],
          labels: Labels | None = None) -> str:  # fmt: skip
    """One match's markets, monospaced: per market a header, the best price (starred when above
    our fair price), its bookmaker, and our fair price where we serve the market, marked
    untested or failed where the market has not passed its test (D158 part 7)."""
    lines: list[str] = []
    for market, line, header, sels in MARKETS:
        best: list[tuple[float, str] | None] = []
        for odds_sel, _, _ in sels:
            got = [(p.decimal_odds, p.bookmaker) for p in prices if p.market == market
                   and p.selection == odds_sel and (line is None or p.line == line)]  # fmt: skip
            best.append(max(got) if got else None)
        if all(b is None for b in best):
            continue
        ours = [probs.get((market, line, sel)) for _, sel, _ in sels]
        fair = all(q is not None and q > 0 for q in ours)
        cells = []
        for b, q in zip(best, ours, strict=True):
            star = "*" if fair and b is not None and q is not None and b[0] * q > 1 else " "
            cells.append("–" if b is None else f"{b[0]:.2f}{star}")
        lines.append(_row(header, [f"{col} " for _, _, col in sels]))  # the star's column
        lines.append(_row("best", cells))
        lines.append(_row("at", ["" if b is None else SHORT.get(b[1], b[1])[:6] + " "
                                 for b in best]))  # fmt: skip
        if fair:
            lines.append(_row("fair", [f"{1 / q:.2f} " for q in ours if q is not None]))
            tag = TAGS.get((labels or {}).get((market, line), ""))
            if tag:
                lines.append(f"      ({tag})")
    return "\n".join(lines)


@dataclass
class Match:
    match_id: int
    country: str
    competition: str
    tier: str
    level: str
    home: str
    away: str
    kickoff: datetime


def _field(m: Match, prices: list[models.OddsSnapshot], probs: Probs,
           zone: ZoneInfo, labels: Labels | None = None) -> dict[str, Any]:  # fmt: skip
    books = len({p.bookmaker for p in prices})
    when = m.kickoff.astimezone(zone).strftime("%a %d %b · %H:%M")
    body = table(prices, probs, labels)
    value = f"🕒 {when} · {books} bookmaker{'s' * (books != 1)}\n```\n{body}\n```"
    return {"name": f"{m.home} v {m.away}"[:256], "value": value[:1024], "inline": False}


def _size(e: dict[str, Any]) -> int:
    return (len(e.get("title", "")) + len(e.get("description", ""))
            + len(e.get("footer", {}).get("text", ""))
            + sum(len(f["name"]) + len(f["value"]) for f in e.get("fields", [])))  # fmt: skip


def embeds(matches: list[Match], fields: dict[int, dict[str, Any]]
           ) -> list[tuple[dict[str, Any], list[int]]]:  # fmt: skip
    """One embed per league (a long league continues in another), countries alphabetical with
    the regions last, then tier, league and kickoff; each with the match ids it carries."""

    def key(m: Match) -> tuple[Any, ...]:
        return (m.country in _REGION, m.country, _tier_rank(m.tier), m.competition, m.kickoff)

    leagues: dict[tuple[str, str], list[Match]] = defaultdict(list)
    for m in sorted(matches, key=key):
        leagues[(m.country, m.competition)].append(m)
    out: list[tuple[dict[str, Any], list[int]]] = []
    for (country, comp), ms in leagues.items():
        for i in range(0, len(ms), FIELDS):
            part = ms[i : i + FIELDS]
            title = f"{flag(country)}  {country.replace('-', ' ')} · {comp}"
            out.append(({
                "title": (title + (" (cont.)" if i else ""))[:256],
                "description": f"**{tier_label(part[0].tier, part[0].level)}**",
                "color": COLOURS.get(part[0].tier, 0x7F8C8D),
                "fields": [fields[m.match_id] for m in part],
            }, [m.match_id for m in part]))  # fmt: skip
    return out


def payloads(items: list[tuple[dict[str, Any], list[int]]]
             ) -> list[tuple[dict[str, Any], list[int]]]:  # fmt: skip
    """Embeds packed into webhook messages within Discord's limits (10 embeds, 6,000
    characters); the footer goes on each message's last embed."""
    out: list[tuple[dict[str, Any], list[int]]] = []
    cur: list[dict[str, Any]] = []
    ids: list[int] = []
    room = CHARS - len(FOOTER)
    for e, mids in items:
        if cur and (len(cur) == EMBEDS or sum(map(_size, cur)) + _size(e) > room):
            out.append(({"embeds": cur}, ids))
            cur, ids = [], []
        cur.append(e)
        ids += mids
    if cur:
        out.append(({"embeds": cur}, ids))
    for p, _ in out:
        p["embeds"][-1] = {**p["embeds"][-1], "footer": {"text": FOOTER}}
        p["allowed_mentions"] = {"parse": []}
    return out


def messages(session: Session, todo: list[tuple[int, int]], tz: str
             ) -> list[tuple[dict[str, Any], list[int]]]:  # fmt: skip
    """(webhook payload, the match ids it covers) for the pending fixtures."""
    if not todo:
        return []
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    ids = [m for m, _ in todo]
    info: dict[int, Match] = {}
    for part in normalize.chunks(ids):
        H, A = T.__table__.alias("h"), T.__table__.alias("a")
        q = (select(M.match_id, C.country, C.name, C.tier, C.level, H.c.name, A.c.name,
                    M.kickoff_time)
             .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
             .join(H, H.c.team_id == M.home_team_id).join(A, A.c.team_id == M.away_team_id)
             .where(M.match_id.in_(part)))  # fmt: skip
        for mid, country, comp, tier, level, home, away, k in session.execute(q):
            info[int(mid)] = Match(int(mid), country or "World", comp, tier or "", level or "",
                                   home, away, _utc(k))  # fmt: skip
    zone = ZoneInfo(tz or "UTC")
    labels: dict[int, Labels] = {}
    probs = _forecasts(session, ids, labels)
    prices = _prices(session, [c for _, c in todo])
    fields = {mid: _field(info[mid], prices.get(cap, []), probs.get(mid, {}), zone,
                          labels.get(mid))
              for mid, cap in todo if mid in info}  # fmt: skip
    return payloads(embeds([info[m] for m in fields], fields))


def post(session: Session, settings: Settings, now: datetime,
         http: httpx.Client | None = None) -> dict[str, int]:  # fmt: skip
    """Post the pending first markets: {"posted": fixtures, "failed": fixtures}. A failed post
    leaves its fixtures unmarked, so a later tick tries again (within LOOKBACK); it never fails
    the capture run, whose milestones matter more."""
    url = settings.odds_webhook_url
    if not url:
        return {}
    client = http or httpx.Client(timeout=10)
    out = {"posted": 0, "failed": 0}
    for payload, covered in messages(session, pending(session, now), settings.dashboard_tz):
        try:
            client.post(url, json=payload).raise_for_status()
        except httpx.HTTPError:
            out["failed"] += len(covered)
            continue
        for mid in covered:
            session.add(models.CaptureLog(job=JOB, scope=str(mid), run_at=now, outcome="ok",
                                          requests=0, detail=""))  # fmt: skip
        session.commit()
        out["posted"] += len(covered)
    return out
