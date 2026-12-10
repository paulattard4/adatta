"""Bookmakers' first odds, posted to a private Discord channel (D124 part A;
docs/DASHBOARD_TASKS.md "Odds-release alerts on Discord").

Each capture tick, every fixture whose first market (`odds_capture` kind `initial`) was found in
the last LOOKBACK and that hasn't kicked off is posted once to ODDS_WEBHOOK_URL: the match, the
kickoff in the reader's time zone, the bookmakers that opened, the best price on 1X2, O/U 2.5
and BTTS, and our served forecast for each with its fair price (1 / probability), where we serve
one. A `capture_log` row (job `odds_alert`) marks a fixture as posted, so a rerun never posts it
twice. Without a webhook nothing is sent and nothing is marked.

Downstream only: this reads odds and forecasts side by side for a person, and nothing here feeds
a model (principle 1). The repo is public, so its Actions logs are too: only counts are printed;
match detail goes to the webhook alone.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.capture.alert import DISCORD_LIMIT
from adatta.config import Settings
from adatta.db import models

JOB = "odds_alert"
LOOKBACK = timedelta(hours=12)  # a first market found longer ago than this is not posted late
# (market, line) -> the selections in display order, odds_snapshot's labels and the forecast's
MARKETS: tuple[tuple[str, float | None, str, tuple[tuple[str, str], ...]], ...] = (
    ("1X2", None, "1X2", (("Home", "home"), ("Draw", "draw"), ("Away", "away"))),
    ("OU", 2.5, "O/U 2.5", (("Over", "over"), ("Under", "under"))),
    ("BTTS", None, "BTTS", (("Yes", "yes"), ("No", "no"))),
)
SHOWN_BOOKMAKERS = 4  # named in the "opened" line; the rest are counted


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def pending(session: Session, now: datetime) -> list[tuple[int, int]]:
    """(match_id, capture_id) of first markets found in the last LOOKBACK, for fixtures that
    haven't kicked off and haven't been posted."""
    C, M = models.OddsCapture, models.Match
    found = session.execute(
        select(C.match_id, C.capture_id, M.kickoff_time)
        .join(M, M.match_id == C.match_id)
        .where(C.snapshot_kind == "initial", C.status == "captured", C.observed_at > now - LOOKBACK)
        .order_by(M.kickoff_time, C.match_id)
    ).all()
    rows = [(int(m), int(c)) for m, c, k in found if _utc(k) > now]
    posted = _posted(session, [m for m, _ in rows])
    return [(m, c) for m, c in rows if m not in posted]


def _posted(session: Session, ids: list[int]) -> set[int]:
    L = models.CaptureLog
    out: set[int] = set()
    for part in normalize.chunks([str(i) for i in ids]):
        q = select(L.scope).where(L.job == JOB, L.outcome == "ok", L.scope.in_(part))
        out.update(int(s) for s in session.scalars(q))
    return out


def _forecasts(session: Session, ids: list[int]) -> dict[int, dict[tuple[str, float | None, str],
                                                                   float]]:  # fmt: skip
    """Each market's latest published probabilities per match (the projection run that wrote
    it last, as the dashboard shows it)."""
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
    return out


def _prices(session: Session, capture_ids: list[int]
            ) -> dict[int, list[models.OddsSnapshot]]:  # fmt: skip
    S = models.OddsSnapshot
    out: dict[int, list[models.OddsSnapshot]] = defaultdict(list)
    for part in normalize.chunks(capture_ids):
        for r in session.scalars(select(S).where(S.capture_id.in_(part))):
            out[int(r.capture_id or 0)].append(r)
    return out


def _price(x: float) -> str:
    return f"{x:.2f}"


def block(head: str, kickoff: str, prices: list[models.OddsSnapshot],
          probs: dict[tuple[str, float | None, str], float]) -> str:  # fmt: skip
    """One fixture's lines (Discord markdown)."""
    books = sorted({p.bookmaker for p in prices})
    named = ", ".join(books[:SHOWN_BOOKMAKERS])
    more = f" (+{len(books) - SHOWN_BOOKMAKERS})" if len(books) > SHOWN_BOOKMAKERS else ""
    lines = [f"**{head}** · {kickoff}", f"Opened: {named}{more}"]
    for market, line, label, sels in MARKETS:
        best: list[tuple[float, str] | None] = []
        for odds_sel, _ in sels:
            got = [(p.decimal_odds, p.bookmaker) for p in prices if p.market == market
                   and p.selection == odds_sel and (line is None or p.line == line)]  # fmt: skip
            best.append(max(got) if got else None)
        if all(b is None for b in best):
            continue
        shown = " / ".join("–" if b is None else f"{_price(b[0])} ({b[1]})" for b in best)
        text = f"{label}: {shown}"
        ours = [probs.get((market, line, sel)) for _, sel in sels]
        if all(q is not None and q > 0 for q in ours):
            pct = " / ".join(f"{q:.0%}" for q in ours if q is not None)
            fair = " / ".join(_price(1 / q) for q in ours if q is not None)
            above = [odds_sel for (odds_sel, _), b, q in zip(sels, best, ours, strict=True)
                     if b is not None and q is not None and b[0] * q > 1]  # fmt: skip
            text += f" · ours {pct} (fair {fair})"
            if above:
                text += f" · above fair: {', '.join(above)}"
        lines.append(text)
    return "\n".join(lines)


def chunks(blocks: Iterable[tuple[str, int]], limit: int = DISCORD_LIMIT
           ) -> list[tuple[str, list[int]]]:  # fmt: skip
    """(text, match id) blocks joined by a blank line into messages of at most `limit`
    characters, each with the match ids it carries; a block is never split (one fixture's lines
    stay together), and a single over-long block is cut."""
    out: list[tuple[str, list[int]]] = []
    cur, ids = "", list[int]()
    for text, mid in blocks:
        text = text[:limit]
        if cur and len(cur) + 2 + len(text) > limit:
            out.append((cur, ids))
            cur, ids = "", list[int]()
        cur = f"{cur}\n\n{text}" if cur else text
        ids.append(mid)
    if cur:
        out.append((cur, ids))
    return out


def messages(session: Session, todo: list[tuple[int, int]], tz: str) -> list[tuple[str, list[int]]]:
    """(message, the match ids it covers) for the pending fixtures."""
    if not todo:
        return []
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    ids = [m for m, _ in todo]
    info: dict[int, tuple[str, str, str, datetime]] = {}
    for part in normalize.chunks(ids):
        H, A = T.__table__.alias("h"), T.__table__.alias("a")
        q = (select(M.match_id, C.name, H.c.name, A.c.name, M.kickoff_time)
             .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
             .join(H, H.c.team_id == M.home_team_id).join(A, A.c.team_id == M.away_team_id)
             .where(M.match_id.in_(part)))  # fmt: skip
        for mid, comp, home, away, k in session.execute(q):
            info[int(mid)] = (comp, home, away, _utc(k))
    zone = ZoneInfo(tz or "UTC")
    probs = _forecasts(session, ids)
    prices = _prices(session, [c for _, c in todo])
    blocks: list[tuple[str, int]] = []  # (text, match id)
    for mid, cap in todo:
        if mid not in info:
            continue
        comp, home, away, k = info[mid]
        when = k.astimezone(zone).strftime("%a %d %b %H:%M")
        blocks.append((block(f"{comp}: {home} v {away}", when, prices.get(cap, []),
                             probs.get(mid, {})), mid))  # fmt: skip
    return chunks(blocks)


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
    for msg, covered in messages(session, pending(session, now), settings.dashboard_tz):
        try:
            client.post(url, json={"content": msg}).raise_for_status()
        except httpx.HTTPError:
            out["failed"] += len(covered)
            continue
        for mid in covered:
            session.add(models.CaptureLog(job=JOB, scope=str(mid), run_at=now, outcome="ok",
                                          requests=0, detail=""))  # fmt: skip
        session.commit()
        out["posted"] += len(covered)
    return out
