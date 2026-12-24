"""The bookmakers' view, for evaluation only (owner, 2026-11-27; docs/DASHBOARD_TASKS.md):
the played view's market benchmark and whether the market moved our way (D80: not
closing-line value, which `adatta.edge.clv` defines), the market line beside
upcoming forecasts. The one API module that reads odds; only `adatta/api/views.py` imports
it (a test), and nothing here reaches a model (principle 1)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.db import models

MARKET_SELECTIONS = {  # the odds feed's markets as the views score them
    "1X2": (None, ("home", "draw", "away")),
    "OU": (2.5, ("over", "under")),
    "BTTS": (None, ("yes", "no")),
}
CLV_BOOT, CLV_SEED = 2000, 20261127

Price = tuple[datetime, float]  # observed at, decimal odds
Key = tuple[int, str, str, str]  # match, bookmaker, market, selection


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


PriceRow = tuple[int, str, str, str, Price]

# A cup tie played at the listed away side's ground (venue role "swapped"): the provider's
# fixture lists one side at home, and bookmakers may list either (an amateur side that moved
# its tie keeps "home"; Fiorentina v Napoli at Naples, 2026-12-16, was priced with Napoli at
# home). The feed's labels say "home"/"away", never a team, so each such tie's orientation is
# read from its 1X2: the market's fair probabilities against the served 1X2 forecast, as
# listed and with the sides exchanged. Labels only: odds never enter the model (principle 1).
ORIENT_CLOSE, ORIENT_FAR = 0.10, 0.20  # |dhome| + |daway| at most / at least
_SIDES = {"home": "away", "away": "home", "1": "2", "2": "1", "1X": "X2", "X2": "1X"}
_MARKETS = {"CLEANH": "CLEANA", "CLEANA": "CLEANH", "TTH": "TTA", "TTA": "TTH"}


def flip(market: str, line: float | None, sel: str) -> tuple[str, float | None, str]:
    """A quote of the feed's sides in the listed sides' terms (handicap lines are the feed's
    home side's, so they change sign)."""
    if market in _MARKETS:
        return _MARKETS[market], line, sel
    if market == "SCORE":
        h, _, a = sel.partition("-")
        return market, line, f"{a}-{h}"
    if market == "HTFT":
        return market, line, "/".join(_SIDES.get(x, x) for x in sel.split("/"))
    if market in ("AH", "EH") and line is not None:
        line = -line
    if sel in _SIDES:
        return market, line, _SIDES[sel]
    if sel.lower() in _SIDES:  # the snapshot's "Home"/"Away"
        return market, line, _SIDES[sel.lower()].capitalize()
    return market, line, sel


def orientation(served: tuple[float, float, float] | None,
                market: tuple[float, float, float] | None) -> str:  # fmt: skip
    """ "listed", "reversed" or "unclear" (no forecast, no market, or neither way close)."""
    if served is None or market is None:
        return "unclear"
    listed = abs(market[0] - served[0]) + abs(market[2] - served[2])
    swapped = abs(market[2] - served[0]) + abs(market[0] - served[2])
    if swapped <= ORIENT_CLOSE and listed >= ORIENT_FAR:
        return "reversed"
    if listed <= ORIENT_CLOSE and swapped >= ORIENT_FAR:
        return "listed"
    return "unclear"


def swapped_feeds(session: Session, ids: list[int]) -> dict[int, str]:
    """Each swapped-venue club cup tie among `ids`: its odds feed's orientation (`orientation`).
    Other matches are absent: their feed is listed as the fixture is."""
    from sqlalchemy import func, text

    from adatta.cli import _bundle_competition_ids
    from adatta.features import neutral

    if not ids:
        return {}
    M, S, C, MP, PR = (models.Match, models.Season, models.Competition,
                       models.MarketProjection, models.ProjectionRun)  # fmt: skip
    rows: list[Any] = []
    for i in range(0, len(ids), 500):
        rows += session.execute(
            select(M, C.source_ref).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .where(M.match_id.in_(ids[i : i + 500]), C.tier == "cup", ~C.is_national)
        ).all()  # fmt: skip
    if not rows:
        return {}
    leagues, _ = _bundle_competition_ids(session)
    roles = neutral.venue_roles(session, [r[0] for r in rows], leagues, neutral.load_rules(),
                                {r[0].season_id: int(r[1]) for r in rows})  # fmt: skip
    sw = [int(m) for m, r in zip(roles["match_id"], roles["role"], strict=True)
          if r == "swapped"]  # fmt: skip
    if not sw:
        return {}
    served: dict[int, dict[str, float]] = {}
    last = (select(MP.match_id, func.max(PR.generated_at).label("g"))
            .join(PR, PR.projection_run_id == MP.projection_run_id)
            .where(MP.match_id.in_(sw), MP.market_type == "1X2").group_by(MP.match_id)
            .subquery())  # fmt: skip
    for mid, sel, p in session.execute(
        select(MP.match_id, MP.selection, MP.probability)
        .join(PR, PR.projection_run_id == MP.projection_run_id)
        .join(last, (last.c.match_id == MP.match_id) & (last.c.g == PR.generated_at))
        .where(MP.market_type == "1X2")
    ):  # fmt: skip
        served.setdefault(int(mid), {})[sel] = float(p)
    mkt: dict[int, dict[str, float]] = {}
    for mid, sel, q in session.execute(text(
        "select match_id, lower(selection), avg(1 / decimal_odds) from ("
        " select distinct on (match_id, bookmaker, selection) match_id, selection,"
        " decimal_odds from odds_snapshot where market = '1X2' and decimal_odds > 1"
        " and match_id = any(:ids) order by match_id, bookmaker, selection, observed_at desc"
        ") x group by 1, 2"), {"ids": sw}):  # fmt: skip
        mkt.setdefault(int(mid), {})[sel] = float(q)

    def three(d: dict[str, float] | None) -> tuple[float, float, float] | None:
        if d is None or set(d) != {"home", "draw", "away"}:
            return None
        t = sum(d.values())
        return d["home"] / t, d["draw"] / t, d["away"] / t

    return {m: orientation(three(served.get(m)), three(mkt.get(m))) for m in sw}


def oriented(rows: list[Any], feeds: dict[int, str], at: tuple[int, int, int]) -> list[Any]:
    """Rows (tuples, match id first) in the listed sides' terms: a reversed feed's quotes
    flipped, an unclear one's dropped. `at`: the positions of market, line (-1: none) and
    selection in a row."""
    if not feeds:
        return rows
    mk, ln, sl = at
    out = []
    for r in rows:
        how = feeds.get(r[0])
        if how == "unclear":
            continue
        if how == "reversed":
            m2, l2, s2 = flip(r[mk], r[ln] if ln >= 0 else None, r[sl])
            r = list(r)
            r[mk], r[sl] = m2, s2
            if ln >= 0:
                r[ln] = l2
            r = tuple(r)
        out.append(r)
    return out


LATE = "late"  # adatta.capture.jobs.LATE: fetched after kickoff, never a pre-match price


def price_rows(session: Session, ids: list[int], late: bool = False) -> list[PriceRow]:
    """Every usable price of these matches: (match, bookmaker, market, selection, price).
    Late prices (fetched after kickoff, owner 2026-12-24) are left out, or with `late` are
    the only ones read."""
    OS = models.OddsSnapshot
    kind = OS.snapshot_kind == LATE if late else OS.snapshot_kind != LATE
    out = []
    for i in range(0, len(ids), 500):
        for mid, bk, mk, ln, sel, odds, obs in session.execute(
            select(OS.match_id, OS.bookmaker, OS.market, OS.line, OS.selection, OS.decimal_odds,
                   OS.observed_at).where(OS.match_id.in_(ids[i : i + 500]), kind)
        ):  # fmt: skip
            spec = MARKET_SELECTIONS.get(mk)
            if spec is None or ln != spec[0] or odds is None or odds <= 1:
                continue
            out.append((mid, bk, mk, sel.lower(), (_utc(obs), float(odds))))
    return oriented(out, swapped_feeds(session, ids), (2, -1, 3))


def _pick(rows: list[PriceRow], upto: dict[int, datetime],
          since: dict[int, datetime] | None = None) -> dict[Key, Price]:  # fmt: skip
    """Per (match, bookmaker, market, selection): the last price at or before `upto`, or with
    `since` the first at or after `since` (and at or before `upto`)."""
    out: dict[Key, Price] = {}
    for mid, bk, mk, sel, (obs, odds) in rows:
        if obs > _utc(upto[mid]) or (since is not None and obs < _utc(since[mid])):
            continue
        k = (mid, bk, mk, sel)
        if k not in out or (obs < out[k][0] if since is not None else obs > out[k][0]):
            out[k] = (obs, odds)
    return out


def _fair(
    picked: dict[Key, Price], mid: int, bk: str, mk: str
) -> tuple[np.ndarray, datetime] | None:
    """One bookmaker's whole market, margin removed proportionally, and its latest price time."""
    q = [picked.get((mid, bk, mk, x)) for x in MARKET_SELECTIONS[mk][1]]
    if any(v is None for v in q):
        return None
    inv = np.array([1 / v[1] for v in q if v is not None])
    return inv / inv.sum(), max(v[0] for v in q if v is not None)


def _average(picked: dict[Key, Price]) -> dict[int, dict[str, Any]]:
    """Per match and market: the de-margined probabilities averaged over the bookmakers
    quoting every selection, and their count; under "prices", per selection, those same
    bookmakers' actual decimal odds (margin included): their mean and the best."""
    books: dict[tuple[int, str], set[str]] = {}
    for mid, bk, mk, _ in picked:
        books.setdefault((mid, mk), set()).add(bk)
    out: dict[int, dict[str, Any]] = {}
    for (mid, mk), bks in books.items():
        whole = [bk for bk in sorted(bks) if _fair(picked, mid, bk, mk) is not None]
        if not whole:
            continue
        per = [f[0] for bk in whole if (f := _fair(picked, mid, bk, mk)) is not None]
        out.setdefault(mid, {})[mk] = (np.mean(per, axis=0), len(per))
        prices = out[mid].setdefault("prices", {})
        for x in MARKET_SELECTIONS[mk][1]:
            odds = [picked[(mid, bk, mk, x)][1] for bk in whole]
            prices[x] = sc.MarketPrice(mean=float(np.mean(odds)), best=float(max(odds)),
                                       bookmakers=len(odds))  # fmt: skip
    return out


def market_view(session: Session, cutoffs: dict[int, datetime],
                rows: list[PriceRow] | None = None,
                not_before: dict[int, datetime] | None = None,
                ) -> dict[int, dict[str, Any]]:  # fmt: skip
    """Per match: the market as of its cutoff (kickoff for a played match, now for an
    upcoming one), from each bookmaker's last price at or before it; with `not_before`, only
    prices observed from then on (a decision time's window, D80). `rows`: these matches'
    prices when already read (`price_rows`)."""
    if not cutoffs:
        return {}
    rows = price_rows(session, list(cutoffs)) if rows is None else rows
    rows = [r for r in rows if r[0] in cutoffs
            and (not_before is None or r[4][0] >= _utc(not_before[r[0]]))]  # fmt: skip
    return _average(_pick(rows, cutoffs))


def late_market(session: Session, ids: list[int]) -> dict[int, tuple[dict[str, Any], datetime]]:
    """Per match with late prices: the market from them, and the provider's update time (the
    played page's labelled fallback; never scored, never in Edge or CLV)."""
    rows = price_rows(session, ids, late=True)
    if not rows:
        return {}
    view = _average(_pick(rows, {mid: datetime.max.replace(tzinfo=UTC) for mid, *_ in rows}))
    OC = models.OddsCapture
    when = dict(session.execute(
        select(OC.match_id, OC.published_at).where(OC.match_id.in_(list(view)),
                                                   OC.snapshot_kind == LATE)).all())  # fmt: skip
    return {mid: (v, _utc(t)) for mid, v in view.items() if (t := when.get(mid)) is not None}


def played_market(view: dict[str, Any] | None, hg: int, ag: int) -> sc.PlayedMarket | None:
    from adatta.eval import metrics

    if not view or "1X2" not in view:
        return None
    p, n = view["1X2"]
    k = metrics.outcomes(hg, ag)
    ou, bt = view.get("OU"), view.get("BTTS")
    return sc.PlayedMarket(
        home=float(p[0]), draw=float(p[1]), away=float(p[2]),
        over25=None if ou is None else float(ou[0][0]),
        btts=None if bt is None else float(bt[0][0]), bookmakers=n,
        prices=view.get("prices", {}),
        scores=sc.PlayedScores(
            log_loss_1x2=metrics.log_loss(p, k["1X2"]), rps_1x2=metrics.rps(p, k["1X2"]),
            brier_1x2=metrics.brier(p, k["1X2"]),
            log_loss_ou25=None if ou is None else metrics.log_loss(ou[0], k["OU2.5"]),
            log_loss_btts=None if bt is None else metrics.log_loss(bt[0], k["BTTS"]),
        ),
    )  # fmt: skip


def upcoming_market(view: dict[str, Any] | None) -> sc.MarketLine | None:
    """The market beside an upcoming forecast: never a model input; the page marks the
    selection we rate furthest above it (display only, owner 2026-11-27)."""
    if not view or "1X2" not in view:
        return None
    p, n = view["1X2"]
    ou, bt = view.get("OU"), view.get("BTTS")
    return sc.MarketLine(home=float(p[0]), draw=float(p[1]), away=float(p[2]),
                         over25=None if ou is None else float(ou[0][0]),
                         btts=None if bt is None else float(bt[0][0]),
                         bookmakers=n, prices=view.get("prices", {}))  # fmt: skip


def clv_inputs(session: Session, first: dict[int, tuple[datetime, datetime, np.ndarray]],
               rows: list[PriceRow] | None = None) -> dict[int, sc.PlayedClv]:  # fmt: skip
    """Whether the market moved our way per played match (D80: not closing-line value),
    from `first` = {match: (our first forecast's publication, kickoff, our first 1X2)}.
    Per bookmaker, the opening market is its first whole 1X2 at or after our first forecast
    and the closing market its last at or before kickoff; a bookmaker counts only if its
    closing price is later than its opening one.
    The two are averaged over those bookmakers. d = ours - opening, m = closing - opening:
    d.m > 0 means the market moved towards our forecast. `rows`: their prices when already
    read (`price_rows`)."""
    if not first:
        return {}
    rows = price_rows(session, list(first)) if rows is None else rows
    rows = [r for r in rows if r[2] == "1X2" and r[0] in first]
    kick = {mid: v[1] for mid, v in first.items()}
    opened = _pick(rows, kick, since={mid: v[0] for mid, v in first.items()})
    closed = _pick(rows, kick)
    books: dict[int, set[str]] = {}
    for mid, bk, _, _ in closed:
        books.setdefault(mid, set()).add(bk)
    out: dict[int, sc.PlayedClv] = {}
    for mid, bks in books.items():
        o_, c_ = [], []
        for bk in sorted(bks):
            fo, fc = _fair(opened, mid, bk, "1X2"), _fair(closed, mid, bk, "1X2")
            if fo is not None and fc is not None and fc[1] > fo[1]:
                o_.append(fo[0])
                c_.append(fc[0])
        if not o_:
            continue
        q_open, q_close = np.mean(o_, axis=0), np.mean(c_, axis=0)
        d, m = first[mid][2] - q_open, q_close - q_open
        out[mid] = sc.PlayedClv(moved=float(d @ m), gap=float(d @ d), bookmakers=len(o_))
    return out


def clv_summary(xs: list[sc.PlayedClv]) -> sc.ClvSummary | None:
    """The market's movement towards our first forecasts over a segment:
    - toward: the share of matches where it moved towards us (of those where it moved);
    - closed: the share of our disagreement it closed by kickoff, sum(d.m) / sum(d.d),
      with a bootstrap 95% interval over matches. 0: no information; 1: it moved all the way."""
    if not xs:
        return None
    moved = np.array([x.moved for x in xs])
    gap = np.array([x.gap for x in xs])
    nz = moved[moved != 0]
    toward = float((nz > 0).mean()) if len(nz) else None
    half = 1.96 * np.sqrt(toward * (1 - toward) / len(nz)) if toward is not None else None
    closed = float(moved.sum() / gap.sum()) if gap.sum() > 0 else None
    lo = hi = None
    if closed is not None and len(xs) > 1:
        rng = np.random.default_rng(CLV_SEED)
        idx = rng.integers(0, len(xs), size=(CLV_BOOT, len(xs)))
        g = gap[idx].sum(axis=1)
        boot = moved[idx].sum(axis=1)[g > 0] / g[g > 0]
        lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return sc.ClvSummary(
        n=len(xs), n_moved=len(nz), toward=toward,
        toward_lo=None if half is None or toward is None else max(0.0, toward - half),
        toward_hi=None if half is None or toward is None else min(1.0, toward + half),
        closed=closed, closed_lo=lo, closed_hi=hi,
    )  # fmt: skip


# ------------------------------------------------------------------- odds_summary (D81)

QuoteKey = tuple[str, float | None, str]
_HAS_SUMMARY: list[bool] = []


def summary_quotes(session: Session, cutoffs: dict[int, datetime],
                   not_before: dict[int, datetime] | None = None,
                   markets: tuple[str, ...] | None = None,
                   ) -> dict[int, dict[QuoteKey, sc.SelectionMarket]]:  # fmt: skip
    """Per match: each summarised selection's last row at or before its cutoff (with
    `not_before`, observed from then on), of `markets` or every one: the market beside the
    switcher's groups. Empty until migration 0022 has made the table."""
    last: dict[int, dict[QuoteKey, tuple[datetime, sc.SelectionMarket]]] = {}
    for r in summary_rows(session, list(cutoffs), markets):
        mid, obs = r[0], r[4]
        if obs > _utc(cutoffs[mid]) or (not_before is not None and obs < _utc(not_before[mid])):
            continue
        k = (r[1], r[2], r[3])
        have = last.setdefault(mid, {}).get(k)
        if have is None or obs > have[0]:
            last[mid][k] = (obs, sc.SelectionMarket(p=r[5], mean=r[6], best=r[7], books=r[8]))
    return {mid: {k: v[1] for k, v in by.items()} for mid, by in last.items()}


# match, market, line, selection, observed (UTC), fair_p, odds_mean, odds_best, books,
# sharp_odds, sharp_p
SummaryRow = tuple[int, str, float | None, str, datetime, float, float, float, int,
                   float | None, float | None]  # fmt: skip


def summary_rows(session: Session, ids: list[int],
                 markets: tuple[str, ...] | None = None) -> list[SummaryRow]:  # fmt: skip
    """odds_summary's rows of these matches (of `markets`, or every one), as plain tuples."""
    from sqlalchemy import inspect

    if not ids:
        return []
    if not _HAS_SUMMARY:
        _HAS_SUMMARY.append(inspect(session.get_bind()).has_table("odds_summary"))
    if not _HAS_SUMMARY[0]:
        return []
    OS = models.OddsSummary
    cols = (OS.match_id, OS.market, OS.line, OS.selection, OS.observed_at, OS.fair_p,
            OS.odds_mean, OS.odds_best, OS.books, OS.sharp_odds, OS.sharp_p)  # fmt: skip
    out: list[SummaryRow] = []
    for i in range(0, len(ids), 500):
        q = select(*cols).where(OS.match_id.in_(ids[i : i + 500]))
        if markets is not None:
            q = q.where(OS.market.in_(markets))
        for r in session.execute(q):
            out.append((r[0], r[1], r[2], r[3], _utc(r[4]), *r[5:]))
    return oriented(out, swapped_feeds(session, ids), (1, 2, 3))


def matches_priced(session: Session) -> dict[tuple[int, int], int]:
    """(competition_id, season year) -> matches with at least one stored price summary: a
    count for the coverage page (D92), never a price."""
    from sqlalchemy import func

    M, S, X = models.Match, models.Season, models.OddsSummary
    return {(int(c), int(y)): int(n) for c, y, n in session.execute(
        select(S.competition_id, S.year, func.count(func.distinct(X.match_id)))
        .join(M, M.season_id == S.season_id).join(X, X.match_id == M.match_id)
        .group_by(S.competition_id, S.year)).all()}  # fmt: skip
