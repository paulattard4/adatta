"""§15.1-§15.2 definitions on given prices (D80).

- Decision time: a forecast milestone, with the forecast published at it (its projection
  run's generation time, `gen`).
- Decision prices: each bookmaker's last price in [gen - 6 h, gen + 30 min]. The capture tick
  writes a milestone's odds and forecast in the same run, the odds stamped minutes after.
- Closing prices: each bookmaker's last price at or before kickoff.
- A bookmaker counts only if it quotes every selection of the market (a whole market).
- The market: each bookmaker's prices de-margined proportionally; per odds source:
  consensus (the mean over bookmakers; the mean quoted odds are the price taken), sharp
  (Pinnacle alone) or best (the consensus probability, the best quoted price taken).
- Expected value: ours x the decision odds - 1 (odds as quoted, never de-margined).
- Probability edge: ours - the de-margined decision market (a diagnostic).
- Closing-line value: the decision odds x the de-margined closing probability - 1, the
  closing consensus (Pinnacle's own for the sharp source).
- A selection: EV > 0 at the decision odds, with decision and closing prices.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[np.float64]

# shown name -> (the odds feed's market, line, selections in order)
MARKETS: dict[str, tuple[str, float | None, tuple[str, ...]]] = {
    "1X2": ("1X2", None, ("home", "draw", "away")),
    "OU2.5": ("OU", 2.5, ("over", "under")),
    "BTTS": ("BTTS", None, ("yes", "no")),
}
FEED = {feed: name for name, (feed, _, _) in MARKETS.items()}
# the forecast milestones (adatta.sim.serve.due_milestones): "close" is published from 20 min
# before kickoff; "lineup" is an odds-capture time, not a forecast
MILESTONES = ("initial", "T-7d", "T-24h", "T-60m", "close")
SOURCES = ("consensus", "sharp", "best")
SHARP = "Pinnacle"
DECISION_BEFORE = timedelta(hours=6)
DECISION_AFTER = timedelta(minutes=30)

Quote = tuple[str, str, str, datetime, float]  # bookmaker, feed market, selection, observed, odds
Forecast = dict[tuple[str, str], tuple[float, float | None]]  # (market, sel) -> (p, 90% width)


def last_books(quotes: Iterable[Quote], feed: str, sels: tuple[str, ...],
               lo: datetime | None, hi: datetime) -> dict[str, dict[str, float]]:  # fmt: skip
    """Per bookmaker quoting every selection: its last price of each in [lo, hi]."""
    last: dict[str, dict[str, tuple[datetime, float]]] = {}
    for bk, mk, sel, obs, odds in quotes:
        if mk != feed or sel not in sels or obs > hi or (lo is not None and obs < lo):
            continue
        cur = last.setdefault(bk, {}).get(sel)
        if cur is None or obs > cur[0]:
            last[bk][sel] = (obs, odds)
    return {bk: {s: v[1] for s, v in x.items()} for bk, x in sorted(last.items())
            if len(x) == len(sels)}  # fmt: skip


def fair(book: dict[str, float], sels: tuple[str, ...]) -> Arr:
    """One bookmaker's market with its margin removed proportionally."""
    inv = np.array([1 / book[s] for s in sels])
    return np.asarray(inv / inv.sum())


@dataclass(frozen=True)
class Market:
    fair: Arr  # de-margined probabilities, per selection
    odds: Arr  # the price taken, as quoted, per selection
    books: int


def markets(books: dict[str, dict[str, float]], sels: tuple[str, ...],
            sources: Iterable[str]) -> dict[str, Market]:  # fmt: skip
    """The decision market of each odds source (module docstring), from one pass over the
    bookmakers: consensus and best share the mean de-margined probability; sharp is
    Pinnacle's own."""
    if not books:
        return {}
    names = list(books)
    quoted = np.array([[books[bk][s] for s in sels] for bk in names])
    inv = 1 / quoted
    fairs = inv / inv.sum(axis=1, keepdims=True)
    out = {}
    for src in sources:
        if src == "sharp":
            if SHARP in books:
                i = names.index(SHARP)
                out[src] = Market(fair=fairs[i], odds=quoted[i], books=1)
        else:
            take = quoted.max(axis=0) if src == "best" else quoted.mean(axis=0)
            out[src] = Market(fair=fairs.mean(axis=0), odds=take, books=len(names))
    return out


def market(books: dict[str, dict[str, float]], sels: tuple[str, ...],
           source: str) -> Market | None:  # fmt: skip
    """The decision market of one odds source."""
    return markets(books, sels, (source,)).get(source)


def close(books: dict[str, dict[str, float]], sels: tuple[str, ...],
          source: str) -> tuple[Arr, int] | None:  # fmt: skip
    """The de-margined closing probabilities CLV is judged by: the consensus, or Pinnacle's
    own for the sharp source."""
    m = market(books, sels, "sharp" if source == "sharp" else "consensus")
    return None if m is None else (m.fair, m.books)


def forecast(rows: Iterable[tuple[str, float | None, str, float, float | None, float | None]]
             ) -> Forecast:  # fmt: skip
    """Our probabilities of the shown markets from stored projection rows (market_type,
    line, selection, p, interval lo, hi). The stored two-way rows hold one side (over, yes);
    the other is its complement, with the same interval width."""
    out: Forecast = {}
    for mk, line, sel, p, lo, hi in rows:
        name = FEED.get(mk)
        if name is None or line != MARKETS[name][1]:
            continue
        width = None if lo is None or hi is None else float(hi - lo)
        out[(name, sel.lower())] = (float(p), width)
    for name in ("OU2.5", "BTTS"):
        a, b = MARKETS[name][2]
        if (name, a) in out and (name, b) not in out:
            out[(name, b)] = (1 - out[(name, a)][0], out[(name, a)][1])
    return out


def outcomes(hg: int, ag: int) -> dict[tuple[str, str], bool]:
    """Which selections came in, on the 90-minute score."""
    goals, both = hg + ag, hg > 0 and ag > 0
    return {("1X2", "home"): hg > ag, ("1X2", "draw"): hg == ag, ("1X2", "away"): hg < ag,
            ("OU2.5", "over"): goals > 2.5, ("OU2.5", "under"): goals < 2.5,
            ("BTTS", "yes"): both, ("BTTS", "no"): not both}  # fmt: skip


@dataclass(frozen=True)
class Selection:
    match_id: int
    kickoff: datetime
    milestone: str
    generated_at: datetime
    source: str
    market: str
    selection: str
    ours: float
    width: float | None  # our 90% interval width; None for a point forecast (C2 baseline)
    decision_p: float  # the de-margined decision market
    odds: float  # the price taken, as quoted
    books: int
    close_p: float | None  # the de-margined close; None before kickoff
    close_books: int
    won: bool | None  # None before the result

    @property
    def ev(self) -> float:
        return self.ours * self.odds - 1

    @property
    def edge(self) -> float:
        return self.ours - self.decision_p

    @property
    def clv(self) -> float | None:
        return None if self.close_p is None else self.odds * self.close_p - 1

    @property
    def profit(self) -> float | None:
        return None if self.won is None else (self.odds - 1 if self.won else -1.0)


def selections(match_id: int, kickoff: datetime,
               forecasts: dict[str, tuple[datetime, Forecast]], quotes: list[Quote],
               score: tuple[int, int] | None, milestones: Iterable[str] = MILESTONES,
               sources: Iterable[str] = SOURCES, every: bool = False,
               closed: bool = True) -> list[Selection]:  # fmt: skip
    """One match's selections: per milestone with a forecast published before kickoff, per
    odds source, every selection with EV > 0 at its decision odds (with `every`, all of
    them, for the match page's strip). With `closed`, a selection needs closing prices."""
    won = outcomes(*score) if score is not None else None
    by_feed: dict[str, list[Quote]] = {}
    for q in quotes:
        by_feed.setdefault(q[1], []).append(q)
    sources = tuple(sources)
    closes: dict[str, dict[str, Market]] = {}  # the close per source, once per market
    out = []
    for ms in milestones:
        if ms not in forecasts or forecasts[ms][0] >= kickoff:
            continue
        gen, fc = forecasts[ms]
        for name, (feed, _, sels) in MARKETS.items():
            if not all((name, s) in fc for s in sels) or feed not in by_feed:
                continue
            qs = by_feed[feed]
            dec = last_books(qs, feed, sels, gen - DECISION_BEFORE, gen + DECISION_AFTER)
            if closed and feed not in closes:
                closes[feed] = markets(last_books(qs, feed, sels, None, kickoff), sels,
                                       ("consensus", "sharp"))  # fmt: skip
            decs = markets(dec, sels, sources)
            for src in sources:
                d = decs.get(src)
                cm = closes.get(feed, {}).get("sharp" if src == "sharp" else "consensus")
                c = None if cm is None else (cm.fair, cm.books)
                if d is None or (closed and c is None):
                    continue
                for j, s in enumerate(sels):
                    p, width = fc[(name, s)]
                    if not every and p * d.odds[j] - 1 <= 0:
                        continue
                    out.append(Selection(
                        match_id=match_id, kickoff=kickoff, milestone=ms, generated_at=gen,
                        source=src, market=name, selection=s, ours=p, width=width,
                        decision_p=float(d.fair[j]), odds=float(d.odds[j]), books=d.books,
                        close_p=None if c is None else float(c[0][j]),
                        close_books=0 if c is None else c[1],
                        won=None if won is None else won[(name, s)],
                    ))  # fmt: skip
    return out


# ------------------------------------------------- every served market, from odds_summary

# a market name (adatta.sim.derived.market_name), selection, observed, consensus fair_p,
# mean odds, best odds, books, Pinnacle's odds, Pinnacle's fair p
SumQuote = tuple[str, str, datetime, float, float, float, int, float | None, float | None]


def summary_selections(match_id: int, kickoff: datetime,
                       forecasts: dict[str, tuple[datetime, Forecast]],
                       quotes: list[SumQuote], won: dict[tuple[str, str], bool | None] | None,
                       milestones: Iterable[str] = MILESTONES,
                       sources: Iterable[str] = SOURCES) -> list[Selection]:  # fmt: skip
    """The switcher groups' markets (D81) by the same definitions, read from odds_summary:
    one row per capture and selection, already de-margined over the bookmakers quoting the
    market whole. The decision market is the last capture in [gen - 6 h, gen + 30 min], never
    after kickoff; the close the last at or before kickoff. Consensus and best share the
    consensus probability; sharp is Pinnacle's own, decision and close. A void selection
    (draw no bet on a draw) has `won` None and is left out of settled summaries."""
    by: dict[tuple[str, str], list[SumQuote]] = {}
    for q in quotes:
        if q[2] <= kickoff:
            by.setdefault((q[0], q[1]), []).append(q)
    for qs in by.values():
        qs.sort(key=lambda q: q[2])
    sources = tuple(sources)
    out = []
    for ms in milestones:
        if ms not in forecasts or forecasts[ms][0] >= kickoff:
            continue
        gen, fc = forecasts[ms]
        lo, hi = gen - DECISION_BEFORE, min(gen + DECISION_AFTER, kickoff)
        for (name, sel), (p, width) in fc.items():
            xs = by.get((name, sel))
            if not xs:
                continue
            dec = next((q for q in reversed(xs) if lo <= q[2] <= hi), None)
            if dec is None:
                continue
            cl = xs[-1]
            for src in sources:
                if src == "sharp":
                    if dec[7] is None or dec[8] is None or cl[8] is None:
                        continue
                    odds, fair_p, books, close_p, cb = dec[7], dec[8], 1, cl[8], 1
                else:
                    odds = dec[5] if src == "best" else dec[4]
                    fair_p, books, close_p, cb = dec[3], dec[6], cl[3], cl[6]
                if p * odds - 1 <= 0:
                    continue
                out.append(Selection(
                    match_id=match_id, kickoff=kickoff, milestone=ms, generated_at=gen,
                    source=src, market=name, selection=sel, ours=p, width=width,
                    decision_p=fair_p, odds=odds, books=books, close_p=close_p,
                    close_books=cb, won=None if won is None else won.get((name, sel)),
                ))  # fmt: skip
    return out
