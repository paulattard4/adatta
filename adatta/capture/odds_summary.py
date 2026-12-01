"""D81: odds for every served market beyond odds_snapshot's three, as one compact row per
capture and selection (owner, 2026-11-30: "Compact summary table"). Evaluation only: never a
model input (principle 1). Every bookmaker's price stays in the raw payload.

Per (market, line), the bookmakers quoting every selection of it ("whole") count:
- fair_p: the mean over them of each bookmaker's margin-free probability (proportional).
  Double chance's selections overlap (each result counted twice), so its implied
  probabilities are scaled to sum to 2. Correct score is never quoted whole (no "any
  other"), so each bookmaker's quoted scores are scaled to sum to 1 and every bookmaker
  quoting at least one score counts: an approximation that ignores the unquoted tail. Only
  scores to 5-5 are stored, as served.
- odds_mean and odds_best: the quoted odds (never de-margined) over the same bookmakers.
- sharp_odds and sharp_p: Pinnacle's, where it quotes the market whole.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from adatta.adapters import api_football_capture as afc
from adatta.db import models

SHARP = "Pinnacle"
SCORE_TOP = 5  # correct score is served to 5-5 (adatta.sim.derived): the rest isn't stored
# selections per (market): a bookmaker quotes the market whole when it quotes all of them
WHOLE: dict[str, tuple[str, ...]] = {
    "OU": ("over", "under"), "DC": ("1X", "12", "X2"), "DNB": ("home", "away"),
    "AH": ("home", "away"), "EH": ("home", "draw", "away"), "HT1X2": ("1", "X", "2"),
    "HTFT": tuple(f"{a}/{b}" for a in "1X2" for b in "1X2"), "HTOU": ("over", "under"),
    "TTH": ("over", "under"), "TTA": ("over", "under"), "CLEANH": ("yes", "no"),
    "CLEANA": ("yes", "no"),
}  # fmt: skip


@dataclass(frozen=True)
class Row:
    market: str
    line: float | None
    selection: str
    books: int
    fair_p: float
    odds_mean: float
    odds_best: float
    sharp_odds: float | None
    sharp_p: float | None


def summarise(prices: list[afc.Price]) -> list[Row]:
    """One Row per selection of every market quoted whole by at least one bookmaker."""
    book: dict[tuple[str, float | None], dict[str, dict[str, float]]] = defaultdict(dict)
    for p in prices:
        book[(p.market, p.line)].setdefault(p.bookmaker, {})[p.selection] = p.decimal_odds
    out: list[Row] = []
    for (mk, line), by_book in sorted(book.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0.0)):
        if mk == "SCORE":
            whole = {bk: q for bk, q in by_book.items() if q}
            sels = sorted({s for q in whole.values() for s in q})
        else:
            sels = list(WHOLE[mk])
            whole = {bk: q for bk, q in by_book.items() if all(s in q for s in sels)}
        if not whole:
            continue
        total = 2.0 if mk == "DC" else 1.0
        fair: dict[str, dict[str, float]] = {}
        for bk, q in whole.items():
            inv = {s: 1.0 / o for s, o in q.items() if s in sels}
            k = total / sum(inv.values())
            fair[bk] = {s: v * k for s, v in inv.items()}
        for s in sels:
            if mk == "SCORE" and max(int(x) for x in s.split("-")) > SCORE_TOP:
                continue  # in the de-margining above, never stored
            have = [bk for bk in whole if s in whole[bk]]
            if not have:
                continue
            odds = [whole[bk][s] for bk in have]
            sharp = whole.get(SHARP, {}).get(s)
            out.append(Row(
                market=mk, line=line, selection=s, books=len(have),
                fair_p=sum(fair[bk][s] for bk in have) / len(have),
                odds_mean=sum(odds) / len(odds), odds_best=max(odds), sharp_odds=sharp,
                sharp_p=fair[SHARP][s] if sharp is not None else None,
            ))  # fmt: skip
    return out


def rows_for(odds: dict[str, Any], capture: models.OddsCapture, match_id: int,
             kind: str, observed: datetime) -> list[models.OddsSummary]:  # fmt: skip
    """The odds_summary rows of one capture's /odds item."""
    return [
        models.OddsSummary(
            match_id=match_id,
            source_id=capture.source_id,
            capture_id=capture.capture_id,
            snapshot_kind=kind,
            observed_at=observed,
            published_at=capture.published_at,
            market=r.market,
            line=r.line,
            selection=r.selection,
            books=r.books,
            fair_p=r.fair_p,
            odds_mean=r.odds_mean,
            odds_best=r.odds_best,
            sharp_odds=r.sharp_odds,
            sharp_p=r.sharp_p,
        )
        for r in summarise(afc.parse_extra_odds(odds))
    ]
