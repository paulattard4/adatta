"""Derived full-time markets (D81, docs/DASHBOARD_TASKS.md "More markets"): sums over the
served 90-minute score matrix (§8.2, principle 6), so each is coherent with 1X2 and the
totals by construction. No new model.

`probs(m)` takes one matrix (n, n) or per-draw matrices (draws, n, n), rows home goals,
columns away goals, and returns {(market_type, line, selection): probability}; `outcome`
says which selections came in for a 90-minute score (None where a selection is void: draw
no bet on a draw). `MARKETS` lists each market's selections, the unit a market is judged
and served by.
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

Arr = NDArray[np.float64]
Key = tuple[str, float | None, str]

TOTAL_LINES = (0.5, 4.5, 5.5)  # beside the served 1.5, 2.5, 3.5
TEAM_LINES = (0.5, 1.5, 2.5)
AH_LINES = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)  # the home side's handicap; no push lines
EH_LINES = (-1.0, 1.0)  # European (three-way) handicap on the home side
EXACT_TOP = 5  # exact total goals 0..4 and "5+"
SCORE_TOP = 5  # correct score to 5-5, then "other"
MARGIN_TOP = 3  # winning margin 1, 2, "3+"

# market name -> its selections, in order (with its line where it has one)
MARKETS: dict[tuple[str, float | None], tuple[str, ...]] = {
    **{("OU", line): ("over", "under") for line in TOTAL_LINES},
    ("TG", None): (*(str(k) for k in range(EXACT_TOP)), f"{EXACT_TOP}+"),
    ("DC", None): ("1X", "12", "X2"),
    ("DNB", None): ("home", "away"),
    **{("AH", line): ("home", "away") for line in AH_LINES},
    **{("EH", line): ("home", "draw", "away") for line in EH_LINES},
    **{("TTH", line): ("over", "under") for line in TEAM_LINES},
    **{("TTA", line): ("over", "under") for line in TEAM_LINES},
    ("CLEANH", None): ("yes", "no"),
    ("CLEANA", None): ("yes", "no"),
    ("WTN", None): ("home", "away", "no"),
    ("MARGIN", None): (*(f"H{k}" for k in range(1, MARGIN_TOP)), f"H{MARGIN_TOP}+", "D",
                       *(f"A{k}" for k in range(1, MARGIN_TOP)), f"A{MARGIN_TOP}+"),
    ("ODDEVEN", None): ("odd", "even"),
    ("SCORE", None): (*(f"{h}-{a}" for h in range(SCORE_TOP + 1) for a in range(SCORE_TOP + 1)),
                      "other"),
}  # fmt: skip

OVERLAPPING = {"DC"}  # its selections overlap (two of 1X, 12, X2 come in): judged one by one

NAMES = {
    "OU": "Total goals over/under", "TG": "Exact total goals", "DC": "Double chance",
    "DNB": "Draw no bet", "AH": "Asian handicap", "EH": "European handicap",
    "TTH": "Home team total", "TTA": "Away team total", "CLEANH": "Home clean sheet",
    "CLEANA": "Away clean sheet", "WTN": "Win to nil", "MARGIN": "Winning margin",
    "ODDEVEN": "Odd/even total", "SCORE": "Correct score",
}  # fmt: skip


def probs(m: Arr) -> dict[Key, Any]:
    """Every derived selection's probability, from one matrix or per-draw matrices (each
    entry then has the draws' shape). Draw no bet is conditional on no draw (a draw voids
    the bet)."""
    m = np.asarray(m, dtype=np.float64)
    one = m.ndim == 2
    if one:
        m = m[None]
    n = m.shape[1]
    i, j = np.indices((n, n))
    diff, tot = i - j, i + j

    def mass(mask: NDArray[np.bool_]) -> Arr:
        return np.asarray(m[:, mask].sum(axis=1))

    home, draw, away = mass(diff > 0), mass(diff == 0), mass(diff < 0)
    out: dict[Key, Arr] = {}
    for line in TOTAL_LINES:
        over = mass(tot > line)
        out[("OU", line, "over")], out[("OU", line, "under")] = over, 1 - over
    for k in range(EXACT_TOP):
        out[("TG", None, str(k))] = mass(tot == k)
    out[("TG", None, f"{EXACT_TOP}+")] = mass(tot >= EXACT_TOP)
    out[("DC", None, "1X")], out[("DC", None, "12")] = home + draw, home + away
    out[("DC", None, "X2")] = draw + away
    out[("DNB", None, "home")] = home / np.maximum(home + away, 1e-300)
    out[("DNB", None, "away")] = away / np.maximum(home + away, 1e-300)
    for line in AH_LINES:  # home covers when home goals + line > away goals
        cover = mass(diff + line > 0)
        out[("AH", line, "home")], out[("AH", line, "away")] = cover, 1 - cover
    for line in EH_LINES:
        adj = diff + int(line)
        out[("EH", line, "home")] = mass(adj > 0)
        out[("EH", line, "draw")] = mass(adj == 0)
        out[("EH", line, "away")] = mass(adj < 0)
    for line in TEAM_LINES:
        oh, oa = mass(i > line), mass(j > line)
        out[("TTH", line, "over")], out[("TTH", line, "under")] = oh, 1 - oh
        out[("TTA", line, "over")], out[("TTA", line, "under")] = oa, 1 - oa
    nil_a, nil_h = mass(j == 0), mass(i == 0)  # the away side scores none / the home side
    out[("CLEANH", None, "yes")], out[("CLEANH", None, "no")] = nil_a, 1 - nil_a
    out[("CLEANA", None, "yes")], out[("CLEANA", None, "no")] = nil_h, 1 - nil_h
    wh, wa = mass((diff > 0) & (j == 0)), mass((diff < 0) & (i == 0))
    out[("WTN", None, "home")], out[("WTN", None, "away")] = wh, wa
    out[("WTN", None, "no")] = 1 - wh - wa
    for k in range(1, MARGIN_TOP):
        out[("MARGIN", None, f"H{k}")] = mass(diff == k)
        out[("MARGIN", None, f"A{k}")] = mass(diff == -k)
    out[("MARGIN", None, f"H{MARGIN_TOP}+")] = mass(diff >= MARGIN_TOP)
    out[("MARGIN", None, f"A{MARGIN_TOP}+")] = mass(diff <= -MARGIN_TOP)
    out[("MARGIN", None, "D")] = draw
    odd = mass(tot % 2 == 1)
    out[("ODDEVEN", None, "odd")], out[("ODDEVEN", None, "even")] = odd, 1 - odd
    shown = np.zeros(m.shape[0])
    for h in range(SCORE_TOP + 1):
        for a in range(SCORE_TOP + 1):
            p = np.asarray(m[:, h, a]) if h < n and a < n else np.zeros(m.shape[0])
            out[("SCORE", None, f"{h}-{a}")] = p
            shown = shown + p
    out[("SCORE", None, "other")] = 1 - shown
    return {k: (float(v[0]) if one else v) for k, v in out.items()}


def outcome(hg: int, ag: int) -> dict[Key, bool | None]:
    """Which derived selections came in for a 90-minute score; None: void (draw no bet on a
    draw)."""
    d, t = hg - ag, hg + ag
    out: dict[Key, bool | None] = {}
    for line in TOTAL_LINES:
        out[("OU", line, "over")], out[("OU", line, "under")] = t > line, t < line
    for k in range(EXACT_TOP):
        out[("TG", None, str(k))] = t == k
    out[("TG", None, f"{EXACT_TOP}+")] = t >= EXACT_TOP
    out[("DC", None, "1X")], out[("DC", None, "12")], out[("DC", None, "X2")] = (
        d >= 0,
        d != 0,
        d <= 0,
    )
    out[("DNB", None, "home")] = None if d == 0 else d > 0
    out[("DNB", None, "away")] = None if d == 0 else d < 0
    for line in AH_LINES:
        out[("AH", line, "home")], out[("AH", line, "away")] = d + line > 0, d + line < 0
    for line in EH_LINES:
        a = d + int(line)
        out[("EH", line, "home")], out[("EH", line, "draw")] = a > 0, a == 0
        out[("EH", line, "away")] = a < 0
    for line in TEAM_LINES:
        out[("TTH", line, "over")], out[("TTH", line, "under")] = hg > line, hg < line
        out[("TTA", line, "over")], out[("TTA", line, "under")] = ag > line, ag < line
    out[("CLEANH", None, "yes")], out[("CLEANH", None, "no")] = ag == 0, ag > 0
    out[("CLEANA", None, "yes")], out[("CLEANA", None, "no")] = hg == 0, hg > 0
    wh, wa = d > 0 and ag == 0, d < 0 and hg == 0
    out[("WTN", None, "home")], out[("WTN", None, "away")] = wh, wa
    out[("WTN", None, "no")] = not (wh or wa)
    for k in range(1, MARGIN_TOP):
        out[("MARGIN", None, f"H{k}")], out[("MARGIN", None, f"A{k}")] = d == k, d == -k
    out[("MARGIN", None, f"H{MARGIN_TOP}+")] = d >= MARGIN_TOP
    out[("MARGIN", None, f"A{MARGIN_TOP}+")] = d <= -MARGIN_TOP
    out[("MARGIN", None, "D")] = d == 0
    out[("ODDEVEN", None, "odd")], out[("ODDEVEN", None, "even")] = t % 2 == 1, t % 2 == 0
    for h in range(SCORE_TOP + 1):
        for a in range(SCORE_TOP + 1):
            out[("SCORE", None, f"{h}-{a}")] = (hg, ag) == (h, a)
    out[("SCORE", None, "other")] = hg > SCORE_TOP or ag > SCORE_TOP
    return out


# ------------------------------------------------------------------------------- serving

SERVED_FILE = Path("config/derived_markets.yml")
Market = tuple[str, float | None]


@cache
def served(scope: str) -> frozenset[Market]:
    """The markets that passed D81's checks for a scope ("bundles" or "c2")."""
    raw = yaml.safe_load(SERVED_FILE.read_text())["derived_markets"].get(scope) or []
    return frozenset((str(mk), None if line is None else float(line)) for mk, line in raw)


def served_digest() -> str:
    """The served list's hash, recorded in each projection run's component_versions."""
    return hashlib.sha256(SERVED_FILE.read_bytes()).hexdigest()[:16]


def keys(markets: frozenset[Market]) -> list[Key]:
    return [(mk, line, sel) for (mk, line), sels in MARKETS.items() if (mk, line) in markets
            for sel in sels]  # fmt: skip


def summarise(m: Arr, markets: frozenset[Market], interval: tuple[float, float]
              ) -> dict[Key, tuple[float, float, float]]:  # fmt: skip
    """The served derived selections of one fixture's per-draw matrices (draws, n, n):
    (posterior mean, lower, upper) as the served markets (`serve.summarise`)."""
    if not markets:
        return {}
    p = probs(m)
    out: dict[Key, tuple[float, float, float]] = {}
    for k in keys(markets):
        lo, hi = np.quantile(p[k], interval)
        out[k] = (float(np.mean(p[k])), float(lo), float(hi))
    return out


def point(m: Arr, markets: frozenset[Market]) -> dict[Key, float]:
    """The served derived selections of one matrix (a point forecast, C2)."""
    if not markets:
        return {}
    p = probs(m)
    return {k: float(p[k]) for k in keys(markets)}
