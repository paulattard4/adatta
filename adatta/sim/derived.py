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


# ------------------------------------------------------- settling and naming every market

HALF = frozenset({"HT1X2", "HTFT", "HTOU"})  # settled on the half-time score (P3b-2)
TWO_WAY = {"OU": ("over", "under"), "HTOU": ("over", "under"), "TTH": ("over", "under"),
           "TTA": ("over", "under"), "BTTS": ("yes", "no"), "CLEANH": ("yes", "no"),
           "CLEANA": ("yes", "no"), "DNB": ("home", "away"), "AH": ("home", "away")}  # fmt: skip


@cache
def _outcome(hg: int, ag: int) -> dict[Key, bool | None]:
    return outcome(hg, ag)


def came_in(market: str, line: float | None, sel: str, hg: int, ag: int,
            ht: tuple[int, int] | None = None) -> bool | None:  # fmt: skip
    """Whether any served selection came in: the full-time ones on the 90-minute score, the
    half-time ones (HALF) on the half-time score `ht`, which they need. None: void (draw no
    bet on a draw)."""
    d, t = hg - ag, hg + ag
    res = "1" if d > 0 else "2" if d < 0 else "X"
    if market in HALF:
        if ht is None:
            raise ValueError(f"{market} needs the half-time score")
        h1, a1 = ht
        r1 = "1" if h1 > a1 else "2" if h1 < a1 else "X"
        if market == "HT1X2":
            return sel == r1
        if market == "HTOU":
            return (h1 + a1 > (line or 0.0)) == (sel == "over")
        return sel == f"{r1}/{res}"
    if market == "1X2":
        return sel == {"1": "home", "X": "draw", "2": "away"}[res]
    if market == "BTTS":
        return (hg > 0 and ag > 0) == (sel == "yes")
    if market in ("OU", "TTH", "TTA"):
        g = t if market == "OU" else hg if market == "TTH" else ag
        return (g > (line or 0.0)) == (sel == "over")
    return _outcome(hg, ag)[(market, line, sel)]


def market_name(market: str, line: float | None) -> str:
    """A market and its line as one short name: OU1.5, HTOU0.5, AH-0.5, EH+1, DC."""
    if line is None:
        return market
    if market in ("AH", "EH"):
        return f"{market}{line:+g}"
    return f"{market}{line:g}"


def _sign(x: float) -> str:
    return f"{'+' if x > 0 else '−' if x < 0 else ''}{abs(x):g}"


_SEL = {"home": "Home", "draw": "Draw", "away": "Away", "over": "Over", "under": "Under",
        "yes": "Yes", "no": "No"}  # fmt: skip
_HT = {"1": "H", "X": "D", "2": "A"}


def market_label(market: str, line: float | None) -> str:
    """A market as the dashboard names it (web/components/MarketGroup.tsx)."""
    base = {"1X2": "1X2", "OU": "Goals", "BTTS": "Both teams score", "HT1X2": "HT result",
            "HTFT": "HT/FT", "HTOU": "HT goals", "SCORE": "Correct score",
            "DC": "Double chance", "DNB": "Draw no bet", "AH": "Asian handicap",
            "EH": "European handicap", "TTH": "Home goals", "TTA": "Away goals",
            "CLEANH": "Home clean sheet", "CLEANA": "Away clean sheet",
            }.get(market, market)  # fmt: skip
    if line is None:
        return base
    return f"{base} (home {_sign(line)})" if market in ("AH", "EH") else f"{base} {line:g}"


def selection_label(market: str, line: float | None, sel: str) -> str:
    """One selection as the dashboard's cells name it (MarketGroup.tsx's cellLabel)."""
    ln = line or 0.0
    s = _SEL.get(sel, sel)
    match market:
        case "1X2":
            return s
        case "BTTS":
            return f"BTTS {s}"
        case "OU":
            return f"{s} {ln:g}"
        case "HTOU":
            return f"HT {s} {ln:g}"
        case "TTH" | "TTA":
            return f"{'Home' if market == 'TTH' else 'Away'} {s} {ln:g}"
        case "AH":
            return f"Home {_sign(ln)}" if sel == "home" else f"Away {_sign(-ln)}"
        case "EH":
            return f"Hcp {_sign(ln)} {s}"
        case "DC":
            return {"1X": "Home or draw", "12": "Home or away", "X2": "Draw or away"}.get(sel, sel)
        case "DNB":
            return f"No draw {s}"
        case "CLEANH" | "CLEANA":
            return f"{'Home' if market == 'CLEANH' else 'Away'} clean sheet {s}"
        case "HT1X2":
            return "HT " + {"1": "Home", "X": "Draw", "2": "Away"}.get(sel, sel)
        case "HTFT":
            return "HT/FT " + "/".join(_HT.get(x, x) for x in sel.split("/"))
        case "SCORE":
            return f"Score {sel}"
    return f"{market_label(market, line)} {s}"
