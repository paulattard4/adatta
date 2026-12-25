"""The pre-registered edge test (D80; `config/edge_live_gate.yml`, register O8), which gates
the "has edge" filter. Read once, after its window closes:

1. mean CLV > 0 and its 95% interval, a bootstrap over matches, excludes 0;
2. every calibrated outcome's ECE on the window's T-24h forecasts within its noise floor
   (`ece_quantile`: 0.99 each, the five sharing 0.95; amended before the window opened);
3. the selections' hit rate minus our mean probability: its 95% interval reaches 0 or above.

The verdict is stored once (`VERDICT_KEY`) with the gate file's hash; a second read returns
it unchanged, and a read under a different gate file is refused (an opened window is never
re-judged). Before `opens_after` nothing is read: `progress` gives counts only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adatta.adapters.storage import RawStore, try_get
from adatta.edge import stats
from adatta.edge.clv import FEED, Selection

GATE_FILE = Path("config/edge_live_gate.yml")
VERDICT_KEY = "edge/gate/verdict.json"


class TooEarly(RuntimeError):
    """The window is still open: nothing is read before opens_after."""


class AlreadyRead(RuntimeError):
    """A verdict exists under another gate file: an opened window is never re-judged."""


def _day(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=UTC)


@dataclass(frozen=True)
class Gate:
    milestone: str
    markets: tuple[str, ...]  # shown names (1X2, OU2.5, BTTS)
    rule: str
    close: str
    window_from: datetime
    window_to: datetime
    opens_after: datetime
    level: float
    ece_quantile: float
    boot: int
    seed: int
    digest: str
    exclude_leagues: tuple[int, ...] = ()  # provider ids left out (2026-12-06 amendment)
    # tier -> shown market names left out (D158, 2026-12-25: markets first served after
    # registration in competitions already in the population)
    exclude_markets: tuple[tuple[str, tuple[str, ...]], ...] = ()


def load(path: Path = GATE_FILE) -> Gate:
    raw = path.read_bytes()
    g = yaml.safe_load(raw)["edge_live_gate"]
    if g["rule"] != "ev_positive":
        raise ValueError(f"unknown rule {g['rule']}")
    return Gate(
        milestone=g["milestone"], markets=tuple(FEED[m] for m in g["markets"]), rule=g["rule"],
        close=g["close"], window_from=_day(g["window_from"]), window_to=_day(g["window_to"]),
        opens_after=_day(g["opens_after"]), level=float(g["level"]),
        ece_quantile=float(g["ece_quantile"]), boot=int(g["boot"]),
        seed=int(g["seed"]), digest=hashlib.sha256(raw).hexdigest(),
        exclude_leagues=tuple(int(x) for x in g.get("exclude_leagues", [])),
        exclude_markets=tuple((str(t), tuple(FEED[m] for m in ms))
                              for t, ms in (g.get("exclude_markets") or {}).items()),
    )  # fmt: skip


def in_window(x: Selection, g: Gate) -> bool:
    return (x.milestone == g.milestone and x.source == g.close and x.market in g.markets
            and g.window_from <= x.kickoff < g.window_to)  # fmt: skip


def population(sels: Sequence[Selection], fc: Sequence[stats.FcRow], excluded: set[int],
               dropped: frozenset[tuple[int, str]] = frozenset(),
               ) -> tuple[list[Selection], list[stats.FcRow]]:  # fmt: skip
    """The test's population: selections and forecast rows of matches not in `excluded` (the
    matches of `Gate.exclude_leagues`, resolved by the caller), less the (match, market) pairs
    in `dropped` (`Gate.exclude_markets`, resolved by the caller from each match's tier)."""
    return ([x for x in sels if x.match_id not in excluded
             and (x.match_id, x.market) not in dropped],
            [r for r in fc if r[0] not in excluded and (r[0], r[1]) not in dropped])  # fmt: skip


def progress(sels: Sequence[Selection], g: Gate, now: datetime) -> dict[str, Any]:
    """Counts only while the window is open (no figure is read)."""
    s = [x for x in sels if in_window(x, g)]
    return {"selections": len(s), "matches": len({x.match_id for x in s}),
            "open": now < g.opens_after}  # fmt: skip


def verdict(sels: Sequence[Selection], fc: Sequence[stats.FcRow], kickoffs: dict[int, datetime],
            g: Gate, now: datetime) -> dict[str, Any]:  # fmt: skip
    """The three checks on the window's settled selections, and on every forecast of the
    window's matches at the gate's milestone (`fc`: one row per match and selection;
    `kickoffs` places each match in or out of the window)."""
    if now < g.opens_after:
        raise TooEarly(f"the edge test is read after {g.opens_after:%Y-%m-%d}")
    s = [x for x in sels if in_window(x, g) and x.clv is not None and x.won is not None]
    if len(s) < 2:
        raise ValueError(f"only {len(s)} selections in the window")
    cl = np.array([x.match_id for x in s], dtype=np.int64)
    clv = np.array([x.clv for x in s], dtype=float)
    lo, hi = stats.boot_clustered(clv, cl, g.boot, g.seed, g.level)
    hm = np.array([float(bool(x.won)) - x.ours for x in s])
    hlo, hhi = stats.boot_clustered(hm, cl, g.boot, g.seed + 1, g.level)
    mids = set(cl.tolist())
    window = {m for m, k in kickoffs.items() if g.window_from <= k < g.window_to}
    checks = []
    for mk, sel in stats.CALIBRATED:
        if mk not in g.markets:
            continue
        rows = [r for r in fc if r[0] in window and r[1] == mk and r[2] == sel]
        p = np.array([r[3] for r in rows])
        hit = np.array([r[4] for r in rows], dtype=float)
        checks.append(stats.ece_check(mk, sel, p, hit, g.boot, g.seed + 2, g.ece_quantile))
    out: dict[str, Any] = {
        "gate_digest": g.digest, "read_at": now.isoformat(), "selections": len(s),
        "matches": len(mids), "window_matches": len(window),
        "clv": {"mean": float(clv.mean()), "lo": lo, "hi": hi, "pass": lo > 0},
        "calibration": [{"market": c.market, "selection": c.selection, "n": c.n,
                         "ece": c.ece, "limit": c.limit, "pass": c.passed} for c in checks],
        "hit_minus_ours": {"mean": float(hm.mean()), "lo": hlo, "hi": hhi, "pass": hhi >= 0},
    }  # fmt: skip
    out["passed"] = bool(out["clv"]["pass"] and all(c.passed for c in checks)
                         and out["hit_minus_ours"]["pass"])  # fmt: skip
    return out


def stored(store: RawStore) -> dict[str, Any] | None:
    raw = try_get(store, VERDICT_KEY)
    return None if raw is None else dict(json.loads(raw))


def read_once(store: RawStore, sels: Sequence[Selection], fc: Sequence[stats.FcRow],
              kickoffs: dict[int, datetime], g: Gate, now: datetime) -> dict[str, Any]:  # fmt: skip
    """The verdict, computed and stored on the first read after the window; afterwards the
    stored one. A different gate file is refused."""
    have = stored(store)
    if have is not None:
        if have["gate_digest"] != g.digest:
            raise AlreadyRead("the edge test was read under another gate file; not re-judged")
        return have
    v = verdict(sels, fc, kickoffs, g, now)
    store.put(VERDICT_KEY, json.dumps(v, indent=1).encode())
    return v
