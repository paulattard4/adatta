"""Women's club leagues (D119, D146): what the champion leagues are served from Phase 1a.

The baseline model (`adatta.model.wclub_live`), a point fit: every probability has no
interval, and only the 90-minute markets the holdouts judged. A goals market a league's holdout
withheld (D108 choice 1 (a): over 1.0% worse than the base rates) is not served for it: the
over/under lines go with OU2.5, both teams to score with BTTS. Matrices to 30 goals.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from adatta.eval import wclub
from adatta.model import c2_live
from adatta.sim import serve

LABEL = ("Baseline model (Phase 1a, results-only Dixon-Coles), passed on this league's own "
         "holdout (women's club leagues, 2026-12-19). A point forecast: no interval.")  # fmt: skip

Probs = dict[tuple[str, float | None, str], float]
VERDICTS = (
    "reports/wclub/holdout/local-wclub-20261219/verdict.json",  # D119: the 23
    "reports/wclub/holdout/local-wclub-nwsl-20261219/verdict.json",  # D146: NWSL
)
MARKET_OF = {"OU": "OU2.5:log_loss", "BTTS": "BTTS:log_loss"}  # served market -> holdout check


@cache
def withheld() -> dict[int, frozenset[str]]:
    """League -> the goals markets its holdout withheld ("OU", "BTTS"), from the verdict files
    the champions were recorded from."""
    out: dict[int, frozenset[str]] = {}
    for path in VERDICTS:
        for lg, x in json.loads(Path(path).read_text())["verdicts"].items():
            out[int(lg)] = frozenset(m for m, check in MARKET_OF.items()
                                     if not x["markets"][check]["served"])  # fmt: skip
    return out


def markets(fit: c2_live.Fit, f: serve.Fixture, max_goals: int) -> tuple[Probs, float]:
    """The 90-minute selections the league is served from its one matrix (to the bundle's
    `max_goals`, at least `max_goals`), and the matrix's tail mass."""
    goals = max(max_goals, wclub.load_config().max_goals(fit.bundle))
    m, tail = fit.matrix(f.home, f.away, f.league_id, goals)
    drop = withheld().get(f.league_id, frozenset())
    probs = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items() if k[0] not in drop}
    return probs, tail
