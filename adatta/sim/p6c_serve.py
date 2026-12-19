"""Phase 6 wave C (D120): what the champion tiers are served from Phase 1a.

The baseline model (`adatta.model.p6c_live`), a point fit: every probability has no interval,
and only the 90-minute markets the holdout judged. A goals market a tier's holdout withheld
(D108 choice 1 (a): over 1.0% worse than the base rates) is not served for any of its groups:
the over/under lines go with OU2.5, both teams to score with BTTS. Matrices to 20 goals.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from adatta.eval import p6c
from adatta.model import c2_live
from adatta.sim import serve

LABEL = ("Baseline model (Phase 1a, results-only Dixon-Coles), passed on its tier's own "
         "holdout (Phase 6 wave C, 2026-12-19). A point forecast: no interval.")  # fmt: skip

Probs = dict[tuple[str, float | None, str], float]
VERDICT = "reports/p6c/holdout/local-p6c-20261219/verdict.json"
MARKET_OF = {"OU": "OU2.5:log_loss", "BTTS": "BTTS:log_loss"}  # served market -> holdout check


@cache
def withheld() -> dict[int, frozenset[str]]:
    """League (every group of a tier) -> the goals markets its tier's holdout withheld ("OU",
    "BTTS"), from the verdict file the champions were recorded from."""
    conf = p6c.load_config()
    out: dict[int, frozenset[str]] = {}
    for tier, x in json.loads(Path(VERDICT).read_text())["verdicts"].items():
        drop = frozenset(m for m, check in MARKET_OF.items() if not x["markets"][check]["served"])
        bundle = next(b for b in conf.bundles if conf.targets_of(b)[0] == int(tier))
        out |= {lg: drop for lg in conf.targets_of(bundle)}
    return out


def markets(fit: c2_live.Fit, f: serve.Fixture, max_goals: int) -> tuple[Probs, float]:
    """The 90-minute selections the league is served from its one matrix (to the bundle's
    `max_goals`, at least `max_goals`), and the matrix's tail mass."""
    goals = max(max_goals, p6c.load_config().max_goals(fit.bundle))
    m, tail = fit.matrix(f.home, f.away, f.league_id, goals)
    drop = withheld().get(f.league_id, frozenset())
    probs = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items() if k[0] not in drop}
    return probs, tail
