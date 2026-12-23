"""Second divisions (D152): what the champion divisions are served from Phase 1a.

The baseline model (`adatta.model.tier2_live`), a point fit fitted with the country's top flight:
every probability has no interval, and only the 90-minute markets the holdout judged. A goals
market a division's holdout withheld (over 1.0% worse than its base rates) is not served for any
of its groups: the over/under lines go with OU2.5, both teams to score with BTTS. Matrices to 30
goals (`config/tier2_gate.yml`).

Captured for fixtures and results only (D152 (2)(a)): no odds, so no edge or bet is ever shown
for these matches; no lineups or injuries on their pages.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from adatta.model import c2_live
from adatta.sim import serve

LABEL = ("Baseline model (Phase 1a, results-only Dixon-Coles), fitted with its country's top "
         "flight and passed on its own holdout (second divisions, D152, 2026-12-23). A point "
         "forecast: no interval.")  # fmt: skip

Probs = dict[tuple[str, float | None, str], float]
MARKET_OF = {"OU": "OU2.5:log_loss", "BTTS": "BTTS:log_loss"}  # served market -> holdout check


@cache
def withheld() -> dict[int, frozenset[str]]:
    """League (every group of a division) -> the goals markets its division's holdout withheld
    ("OU", "BTTS")."""
    from adatta.model import tier2_live

    groups = {d.id: d.second for d in tier2_live.load_config().division_of.values()}
    out: dict[int, frozenset[str]] = {}
    for lg, x in json.loads(Path(tier2_live.VERDICT).read_text())["verdicts"].items():
        drop = frozenset(m for m, check in MARKET_OF.items() if not x["markets"][check]["served"])
        out |= {g: drop for g in groups.get(int(lg), (int(lg),))}
    return out


def markets(fit: c2_live.Fit, f: serve.Fixture, max_goals: int) -> tuple[Probs, float]:
    """The 90-minute selections the division is served from its one matrix (to 30 goals, at
    least `max_goals`), and the matrix's tail mass."""
    from adatta.model import tier2_live

    goals = max(max_goals, tier2_live.load_config().max_goals(fit.bundle))
    m, tail = fit.matrix(f.home, f.away, f.league_id, goals)
    drop = withheld().get(f.league_id, frozenset())
    probs = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items() if k[0] not in drop}
    return probs, tail
