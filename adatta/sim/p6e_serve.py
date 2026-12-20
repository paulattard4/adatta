"""Phase 6 wave D, second half (D120): what the champion tiers are served from Phase 1a.

The baseline model (`adatta.model.p6e_live`), a point fit: every probability has no interval,
and only the 90-minute markets the holdout judged. A goals market a tier's holdout withheld
(D108 choice 1 (a): over 1.0% worse than the base rates) is not served: the over/under lines go
with OU2.5, both teams to score with BTTS. Matrices to 20 goals.

The ten tiers the holdout rejected (Japan, the A-League, South Korea, Thailand, Qatar, India,
Vietnam, Montenegro, Lebanon, Ghana) are retested live on the same model (D108 choice 2 (a)).
Their forecasts are a shadow (`shadow`): stored once per Monday refit under SHADOW_PREFIX, never
projected, shown or served, and judged once after the window (gate
`config/p6e_retest_gate.yml`, written 2026-12-20 before any shadow forecast).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness, p6e
from adatta.model import c2_live
from adatta.sim import p6a_serve, serve

LABEL = ("Baseline model (Phase 1a, results-only Dixon-Coles), passed on its tier's own "
         "holdout (Phase 6 wave D, 2026-12-20). A point forecast: no interval.")  # fmt: skip

Probs = dict[tuple[str, float | None, str], float]
VERDICT = "reports/p6e/holdout/local-p6e-20261220/verdict.json"
MARKET_OF = {"OU": "OU2.5:log_loss", "BTTS": "BTTS:log_loss"}  # served market -> holdout check


@cache
def withheld() -> dict[int, frozenset[str]]:
    """League (every id of a tier) -> the goals markets its tier's holdout withheld ("OU",
    "BTTS"), from the verdict file the champions were recorded from."""
    conf = p6e.load_config()
    out: dict[int, frozenset[str]] = {}
    for tier, x in json.loads(Path(VERDICT).read_text())["verdicts"].items():
        drop = frozenset(m for m, check in MARKET_OF.items() if not x["markets"][check]["served"])
        bundle = next(b for b in conf.bundles if conf.targets_of(b)[0] == int(tier))
        out |= {lg: drop for lg in conf.targets_of(bundle)}
    return out


def markets(fit: c2_live.Fit, f: serve.Fixture, max_goals: int) -> tuple[Probs, float]:
    """The 90-minute selections the league is served from its one matrix (to the bundle's
    `max_goals`, at least `max_goals`), and the matrix's tail mass."""
    goals = max(max_goals, p6e.load_config().max_goals(fit.bundle))
    m, tail = fit.matrix(f.home, f.away, f.league_id, goals)
    drop = withheld().get(f.league_id, frozenset())
    probs = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items() if k[0] not in drop}
    return probs, tail


# --------------------------------------------------------------------------- the retest

SHADOW_PREFIX = "serving/p6e_shadow"  # never read by the API or the dashboard
RETEST_FILE = "config/p6e_retest_gate.yml"


def retest_gate(path: str = RETEST_FILE) -> dict[str, Any]:
    """The retest's gate, written before the first shadow forecast."""
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["p6e_retest"]
    return gate


def shadow_key(bundle: str, as_of: datetime) -> str:
    return f"{SHADOW_PREFIX}/{bundle}/{harness.stamp(as_of)}.json"


def retest_leagues(conf: Any, bundle: str, gate: dict[str, Any]) -> list[int]:
    return [lg for lg in conf.targets_of(bundle) if lg in gate["leagues"]]


def shadow(session: Session, store: RawStore, conf: p6e.P6eConfig, bundle: str,
           run: models.ModelRun, df: Any, now: datetime | None = None) -> int | None:  # fmt: skip
    """Store, once per bundle and Monday, the shadow forecasts of the bundle's retested
    leagues from a passing refit (wave A's `shadow_forecasts`). None when nothing is due; else
    the number of forecasts stored."""
    from adatta.model import p6e_live
    from adatta.sim import c2_serve

    gate = retest_gate()
    leagues = retest_leagues(conf, bundle, gate)
    if not leagues or run.status != "ok" or run.as_of is None:
        return None
    as_of = serve._utc(run.as_of)
    start, end = (datetime.fromisoformat(gate[k].replace("Z", "+00:00")) for k in ("start", "end"))
    k = shadow_key(bundle, as_of)
    if not start <= as_of < end or try_get(store, k) is not None:
        return None
    now = now or datetime.now(UTC)
    fit = c2_live.load(store, run)
    fixtures, problems = c2_serve.upcoming(session, leagues, as_of, conf)
    for p in problems:
        print(f"p6e shadow {bundle}: {p}")
    cfg = p6e_live.scoring_config(bundle, conf)
    rows = p6a_serve.shadow_forecasts(fit, fixtures, df, cfg, leagues, now)
    payload = {"decision": gate["decision"], "bundle": bundle, "as_of": as_of.isoformat(),
               "written_at": now.isoformat(), "model_run_id": run.model_run_id,
               "config_hash": run.config_hash, "leagues": leagues, "forecasts": rows}  # fmt: skip
    store.put(k, json.dumps(payload).encode())
    return len(rows)
