"""Phase 6 wave D, second half: the one reading of the live retest (D120, as D108 choice 2 (a); gate
`config/p6e_retest_gate.yml`, written 2026-12-19 before the first shadow forecast).

The ten tiers the holdout rejected (Japan, the A-League, South Korea, Thailand, Qatar,
India, Vietnam, Montenegro, Lebanon, Ghana) are forecast each Monday by
the same model and stored once under `serving/p6e_shadow/` (`adatta.sim.p6e_serve.shadow`),
never served. This module reads them:

- `status`: counts only (files and forecasts stored, matches played after their forecast,
  warm ones), per tier. No score. Safe at any time.
- `read`: after the window's end only. Claims the `p6e_retest` opening (refused if another
  run made it), scores the latest forecast stored before each kickoff (wave A's
  `retest_rows`, unchanged) and judges each tier alone on its warm
  matches with the holdout's checks (`p6b.league_verdict`): 1X2 log loss and RPS intervals
  below 0, D85 calibration, and the goals markets market by market. A tier with no scored
  match fails.

Judged with wave B's `p6b.league_verdict` and scored with wave A's `p6a.retest_rows`, both
unchanged (each is in a men's live fit key). A new module, outside the second half's fit key
(`p6e_live.config_hash`), so reading code never moves it. The shadow writer and `p6e_live`
come with the serving step; until then no shadow file exists.

    python -m adatta.eval.p6e_retest status
    python -m adatta.eval.p6e_retest read --run-id <id>    # once, after 2028-07-01
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from adatta.eval import harness, p6a, p6b, p6e
from adatta.sim import p6e_serve

MODEL_NAME = p6e.MODEL_NAME  # the opening's claim names the holdout's model
OUT = "reports/p6e/retest"


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def tiers(gate: dict[str, Any]) -> dict[int, list[int]]:
    """Tier -> its groups, from the gate."""
    return {int(t): [int(g) for g in gs] for t, gs in gate["tiers"].items()}


def bundles(gate: dict[str, Any], conf: p6e.P6eConfig) -> list[str]:
    """The wave D bundles with a retested tier."""
    return [b for b in conf.bundles if p6e_serve.retest_leagues(conf, b, gate)]


def payloads(gate: dict[str, Any], conf: p6e.P6eConfig, store: Any,
             until: datetime) -> list[dict[str, Any]]:  # fmt: skip
    """Every stored shadow file of the window up to `until`: each retested bundle, each
    Monday from the gate's start."""
    from adatta.adapters.storage import try_get

    out = []
    names = bundles(gate, conf)
    t = harness.week_start(_t(gate["start"]))
    while t < min(_t(gate["end"]), until):
        for b in names:
            raw = try_get(store, p6e_serve.shadow_key(b, t))
            if raw is not None:
                out.append(json.loads(raw))
        t += timedelta(days=7)
    return out


def results(gate: dict[str, Any], conf: p6e.P6eConfig) -> pl.DataFrame:
    """Played matches with a known 90-minute score (match_id, kickoff, hg, ag) of the retested
    bundles, as the holdout loaded them."""
    from adatta.db.session import get_session

    lag = harness.load_config().result_available_after_hours
    frames = []
    with get_session() as s:
        for b in bundles(gate, conf):
            df, _ = p6e.load_matches(s, conf.bundles[b], lag, conf)
            frames.append(df.select("match_id", "kickoff", "hg", "ag"))
        s.rollback()
    return pl.concat(frames)


def counts(pay: list[dict[str, Any]], rows: pl.DataFrame, gate: dict[str, Any],
           ) -> dict[str, Any]:  # fmt: skip
    """Counts only, per tier: forecasts stored, matches played after their forecast, warm."""
    per: dict[str, dict[str, int]] = {}
    one = rows.filter(pl.col("model") == gate["model"]) if rows.height else rows
    for tier, groups in tiers(gate).items():
        stored = sum(1 for p in pay for f in p["forecasts"] if int(f["league_id"]) in groups)
        mine = one.filter(pl.col("league_id").is_in(groups)) if one.height else one
        warm = mine.filter(~pl.col("cold_start")).height if mine.height else 0
        per[str(tier)] = {"forecasts_stored": stored, "played": mine.height, "warm": warm}
    return {"files": len(pay), "end": gate["end"], "tiers": per}


def judge(rows: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """Each retested tier alone, its groups together, on its warm matches, by the holdout's
    checks. Markets served on a pass are those `league_verdict` marks served; on a fail,
    none."""
    warm = rows.filter(~pl.col("cold_start")) if rows.height else rows
    verdicts: dict[int, dict[str, Any]] = {}
    for lg, groups in tiers(gate).items():
        g = warm.filter(pl.col("league_id").is_in(groups)) if warm.height else warm
        if g.height == 0:
            verdicts[lg] = {"n": 0, "checks": [{"check": "no scored match", "pass": False}],
                            "markets": {}, "markets_served": [], "pass": False}  # fmt: skip
            continue
        v = p6b.league_verdict(g, gate)
        v["markets_served"] = ([m for m, x in v["markets"].items() if x["served"]]
                               if v["pass"] else [])  # fmt: skip
        verdicts[lg] = v
    return {"decision": gate["decision"], "verdicts": verdicts,
            "passed": sorted(k for k, v in verdicts.items() if v["pass"]),
            "rejected": sorted(k for k, v in verdicts.items() if not v["pass"])}  # fmt: skip


def status(now: datetime | None = None, store: Any = None,
           played: pl.DataFrame | None = None) -> dict[str, Any]:  # fmt: skip
    """Counts only (no score), safe at any time."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    now = now or datetime.now(UTC)
    gate, conf = p6e_serve.retest_gate(), p6e.load_config()
    store = store if store is not None else make_store(get_settings())
    pay = payloads(gate, conf, store, now)
    played = played if played is not None else results(gate, conf)
    return counts(pay, p6a.retest_rows(pay, played, gate), gate)


def read(run_id: str, out: Path, now: datetime | None = None, store: Any = None,
         played: pl.DataFrame | None = None) -> dict[str, Any]:  # fmt: skip
    """The one reading, after the window's end: claims the `p6e_retest` opening, then judges.
    Writes verdict.json (metrics only) and predictions.parquet (match level: local only)."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    now = now or datetime.now(UTC)
    gate, conf = p6e_serve.retest_gate(), p6e.load_config()
    if now < _t(gate["end"]):
        raise SystemExit(f"D120's retest runs to {gate['end']}: read once, after it ends")
    store = store if store is not None else make_store(get_settings())
    ho.claim(store, run_id, MODEL_NAME, _git_sha(), opening=gate["opening"])
    pay = payloads(gate, conf, store, now)
    played = played if played is not None else results(gate, conf)
    rows = p6a.retest_rows(pay, played, gate)
    res = {"run_id": run_id, **judge(rows, gate), "counts": counts(pay, rows, gate)}
    out.mkdir(parents=True, exist_ok=True)
    if rows.height:
        rows.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "verdict.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.p6e_retest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="counts stored and played so far (no scores)")
    rd = sub.add_parser("read", help="the one reading of the retest (after its end)")
    rd.add_argument("--run-id", required=True)
    rd.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if args.cmd == "status":
        print(json.dumps(status(), indent=1))
        return
    res = read(args.run_id, Path(args.out) / args.run_id)
    print(f"passed {res['passed']}; rejected {res['rejected']}")


if __name__ == "__main__":
    main()
