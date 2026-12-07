"""D75: warm starts for the live serving refits, the two-week shadow first
(docs/PHASE1B_TASKS.md "8b").

For every passing live P refit since SHADOW_FROM (`adatta.model.live`, served cold as
today), a warm twin is fitted on the same runner right after it: D68's `warm.Chain` (P's
model, priors, draws and target_accept; tune 250) started from the bundle's previous twin
when that refit is at most MAX_GAP_DAYS older and passed its gates, else cold. The twin is
never served. Per twin, stored under PREFIX (JSON, metrics only):
  - the agreement of the posteriors (`warm.agreement`: largest z_mc, sum of z_mc^2);
  - the largest difference in the 1X2 probabilities of the bundle's fixtures of the next
    7 days, projected from the cold refit and from the twin as `serve.project` does;
  - both fit times (same runner), and the twin's gates.
`assess` applies D75's acceptance over the shadow's twins: every largest z_mc at most 5
and mean z_mc^2 at most 1.5, every 1X2 difference at most MAX_P_DIFF, the twins passing the
gates at least as often as the served refits, and the median warm twin at least 25%
quicker than its cold refit (warm twins only, cold-started twins reported). A twin fitted in
a later serve run than its refit (`late`: more than LATE_AFTER after the refit was recorded,
D106) counts in every check but the speed one, where it is reported apart. On a pass,
serving switches to warm in a later change (J's refits get their own warm adapter then:
J's model is `lineup_strength`, not `team_strength`); on a fail nothing changes.

    python -m adatta.model.warm_serving twin --bundle england   # in serve.yml, after refit
    python -m adatta.model.warm_serving assess
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness
from adatta.model import warm
from adatta.sim import serve

PREFIX = "serving/warm_shadow"
SHADOW_FROM = datetime(2026, 11, 30, tzinfo=UTC)  # D75: two weeks from the first Monday
SHADOW_DAYS = 14
MAX_GAP_DAYS = 14
LATE_AFTER = timedelta(hours=24)  # D106: a twin this long after its refit ran in a later job
# D106 names these two: fitted on 2026-12-07 by code from before the `late` field, so their
# stored records don't carry it
LATE_TWINS = {("spain", datetime(2026, 12, 2, 23, 30, tzinfo=UTC)),
              ("england", datetime(2026, 12, 3, 23, 0, tzinfo=UTC))}  # fmt: skip
MAX_Z_MC, MAX_MEAN_Z2, MAX_P_DIFF, MIN_SPEEDUP = 5.0, 1.5, 0.005, 0.25


def _utc(t: datetime) -> datetime:
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def key(bundle: str, as_of: datetime, suffix: str) -> str:
    return f"{PREFIX}/{bundle}/{as_of:%Y%m%dT%H%M}{suffix}"


def live_rows(session: Session, model_name: str, bundle: str) -> list[models.ModelRun]:
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == serve.COMPONENT, MR.window == serve.WINDOW,
                         MR.model_name == model_name).order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    return [r for r in rows if r.manifest.get("bundle") == bundle and r.as_of is not None]


def todo(session: Session, store: RawStore, model_name: str, bundle: str
         ) -> list[tuple[models.ModelRun, models.ModelRun | None]]:  # fmt: skip
    """(refit, previous refit) for each passing live refit in the shadow without a twin."""
    rows = live_rows(session, model_name, bundle)
    end = SHADOW_FROM + timedelta(days=SHADOW_DAYS)
    out = []
    for i, r in enumerate(rows):
        t = _utc(r.as_of)  # type: ignore[arg-type]
        if r.status == "ok" and SHADOW_FROM <= t < end and \
                try_get(store, key(bundle, t, ".json")) is None:  # fmt: skip
            out.append((r, rows[i - 1] if i else None))
    return out


def max_p_diff(cold: dict[str, Any], hot: dict[str, Any], fd: Any, fixtures: list[Any],
               max_goals: int, walk: Any) -> float:  # fmt: skip
    if not fixtures:
        return 0.0
    a = serve.project(cold, fd, fixtures, max_goals, walk)
    b = serve.project(hot, fd, fixtures, max_goals, walk)
    return max(abs(x[k][0] - y[k][0]) for x, y in zip(a, b, strict=True)
               for k in x if k[0] == "1X2")  # fmt: skip


def twin(session: Session, store: RawStore, cfg: harness.EvalConfig, bundle: str,
         row: models.ModelRun, prev: models.ModelRun | None, df: Any, chain: Any = None,
         ) -> dict[str, Any]:  # fmt: skip
    """The warm twin of one served refit, stored with its comparison; metrics returned."""
    from adatta.model import backtest as bt
    from adatta.model import horizon as hz
    from adatta.model import team_strength as ts

    spec = bt.production_spec(cfg)
    # everything read from the rows before the commit: reading an expired attribute after it
    # would reopen a transaction that then sits idle through the fit, and Neon ends it (the
    # 2026-11-30 failures: idle-in-transaction timeout at the next query)
    as_of = _utc(row.as_of)  # type: ignore[arg-type]
    prev_as_of = _utc(prev.as_of) if prev is not None and prev.as_of is not None else None
    trace_path, run_id = row.trace_path, row.model_run_id
    recorded = _utc(row.created_at)
    fd = ts.prepare(df, cfg.bundles[bundle], as_of, cfg.lookback_days,
                    cfg.result_available_after_hours)  # fmt: skip
    session.commit()
    ch = chain or warm.Chain(spec)
    src = None
    if prev_as_of is not None and as_of - prev_as_of <= timedelta(days=MAX_GAP_DAYS):
        src = try_get(store, key(bundle, prev_as_of, warm.SUFFIX))
    ch.load(src)
    hot, diag = ch.fit(fd, spec.seed)
    store.put(key(bundle, as_of, warm.SUFFIX), ch.state_bytes())
    cold, fd_s, meta = serve.decode_refit(store.get(trace_path))  # type: ignore[arg-type]
    agree = warm.agreement(hot, cold)
    league_bundle = {lid: bundle for lid in cfg.bundles[bundle]}
    fx = [f for f in serve.upcoming(session, league_bundle, as_of)
          if f.kickoff <= as_of + timedelta(days=7)]  # fmt: skip
    walk = hz.Walk(spec.seed, spec.structure) if spec.widen else None
    out = {"bundle": bundle, "as_of": as_of.isoformat(), "model_run_id": run_id,
           "warm": diag.get("warm_weeks", -1.0) >= 0, "warm_diag": diag,
           "warm_gates_ok": warm.gates_ok(diag),
           "cold_fit_s": float(meta.get("diag", {}).get("fit_s", np.nan)),
           "warm_fit_s": float(diag["fit_s"]), **agree,
           "late": datetime.now(UTC) - recorded > LATE_AFTER,
           "mean_z_mc_sq": agree["z_mc_sq_sum"] / max(agree["n_params"], 1.0),
           "max_p_diff": max_p_diff(cold, hot, fd_s, fx, cfg.max_goals, walk),
           "fixtures": len(fx)}  # fmt: skip
    store.put(key(bundle, as_of, ".json"), json.dumps(out, default=str).encode())
    return out


def is_late(r: dict[str, Any]) -> bool:
    """D106: a twin fitted in a later serve run than its refit (marked, or named)."""
    if r.get("late", False):
        return True
    at = r.get("as_of")
    return at is not None and (r.get("bundle"), _utc(datetime.fromisoformat(at))) in LATE_TWINS


def assess(results: list[dict[str, Any]], cold_gates_ok: list[bool]) -> dict[str, Any]:
    """D75's acceptance over the shadow's twins."""
    if not results:
        return {"passed": False, "reason": "no twins"}
    hot = [r for r in results if r["warm"] and not is_late(r)]  # D106
    late = [r for r in results if is_late(r)]
    z = max(r["z_mc_max"] for r in results)
    z2 = sum(r["z_mc_sq_sum"] for r in results) / max(sum(r["n_params"] for r in results), 1)
    dp = max(r["max_p_diff"] for r in results)
    g_w = float(np.mean([r["warm_gates_ok"] for r in results]))
    g_c = float(np.mean(cold_gates_ok)) if cold_gates_ok else 1.0
    t_w = float(np.median([r["warm_fit_s"] for r in hot])) if hot else float("nan")
    t_c = float(np.median([r["cold_fit_s"] for r in hot])) if hot else float("nan")
    speed = 1.0 - t_w / t_c if hot and t_c > 0 else float("nan")
    checks = {"z_mc": z <= MAX_Z_MC, "mean_z_mc_sq": z2 <= MAX_MEAN_Z2,
              "1X2": dp <= MAX_P_DIFF, "gates": g_w >= g_c,
              "faster": bool(np.isfinite(speed)) and speed >= MIN_SPEEDUP}  # fmt: skip
    late_s = [[r["warm_fit_s"], r["cold_fit_s"]] for r in late]  # reported, not judged
    return {"twins": len(results), "warm_twins": len(hot), "late_twins": late_s,
            "max_z_mc": z, "mean_z_mc_sq": z2,
            "max_p_diff": dp, "gates": [g_w, g_c], "median_s": [t_w, t_c], "speedup": speed,
            "checks": checks, "passed": all(checks.values())}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(prog="adatta.model.warm_serving")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("twin", help="warm twins of the bundle's live refits in the shadow")
    t.add_argument("--bundle", required=True)
    sub.add_parser("assess", help="D75's acceptance over the shadow (metrics only)")
    args = ap.parse_args()
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.model import backtest as bt

    cfg = harness.load_config()
    spec = bt.production_spec(cfg)
    store = make_store(get_settings())
    with get_session() as s:
        if args.cmd == "twin":
            due = todo(s, store, spec.model_name, args.bundle)
            s.rollback()
            if not due:
                print(f"{args.bundle}: no warm twin due")
                return
            df = bt._load(cfg.bundles[args.bundle], spec.xg, spec.manager)
            chain = warm.Chain(spec)
            for row, prev in due:
                r = twin(s, store, cfg, args.bundle, row, prev, df, chain)
                print(f"{args.bundle} twin of {r['as_of'][:16]}: warm {r['warm']}, "
                      f"{r['warm_fit_s']:.0f} s vs cold {r['cold_fit_s']:.0f} s, z_mc max "
                      f"{r['z_mc_max']:.2f}, 1X2 max diff {r['max_p_diff']:.4f} over "
                      f"{r['fixtures']} fixtures, gates {r['warm_gates_ok']}")  # fmt: skip
            return
        results, cold = [], []
        end = SHADOW_FROM + timedelta(days=SHADOW_DAYS)
        for b in cfg.bundles:
            for row in live_rows(s, spec.model_name, b):
                at = _utc(row.as_of)  # type: ignore[arg-type]
                if not SHADOW_FROM <= at < end:
                    continue
                cold.append(row.status == "ok")  # every served refit of the shadow
                raw = try_get(store, key(b, at, ".json"))
                if raw is not None:
                    results.append(json.loads(raw))
    print(json.dumps(assess(results, cold), indent=1, default=str))


if __name__ == "__main__":
    main()
