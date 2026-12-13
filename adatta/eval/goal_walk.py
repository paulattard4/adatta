"""D123 A's dev check: the monthly goal-level walk (`adatta.model.goal_walk`) against P's
stored weekly dev run, judged once against config/goal_walk_dev.yml.

    python -m adatta.eval.goal_walk dev --fetch RUN_ID     # CI assemble, or local after it

Reads W's parts (backtest/parts/RUN_ID/) and its audit reports (goal_walk/audit/RUN_ID/),
and P's parts from the reference run. Every bundle-season must be complete: W's warm targets
equal P's, one for one. Metrics only to stdout and the verdict; the paired match rows stay
local (predictions.parquet, git-ignored).
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import calibration as cal
from adatta.eval import harness
from adatta.eval.goal_level import paired
from adatta.eval.selection import DEV, HoldoutRefused

GATE_FILE = "config/goal_walk_dev.yml"
OUT = Path("reports/goal_walk/dev")
SCORES = ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "BTTS:log_loss", "total:crps")
KEY = ("match_id", "as_of")
COL = {"OU2.5": "p_over25", "BTTS": "p_btts"}  # the parts' probability of each outcome
CONV = ("rhat", "ess_bulk", "ess_tail", "divergences")  # dg.convergence's check names


def happened(market: str, hg: np.ndarray, ag: np.ndarray) -> np.ndarray:
    return np.asarray(hg + ag > 2 if market == "OU2.5" else (hg > 0) & (ag > 0))


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["goal_walk_dev"]
    if set(gate["seasons"]) - set(DEV):
        raise HoldoutRefused(f"seasons {gate['seasons']} are not all dev seasons")
    return gate


def _parts(store: RawStore, run: str, model: str, bundle: str, season: int) -> pl.DataFrame:
    from adatta.model import backtest as bt

    got = bt.fetch_part(store, f"{run}/{model}_{bundle}_{season}.parquet")
    if not got:
        raise SystemExit(f"run {run} has no {model} part for {bundle} {season}")
    return pl.concat([pl.read_parquet(io.BytesIO(b)) for _, b in got], how="diagonal_relaxed")


def pair(w: pl.DataFrame, p: pl.DataFrame, label: str) -> pl.DataFrame:
    """W's and P's rows of one bundle-season side by side; any difference in the targets
    (a missing piece, another plan, another warm flag) stops the check."""
    if w.height != p.height or not w.select(KEY).sort(KEY).equals(p.select(KEY).sort(KEY)):
        raise SystemExit(f"{label}: W has {w.height} targets, P {p.height}, not the same rows")
    keep = [*KEY, "league_id", "season", "hg", "ag", "cold_start", "p_over25", "p_btts",
            *SCORES]  # fmt: skip
    j = w.select(keep).join(p.select(keep), on=KEY, suffix="_p")
    if not (j["cold_start"] == j["cold_start_p"]).all():
        raise SystemExit(f"{label}: W and P disagree on which targets are warm")
    return j


def refits(df: pl.DataFrame, bundle: str) -> pl.DataFrame:
    """One row per refit with its diagnostics."""
    cols = [c for c in df.columns if c.startswith("refit_")]
    return df.group_by("as_of").agg(pl.col(cols).first()).with_columns(bundle=pl.lit(bundle))


def gates_ok(r: pl.DataFrame) -> pl.Series:
    from adatta.model import diagnostics as dg

    return ((r["refit_rhat_max"] <= dg.RHAT_MAX) & (r["refit_ess_bulk_min"] >= dg.ESS_MIN)
            & (r["refit_ess_tail_min"] >= dg.ESS_MIN)
            & (r["refit_divergences"] <= dg.DIVERGENCES_MAX))  # fmt: skip


def judge(j: pl.DataFrame, gate: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks 1-5 on the warm paired rows."""
    lv, hi = gate["interval"], gate["max_rel_hi"]

    def pr(m: str, sel: pl.Series | None = None) -> dict[str, float]:
        x = j if sel is None else j.filter(sel)
        return paired(x[m].to_numpy(), x[f"{m}_p"].to_numpy(), lv)

    checks: list[dict[str, Any]] = []
    for m in ("total:crps", "OU2.5:log_loss"):
        p = pr(m)
        checks.append({"check": f"1 {m}", **p, "pass": p["rel"] < 0 and p["hi"] < hi})
    for m in ("1X2:log_loss", "1X2:rps"):
        p = pr(m)
        checks.append({"check": f"2 {m}", **p, "pass": p["hi"] < hi})
    p = pr("BTTS:log_loss")
    checks.append({"check": "3 BTTS:log_loss", **p, "pass": p["rel"] <= 0})
    for lg in sorted(j["league_id"].unique().to_list()):
        for m in gate["league_metrics"]:
            p = pr(m, j["league_id"] == lg)
            checks.append({"check": f"4 league {lg} {m}", "n": p["n"], "rel": p["rel"],
                           "pass": p["rel"] <= gate["max_league_rel"]})  # fmt: skip
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    for m in gate["calibration"]:
        col = COL[m]
        c = cal.calibration_check(j[col].to_numpy(), j[f"{col}_p"].to_numpy(),
                                  happened(m, hg, ag).astype(float))  # fmt: skip
        checks.append({"check": f"5 D85 {m}", "line": cal.line(c), "pass": c.passed})
    return checks


def inference(w_refits: pl.DataFrame, p_refits: pl.DataFrame, audits: list[dict[str, Any]],
              gate: dict[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """Check 6: the weekly refits' gates against P's, their identifiability, the audits."""
    j = w_refits.join(p_refits, on=["bundle", "as_of"], suffix="_p")
    if j.height != w_refits.height or j.height != p_refits.height:
        raise SystemExit("W's refits and P's differ")
    w_ok = float(gates_ok(w_refits).to_numpy().mean())
    p_ok = float(gates_ok(p_refits).to_numpy().mean())
    corr = w_refits["refit_ident_corr_max"].to_numpy()
    out: list[dict[str, Any]] = [
        {"check": "6 refits passing the gates", "refits": w_refits.height, "W": w_ok, "P": p_ok,
         "pass": w_ok >= p_ok - gate["gates_slack"]},
        {"check": "6 identifiability (every refit)", "max_abs_corr": float(np.abs(corr).max()),
         "refits_over": int((np.abs(corr) > gate["corr_max"]).sum()),
         "pass": bool((np.abs(corr) <= gate["corr_max"]).all())},
    ]  # fmt: skip
    want = {(b, s) for b in gate["bundles"] for s in gate["seasons"]}
    got = {(a["bundle"], a["season"]) for a in audits}
    if want != got:
        raise SystemExit(f"audits missing: {sorted(want - got)}")
    for a in sorted(audits, key=lambda a: (a["bundle"], a["season"])):
        judged = [
            c
            for c in a["checks"]  # convergence: reported only
            if c["blocking"] and c["name"] not in CONV
        ]
        failed = [c["name"] for c in judged if not c["passed"]]
        warned = [
            c["name"]
            for c in a["checks"]
            if not c["blocking"] and not c["passed"] and c["name"] not in CONV
        ]
        conv = {c["name"]: c["value"] for c in a["checks"] if c["name"] in CONV}
        sens = {c["name"]: c["value"] for c in a["checks"]
                if c["name"].startswith("prior sensitivity")}  # fmt: skip
        out.append({"check": f"6 audit {a['bundle']} {a['season']}", "as_of": a["as_of"],
                    "failed": failed, "warnings": warned, "convergence": conv,
                    "sensitivity": sens, "sigma_level": a["sigma_level"],
                    "pass": not failed})  # fmt: skip
    return out


def leakage(w_refits: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """Check 7 on refits sampled with the gate's seed (needs the database)."""
    from adatta.model import backtest as bt
    from adatta.model import goal_walk as gw

    cfg = harness.load_config()
    rows = w_refits.sort("bundle", "as_of").select("bundle", "as_of").rows()
    rng = np.random.default_rng(gate["seed"])
    pick = sorted(rng.choice(len(rows), min(gate["leakage_refits"], len(rows)), replace=False))
    frames: dict[str, pl.DataFrame] = {}
    bad = 0
    for i in pick:
        b, as_of = rows[int(i)]
        if b not in frames:
            frames[b] = bt._load(cfg.bundles[b], xg=True)
        bad += gw.leaks(frames[b], cfg.bundles[b], as_of, cfg.lookback_days,
                        cfg.result_available_after_hours)  # fmt: skip
    return {"check": "7 leakage", "refits": len(pick), "leaks": bad, "pass": bad == 0}


def dev(run: str, store: RawStore, out: Path = OUT, db: bool = True) -> dict[str, Any]:
    from adatta.model import goal_walk as gw

    gate = load_gate()
    pairs, w_ref, p_ref = [], [], []
    for b in gate["bundles"]:
        for s in gate["seasons"]:
            w = _parts(store, run, gate["model"], b, s)
            p = _parts(store, gate["reference_run"], gate["reference_model"], b, s)
            pairs.append(pair(w, p, f"{b} {s}"))
            w_ref.append(refits(w, b))
            p_ref.append(refits(p, b))
    j = pl.concat(pairs).filter(~pl.col("cold_start"))
    wr, pr_ = pl.concat(w_ref, how="diagonal_relaxed"), pl.concat(p_ref, how="diagonal_relaxed")
    audits = []
    for b in gate["bundles"]:
        for s in gate["seasons"]:
            raw = try_get(store, f"{gw.AUDIT_PREFIX}/{run}/{b}_{s}.json")
            if raw is not None:
                audits.append(json.loads(raw))
    checks = judge(j, gate) + inference(wr, pr_, audits, gate)
    if db:
        checks.append(leakage(wr, gate))
    by_season = {
        int(s): {m: paired(x[m].to_numpy(), x[f"{m}_p"].to_numpy(), gate["interval"])["rel"]
                 for m in ("OU2.5:log_loss", "total:crps", "1X2:log_loss", "BTTS:log_loss")}
        for s, x in ((k[0], g) for k, g in j.group_by("season"))
    }  # fmt: skip
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    rates = {
        m: {
            "W": float(j[c].to_numpy().mean()),
            "P": float(j[f"{c}_p"].to_numpy().mean()),
            "happened": float(happened(m, hg, ag).mean()),
        }
        for m, c in COL.items()
    }
    verdict = {"decision": "D123 A", "run": run, "reference_run": gate["reference_run"],
               "n_warm": j.height, "refits": wr.height, "rates": rates,
               "by_season": dict(sorted(by_season.items())), "checks": checks,
               "leakage_checked": db, "pass": all(bool(c["pass"]) for c in checks) and db,
               "judged_at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
    path = out / run
    path.mkdir(parents=True, exist_ok=True)
    (path / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    j.write_parquet(path / "predictions.parquet")  # local only, git-ignored
    return verdict


def lines(v: dict[str, Any]) -> list[str]:
    out = [f"# D123 A dev check, run {v['run']} against {v['reference_run']}", "",
           f"**{'PASS' if v['pass'] else 'FAIL'}**: {v['n_warm']} warm matches, "
           f"{v['refits']} refits.", "", "| check | value | pass |", "|---|---|---|"]  # fmt: skip
    for c in v["checks"]:
        if "rel" in c:
            val = f"{100 * c['rel']:+.3f}%" + (
                f" [{100 * c['lo']:+.3f}, {100 * c['hi']:+.3f}]" if "hi" in c else ""
            )
        elif "line" in c:
            val = c["line"]
        elif "W" in c:
            val = f"W {c['W']:.3f}, P {c['P']:.3f}"
        elif "max_abs_corr" in c:
            val = f"max {c['max_abs_corr']:.3f}, {c['refits_over']} over"
        elif "leaks" in c:
            val = f"{c['leaks']} of {c['refits']}"
        else:
            val = ", ".join(c.get("failed", [])) or "ok"
        out.append(f"| {c['check']} | {val} | {'yes' if c['pass'] else '**no**'} |")
    return out


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    ap = argparse.ArgumentParser(prog="python -m adatta.eval.goal_walk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="judge a goal_walk.yml run once")
    d.add_argument("--fetch", required=True, metavar="RUN_ID")
    d.add_argument("--no-db", action="store_true", help="skip check 7 (no database)")
    args = ap.parse_args()
    v = dev(args.fetch, make_store(get_settings()), db=not args.no_db)
    print("\n".join(lines(v)))


if __name__ == "__main__":
    main()
