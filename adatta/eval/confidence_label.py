"""D156: a headline confidence label, backtested before it is shown (docs/PHASE4_TASKS.md P4-g;
spec §13.2; gate config/confidence_label_gate.yml; register O51).

    python -m adatta.eval.confidence_label dev     # once; reads stored dev predictions only

The label is the weakest of the components a past forecast can be rebuilt with (history,
capability, freshness), each by the dashboard checklist's own rule as of the forecast's refit,
and it names the components that set it. The check asks, per scope (the five bundles' model,
the Phase 1a leagues), whether Standard forecasts are trustworthy and whether the label orders
the excess log loss (observed minus the forecast's own expectation). No refits, no odds; dev
seasons only; metrics only to stdout.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
import yaml

from adatta.eval import playoffs_look as pl_look
from adatta.eval.phase2 import ece
from adatta.eval.selection import DEV, HoldoutRefused

GATE_FILE = "config/confidence_label_gate.yml"
VERDICT = "confidence_label/dev.json"  # the dev verdict in the store (metrics only)
LEVELS = ("Standard", "Reduced", "Limited")
STATUS_LEVEL = {"ok": 0, "limited": 1, "stale": 2, "missing": 2}
COMPONENTS = ("history", "capability", "freshness")
WARMUP = 10  # the harness's min_warmup_matches, the checklist's data-sufficiency threshold
EPS = 1e-15


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["confidence_label_gate"]
    if set(gate["seasons"]) - set(DEV):
        raise HoldoutRefused(f"seasons {gate['seasons']} are not all dev seasons")
    return gate


# ----------------------------------------------------------------------------- the label


def label(statuses: dict[str, str]) -> tuple[str, list[str]]:
    """(level, the components that set it): the weakest status, by STATUS_LEVEL."""
    lv = {k: STATUS_LEVEL[s] for k, s in statuses.items()}
    worst = max(lv.values(), default=0)
    return LEVELS[worst], sorted(k for k, v in lv.items() if worst and v == worst)


def statuses(df: pl.DataFrame, stale_days: float, warmup: int = WARMUP) -> pl.DataFrame:
    """Each forecast's component statuses, as of its refit: history from the sides' training
    matches, capability from the league's xG matches in the window where the model uses xG
    (`n_xg_league`; absent for Phase 1a), freshness from the kickoff's distance to the refit."""
    thin = pl.min_horizontal("n_prior_home", "n_prior_away") < warmup
    age = (pl.col("kickoff") - pl.col("as_of")).dt.total_seconds() / 86400
    cap = (pl.when(pl.col("n_xg_league") == 0).then(pl.lit("limited")).otherwise(pl.lit("ok"))
           if "n_xg_league" in df.columns else pl.lit("ok"))  # fmt: skip
    return df.with_columns(
        history=pl.when(thin).then(pl.lit("limited")).otherwise(pl.lit("ok")),
        capability=cap,
        freshness=pl.when(age > stale_days).then(pl.lit("stale")).otherwise(pl.lit("ok")),
    )


def labelled(df: pl.DataFrame, stale_days: float) -> pl.DataFrame:
    s = statuses(df, stale_days)
    lv = pl.max_horizontal(*[pl.col(c).replace_strict(STATUS_LEVEL, return_dtype=pl.Int64)
                             for c in COMPONENTS])  # fmt: skip
    return s.with_columns(level=lv)


# ----------------------------------------------------------------------------- the check


def excess(df: pl.DataFrame) -> np.ndarray:
    """Observed 1X2 log loss minus the forecast's own expected log loss (its entropy)."""
    p, y = pl_look.probs(df), pl_look.outcome(df)
    p = np.clip(p, EPS, 1.0)
    observed = -np.log(p[np.arange(len(y)), y])
    expected = -(p * np.log(p)).sum(axis=1)
    return np.asarray(observed - expected)


def clustered(x: np.ndarray, day: np.ndarray, level: float) -> dict[str, float]:
    """Mean of x with its interval, clustered by kickoff date."""
    n, m = len(x), float(x.mean())
    _, inv = np.unique(day, return_inverse=True)
    sums = np.bincount(inv, weights=x - m)
    se = float(np.sqrt((sums**2).sum()) / n)
    z = NormalDist().inv_cdf(0.5 + level / 2)
    return {"n": n, "mean": m, "se": se, "lo": m - z * se, "hi": m + z * se}


def gap(x: np.ndarray, weak: np.ndarray, std: np.ndarray, day: np.ndarray, level: float
        ) -> dict[str, float]:  # fmt: skip
    """mean(x | weak) - mean(x | std), its interval clustered by kickoff date: both levels'
    matches of one date move together, so their covariance is kept, not assumed zero."""
    mw, ms = float(x[weak].mean()), float(x[std].mean())
    infl = np.where(weak, (x - mw) / weak.sum(), 0.0) - np.where(std, (x - ms) / std.sum(), 0.0)
    _, inv = np.unique(day, return_inverse=True)
    se = float(np.sqrt((np.bincount(inv, weights=infl) ** 2).sum()))
    z, d = NormalDist().inv_cdf(0.5 + level / 2), mw - ms
    return {"diff": d, "se": se, "lo": d - z * se, "hi": d + z * se}


def calibration(df: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    p, y = pl_look.probs(df), pl_look.outcome(df)
    lim = pl_look.floors(p, gate["floor_quantile"], gate["n_sims"], pl_look.SEED,
                         gate["ece_bins"])  # fmt: skip
    out: dict[str, Any] = {}
    for k, name in enumerate(pl_look.OUTCOMES):
        e = ece(p[:, k], (y == k).astype(float), gate["ece_bins"])
        out[name] = {"ece": e, "floor": lim[k], "pass": bool(e <= lim[k])}
    out["pass"] = all(out[n]["pass"] for n in pl_look.OUTCOMES)
    return out


def judge(df: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """Checks 1-3 for one scope's labelled forecasts."""
    lev = labelled(df, gate["stale_days"])
    x, day = excess(lev), lev["kickoff"].dt.date().to_numpy()
    level = lev["level"].to_numpy()
    share = {LEVELS[i]: float((level == i).mean()) for i in range(3)}
    used = [i for i in range(3) if share[LEVELS[i]] >= gate["min_share"]]
    by = {LEVELS[i]: clustered(x[level == i], day[level == i], gate["interval"])
          for i in range(3) if (level == i).sum() > 1}  # fmt: skip
    checks: list[dict[str, Any]] = []
    std = level == 0
    cal = calibration(lev.filter(pl.Series(std)), gate) if std.sum() > 1 else {"pass": False}
    s = by.get("Standard")
    checks.append({"check": "1 Standard calibrated", **cal, "pass": bool(cal["pass"])})
    checks.append({"check": "1 Standard excess reaches 0", **(s or {}),
                   "pass": bool(s and s["lo"] <= 0 <= s["hi"])})  # fmt: skip
    means = [by[LEVELS[i]]["mean"] for i in used if LEVELS[i] in by]
    ordered = all(a <= b for a, b in zip(means, means[1:], strict=False))
    weakest = max(used) if used else 0
    if weakest > 0 and s:
        g = gap(x, level == weakest, std, day, gate["interval"])
        diff, credible = {"vs": LEVELS[weakest], **g}, g["lo"] > 0
    else:
        diff, credible = {"vs": None}, False
    checks.append({"check": "2 the order holds", "ordered": ordered, **diff,
                   "pass": bool(ordered and credible)})  # fmt: skip
    checks.append({"check": "3 levels in use", "share": share,
                   "dropped": [LEVELS[i] for i in range(3) if i not in used],
                   "pass": len(used) >= 2})  # fmt: skip
    why = {c: lev.filter(pl.col(c) != "ok").height for c in COMPONENTS}
    return {
        "n": lev.height,
        "levels": by,
        "not ok": why,
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }


# ----------------------------------------------------------------------------- the data


COLS = ("match_id", "league_id", "season", "kickoff", "as_of", "hg", "ag", "n_prior_home",
        "n_prior_away", "p_home", "p_draw", "p_away")  # fmt: skip


def five_rows(store: Any, gate: dict[str, Any]) -> pl.DataFrame:
    """The five bundles' production dev run, every bundle-season part (with n_xg_league)."""
    from adatta.eval import harness
    from adatta.model import backtest as bt

    src, spec = gate["sources"]["five"], bt.production_spec(harness.load_config())
    out = []
    for b in src["bundles"]:
        for season in gate["seasons"]:
            got = bt.fetch_part(store, f"{src['run']}/{spec.model_name}_{b}_{season}.parquet")
            if not got:
                raise SystemExit(f"run {src['run']} has no part for {b} {season}")
            out += [pl.read_parquet(io.BytesIO(x)).select(*COLS, "n_xg_league") for _, x in got]
    return dev_only(pl.concat(out, how="vertical_relaxed"), gate)


def phase1a_rows(gate: dict[str, Any]) -> pl.DataFrame:
    """The Phase 1a leagues' dev-bar runs, Phase 1a's own rows (no n_xg_league: results only)."""
    out = [pl.read_parquet(p).filter(pl.col("model") == gate["model"]).select(*COLS)
           for p in gate["sources"]["phase1a"].values()]  # fmt: skip
    return dev_only(pl.concat(out, how="vertical_relaxed"), gate)


def dev_only(df: pl.DataFrame, gate: dict[str, Any]) -> pl.DataFrame:
    if set(df["season"].unique().to_list()) - set(DEV):
        raise HoldoutRefused("a source holds a season outside dev")
    return df.filter(pl.col("season").is_in(gate["seasons"]))


def dev(store: Any, gate: dict[str, Any]) -> dict[str, Any]:
    return {"five": judge(five_rows(store, gate), gate), "phase1a": judge(phase1a_rows(gate), gate)}


def lines(res: dict[str, Any]) -> list[str]:
    out = []
    for scope, v in res.items():
        lv = ", ".join(f"{k} {x['n']} ({x['mean']:+.4f})" for k, x in v["levels"].items())
        failed = [c["check"] for c in v["checks"] if not c["pass"]]
        out.append(f"{scope}: {'PASS' if v['pass'] else 'FAIL'}; {lv}"
                   + (f"; failed: {', '.join(failed)}" if failed else ""))  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="the dev check, once (stored predictions only)")
    d.add_argument("--out", default="reports/confidence_label/dev")
    args = ap.parse_args(argv)
    store, gate = make_store(get_settings()), load_gate()
    if try_get(store, VERDICT) is not None:
        raise SystemExit("the dev check is read once, and it has been")
    res = {"decision": "D156", "at": datetime.now(UTC).isoformat(), **dev(store, gate)}
    store.put(VERDICT, json.dumps(res, default=str).encode())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n".join(lines({k: v for k, v in res.items() if k in ("five", "phase1a")})))


if __name__ == "__main__":
    main()
