"""P3-l's dev gate (docs/PHASE3_TASKS.md P3-l, D101; D85 safeguard added 2026-12-04, owner:
"Apply D85"), over the backtest's scored rows at the close milestone (kickoff - 1 h):
the challenger (the served Phase 1b model plus G8) against the reference (the served model,
rescored on the same plan).

All must hold (D18's gate, D59's non-inferiority route not used):
1. 1X2 log loss and 1X2 RPS each better, the paired 95% interval below 0;
2. no bundle league worse on 1X2 log loss by more than 1.0% (point estimate);
3. the inference gates pass in every challenger refit (R-hat <= 1.01, ESS >= 400, no
   divergences);
4. D85: each 1X2 outcome passes `calibration_check` against the reference.
Warm matches only (both sides past the warm-up threshold), on the same match grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from adatta.eval import calibration as cal
from adatta.eval import harness

SEGMENT_MAX = 0.010
METRICS = ("1X2:log_loss", "1X2:rps")


def _rel(g: pl.DataFrame, metric: str, a: str, b: str) -> dict[str, float]:
    p = harness.paired(g, metric, a, b)
    base = float(g.filter(pl.col("model") == b)[metric].mean())  # type: ignore[arg-type]
    return {"n": p["n"], "rel": p["mean_diff"] / base, "lo": p["lo"] / base,
            "hi": p["hi"] / base}  # fmt: skip


def gate(pred: pl.DataFrame, challenger: str, reference: str) -> dict[str, Any]:
    both = pred.filter(pl.col("model").is_in([challenger, reference]) & ~pl.col("cold_start"))
    mine = both.filter(pl.col("model") == challenger).sort("match_id")
    theirs = both.filter(pl.col("model") == reference).sort("match_id")
    same = set(mine["match_id"].to_list()) == set(theirs["match_id"].to_list())
    checks: list[dict[str, Any]] = []
    for m in METRICS:
        r = _rel(both, m, challenger, reference)
        checks.append({"check": f"1 {m}", **r, "pass": r["hi"] < 0})
    for (lg,), g in both.sort("league_id").group_by(["league_id"], maintain_order=True):
        r = _rel(g, "1X2:log_loss", challenger, reference)
        checks.append({"check": f"2 league {lg} 1X2:log_loss", "rel": r["rel"], "n": r["n"],
                       "pass": r["rel"] <= SEGMENT_MAX})  # fmt: skip
    refits = pred.filter(pl.col("model") == challenger).unique(["bundle", "as_of"])
    bad = int(((refits["refit_rhat_max"] > 1.01) | (refits["refit_ess_bulk_min"] < 400)
               | (refits["refit_divergences"] > 0)).sum())  # fmt: skip
    checks.append({"check": "3 refits failing the inference gates", "value": bad,
                   "refits": refits.height, "pass": bad == 0})  # fmt: skip
    j = mine.select("match_id", "hg", "ag", "p_home", "p_draw", "p_away").join(
        theirs.select("match_id", r_home="p_home", r_draw="p_draw", r_away="p_away"),
        on="match_id")  # fmt: skip
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    outcome = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)
    p = j.select("p_home", "p_draw", "p_away").to_numpy()
    q = j.select("r_home", "r_draw", "r_away").to_numpy()
    for name, c in cal.check_1x2(p, q, outcome).items():
        checks.append({"check": f"4 calibration (D85) {name}", "value": c.slope,
                       "lo": c.slope_lo, "hi": c.slope_hi, "bias": c.bias,
                       "ece": c.ece, "ece_reference": c.ece_comparator,
                       "pass": c.spread_ok and c.level_ok})  # fmt: skip
    return {"challenger": challenger, "reference": reference, "same_grid": same,
            "warm_matches": mine.height, "checks": checks,
            "passed": same and all(c["pass"] for c in checks)}  # fmt: skip


def markdown(v: dict[str, Any]) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:+.2f}%"

    lines = [f"# P3-l lineup cohesion — dev gate ({v['challenger']} vs {v['reference']})", "",
             f"**Verdict: {'pass' if v['passed'] else 'fail'}** · warm matches "
             f"{v['warm_matches']} · same grid {v['same_grid']}", ""]  # fmt: skip
    for c in v["checks"]:
        if "rel" in c and "lo" in c:
            s = f"{pct(c['rel'])} [{pct(c['lo'])}, {pct(c['hi'])}]"
        elif "rel" in c:
            s = pct(c["rel"])
        elif "bias" in c:
            s = (
                f"slope {c['value']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}], bias {c['bias']:+.4f}, "
                f"ECE {c['ece']:.4f} (ref {c['ece_reference']:.4f})"
            )
        else:
            s = f"{c['value']} of {c.get('refits', '?')}"
        lines.append(f"- {c['check']}: {s} ({'pass' if c['pass'] else 'FAIL'})")
    return "\n".join(lines)


def load_runs(store: Any, runs: list[tuple[list[str], str]], bundles: list[str],
              seasons: list[int]) -> pl.DataFrame:  # fmt: skip
    """The scored rows of each (run ids, model name) for every bundle x season, from the
    backtest's stored parts: the first run holding a part is read (the reference's later
    runs fill parts its first could not read from the cache). A missing part is an error."""
    import io

    from adatta.model import backtest as bt

    frames = []
    for ids, model in runs:
        for b in bundles:
            for s in seasons:
                got = next((g for run in ids
                            if (g := bt.fetch_part(store, f"{run}/{model}_{b}_{s}.parquet"))),
                           None)  # fmt: skip
                if not got:
                    raise SystemExit(f"missing part {model}_{b}_{s} in runs {ids}")
                frames += [pl.read_parquet(io.BytesIO(d)) for _, d in got]
    return pl.concat(frames, how="diagonal_relaxed")


def main(argv: list[str] | None = None) -> None:
    import argparse

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    p = argparse.ArgumentParser(prog="python -m adatta.eval.cohesion")
    p.add_argument("--challenger", required=True, help="RUN_ID/MODEL of the G8 run")
    p.add_argument(
        "--reference",
        required=True,
        help="RUN_ID[,RUN_ID...]/MODEL of the served model run(s), first first",
    )
    p.add_argument("--bundles", default="england,spain,italy,germany,france")
    p.add_argument("--seasons", default="2019,2020,2021,2022,2023")
    a = p.parse_args(argv)
    seasons = [int(x) for x in a.seasons.split(",")]
    if any(s not in harness.load_config().dev_seasons for s in seasons):
        raise SystemExit("dev seasons only")
    c_run, c_model = a.challenger.split("/", 1)
    r_run, r_model = a.reference.split("/", 1)
    store = make_store(get_settings())
    runs = [([c_run], c_model), (r_run.split(","), r_model)]
    pred = load_runs(store, runs, a.bundles.split(","), seasons)
    print(markdown(gate(pred, c_model, r_model)))


if __name__ == "__main__":
    main()
