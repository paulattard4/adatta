"""D125: the eight C2 top flights with Laplace draws (`adatta.model.laplace`), checked on dev
(docs/PHASE1B_TASKS.md section 11, "B's acceptance").

    python -m adatta.eval.c2_laplace dev     # local, never on a Monday; minutes

Each weekly Phase 1a refit of the dev seasons, as served (`c2_live.fit_as_of`), against the
same refit with its draws, on the warm top-flight matches. Checks:
1. route 2T: O/U 2.5 log loss and total-goals CRPS better on the point estimate, each 95% upper
   bound below +0.10%; 1X2 identical to the point fit (max difference 1e-9);
2. no league worse than 1.0% on O/U 2.5, BTTS, CRPS or 1X2 log loss;
3. D85's calibration check on over 2.5 and on BTTS;
4. a positive definite Hessian at every refit (any jitter counted and reported);
5. leakage: on 50 sampled refits, changing every score not final by the as-of leaves the draws
   unchanged.
(The point path is `harness.walk_forward`'s, which tests/test_c2_live.py checks to 1e-9.)
Metrics only go to stdout and dev.json; match rows stay local (predictions.parquet).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.eval import c2, harness, metrics
from adatta.eval import calibration as cal
from adatta.eval.goal_level import paired
from adatta.eval.selection import DEV
from adatta.model import c2_live, laplace

Arr = NDArray[np.float64]
INTERVAL = 0.95
MAX_REL_HI = 0.0010  # D59's margin m
X12_TOL = 1e-9
MAX_LEAGUE_REL = 0.010
LEAGUE_METRICS = ("OU2.5:log_loss", "BTTS:log_loss", "total:crps", "1X2:log_loss")
LEAKAGE_REFITS = 50
SCORED = ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "BTTS:log_loss", "total:crps")

Step = tuple[laplace.Laplace, pl.DataFrame, pl.DataFrame, str, list[int]]


def steps(bundle: str, leagues: list[int], df: pl.DataFrame, seasons: list[int]
          ) -> Iterator[Step]:  # fmt: skip
    """Each weekly refit of a bundle with its draws and its warm top-flight targets."""
    if set(seasons) - set(DEV):
        raise SystemExit(f"dev seasons only: {sorted(set(seasons) - set(DEV))}")
    cfg = c2_live.scoring_config()
    for season in seasons:
        for as_of, tgt, _ in harness.refit_plan(df, cfg, [season], 7):
            lap = laplace.laplace(df, leagues, cfg, as_of, bundle)
            t = df[tgt]
            warm = [min(lap.fit.n_prior(int(h)), lap.fit.n_prior(int(a))) >= cfg.min_warmup_matches
                    for h, a in t.select("home", "away").iter_rows()]  # fmt: skip
            yield lap, t.filter(pl.Series(warm)), df, bundle, leagues


def score(rows: pl.DataFrame, lap: laplace.Laplace, max_goals: int) -> list[dict[str, Any]]:
    """Per target, the point fit's and the draws' scores and probabilities."""
    out = []
    for r in rows.iter_rows(named=True):
        point, _ = lap.fit.matrix(r["home"], r["away"], r["league_id"], max_goals)
        new = lap.matrix(r["home"], r["away"], r["league_id"], max_goals)
        for model, m in (("point", point), ("laplace", new)):
            mk = metrics.markets(m)
            out.append({"match_id": r["match_id"], "league_id": r["league_id"],
                        "season": r["season"], "model": model, "hg": r["hg"], "ag": r["ag"],
                        "p_home": float(mk["1X2"][0]), "p_draw": float(mk["1X2"][1]),
                        "p_over": float(mk["OU2.5"][0]), "p_btts": float(mk["BTTS"][0]),
                        **metrics.score_markets(mk, int(r["hg"]), int(r["ag"]))})  # fmt: skip
    return out


def leaks(lap: laplace.Laplace, df: pl.DataFrame, bundle: str, leagues: list[int]) -> bool:
    """Check 5: whether the draws move when every score not final by the as-of is changed."""
    cfg = c2_live.scoring_config()
    late = pl.col("kickoff") + timedelta(hours=cfg.result_available_after_hours) > \
        lap.fit.as_of.astimezone(UTC)  # fmt: skip
    changed = df.with_columns(hg=pl.when(late).then(99).otherwise(pl.col("hg")))
    again = laplace.laplace(changed, leagues, cfg, lap.fit.as_of, bundle)
    return not np.array_equal(lap.xs, again.xs)


def judge(pred: pl.DataFrame) -> dict[str, Any]:
    """Checks 1-3 on the scored rows (one row per match and model)."""
    wide = pred.pivot(on="model", index=["match_id", "league_id", "season", "hg", "ag"],
                      values=[*SCORED, "p_home", "p_draw", "p_over", "p_btts"])  # fmt: skip
    if wide.height < 2:
        raise SystemExit(f"{wide.height} matches to judge")

    def pair(m: str, rows: pl.DataFrame = wide) -> dict[str, float]:
        return paired(rows[f"{m}_laplace"].to_numpy(), rows[f"{m}_point"].to_numpy(), INTERVAL)

    checks: list[dict[str, Any]] = []
    for m in ("OU2.5:log_loss", "total:crps"):
        p = pair(m)
        checks.append({"check": f"1 {m}", **p, "pass": p["rel"] < 0 and p["hi"] < MAX_REL_HI})
    gap = max(float((wide[f"{c}_laplace"] - wide[f"{c}_point"]).abs().max())  # type: ignore[arg-type]
              for c in ("p_home", "p_draw"))  # fmt: skip
    checks.append({"check": "1 1X2 identical", "max_diff": gap, "pass": gap <= X12_TOL})
    for lg in sorted(wide["league_id"].unique().to_list()):
        rows = wide.filter(pl.col("league_id") == lg)
        for m in LEAGUE_METRICS:
            p = pair(m, rows)
            checks.append({"check": f"2 league {lg} {m}", "n": p["n"], "rel": p["rel"],
                           "pass": p["rel"] <= MAX_LEAGUE_REL})  # fmt: skip
    hg, ag = wide["hg"].to_numpy(), wide["ag"].to_numpy()
    happened = {"over": hg + ag > 2, "btts": (hg > 0) & (ag > 0)}
    rates = {}
    for m, hit in happened.items():
        a, b = wide[f"p_{m}_laplace"].to_numpy(), wide[f"p_{m}_point"].to_numpy()
        c = cal.calibration_check(a, b, hit.astype(float))
        checks.append({"check": f"3 D85 {m}", "line": cal.line(c), "pass": c.passed})
        rates[m] = {"laplace": float(a.mean()), "point": float(b.mean()),
                    "happened": float(hit.mean())}  # fmt: skip
    reported = {m: pair(m) for m in ("BTTS:log_loss", "1X2:rps")}
    return {"n": wide.height, "checks": checks, "reported": reported, "rates": rates,
            "pass": all(bool(c["pass"]) for c in checks)}  # fmt: skip


def dev(out: Path, now: datetime | None = None, bundles: list[str] | None = None
        ) -> dict[str, Any]:  # fmt: skip
    from adatta.model import backtest as bt

    if (now or datetime.now(UTC)).weekday() == 0:
        raise SystemExit("no backtest on a Monday (the live refits run): try again tomorrow")
    cfg = c2_live.scoring_config()
    conf = c2.load_config()
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    refits: list[Step] = []
    jitters: list[float] = []
    for bundle in bundles or list(conf.bundles):
        leagues = c2.leagues_of(bundle, harness.load_config().bundles, conf)
        print(f"{bundle} {cfg.dev_seasons}", flush=True)
        for step in steps(bundle, leagues, bt._load(leagues), cfg.dev_seasons):
            lap, targets = step[0], step[1]
            jitters.append(lap.jitter)
            rows += score(targets, lap, cfg.max_goals)
            refits.append(step)
    pred = pl.DataFrame(rows)
    v = judge(pred)
    v["checks"].append({"check": "4 Hessian", "refits": len(jitters),
                        "jittered": sum(j > 0 for j in jitters),
                        "max_jitter": max(jitters, default=0.0), "pass": True})  # fmt: skip
    rng = np.random.default_rng(laplace.SEED)
    pick = rng.choice(len(refits), min(LEAKAGE_REFITS, len(refits)), replace=False)
    bad = sum(leaks(refits[i][0], refits[i][2], refits[i][3], refits[i][4]) for i in pick)
    v["checks"].append({"check": "5 leakage", "refits": len(pick), "leaks": int(bad),
                        "pass": bad == 0})  # fmt: skip
    v["pass"] = v["pass"] and bad == 0
    v["settings"] = {"scale": laplace.SCALE, "draws": laplace.DRAWS, "seed": laplace.SEED,
                     "seasons": cfg.dev_seasons}  # fmt: skip
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "dev.json").write_text(json.dumps(v, indent=1))
    return v


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.c2_laplace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="the eight's dev seasons, point fit against its draws")
    d.add_argument("--out", default="reports/c2_laplace/dev")
    d.add_argument("--bundle", action="append")
    args = ap.parse_args()
    res = dev(Path(args.out) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"), bundles=args.bundle)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
