"""D109: leagues that share stadiums, fitted with no home advantage, tested on Malta
(docs/BEYOND_LEAGUES_PLAN.md "Leagues that share stadiums"; gate config/p6m_gate.yml).

The challenger Z is Phase 1a with the home term fixed at 0 in the leagues named
(`without_home`), nothing else changed. It is a separate fit: `dixon_coles.py`, `p6a.py` and
`p6a_live.py` are part of live fit keys in use by D105's window, so they are not edited.

    python -m adatta.eval.shared_grounds dev                  # (b): dev 2019-2023, go or stop
    python -m adatta.eval.shared_grounds read --run-id <id>   # (c)-(f): once, after the end
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
import yaml
from scipy.optimize import minimize
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.eval import calibration as cal
from adatta.eval import harness, p6a
from adatta.model import dixon_coles as dc

GATE_FILE = "config/p6m_gate.yml"
Z, PHASE1A, BASE = "no_home", "dixon_coles", "base_rate"
MIN_HOME = 2  # listed home matches in a season that make a ground one of a side's own


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["p6m_gate"]
    return gate


# --------------------------------------------------------------------------- the challenger


def without_home(zero: Sequence[int], **options: float) -> harness.Fitter:
    """`dixon_coles.fit` with home_league fixed at 0 for the league indices in `zero`. The
    optimiser stops where Phase 1a's does unless `options` say otherwise (tests)."""

    def fit(d: dc.MatchData, init: dc.Arr | None = None) -> tuple[dc.Params, dc.Arr]:
        s = dc._layout(d.n_teams, d.n_leagues, d.shifts)
        n = s["rho"].stop
        x0 = dc._initial(d) if init is None or init.shape[0] != n else init.copy()
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * n
        bounds[s["rho"].start] = (-dc.RHO_BOUND, dc.RHO_BOUND)
        for lg in zero:
            x0[s["home_league"].start + lg] = 0.0
            bounds[s["home_league"].start + lg] = (0.0, 0.0)
        opts: Any = {"maxiter": 2000, "gtol": 1e-6, **options}
        res = minimize(dc.neg_loglik, x0, args=(d,), jac=True, method="L-BFGS-B", bounds=bounds,
                       options=opts)  # fmt: skip
        if not res.success and "ABNORMAL" not in str(res.message):
            raise RuntimeError(f"Dixon-Coles fit failed: {res.message}")
        return dc.unpack(res.x, d.n_teams, d.n_leagues, d.shifts), res.x

    return fit


def predictions(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig,
                seasons: list[int], phase1a: bool = False) -> pl.DataFrame:  # fmt: skip
    """Z and the base rates on the weekly plan (and Phase 1a, for dev), one row per match x
    model."""
    from adatta.eval import c2_serve

    sel = cfg.phase1a_selected
    c = cfg.model_copy(update={"max_goals": p6a.MAX_GOALS,
                               "refit_every_days": c2_serve.EVERY_DAYS})  # fmt: skip

    def run(names: tuple[str, ...], fit: harness.Fitter | None) -> pl.DataFrame:
        return harness.walk_forward(df, leagues, c, sel.half_life_days, seasons, names,
                                    sel.team_prior_sd, fit=fit)  # fmt: skip

    out = [run((PHASE1A, BASE), without_home(range(len(leagues)))).with_columns(
        model=pl.col("model").replace({PHASE1A: Z}))]  # fmt: skip
    if phase1a:
        out.append(run((PHASE1A,), None))
    return pl.concat(out, how="vertical_relaxed")


# --------------------------------------------------------------------------- shared stadiums


def ground(name: str | None) -> str | None:
    """A venue's name without the bracketed place the provider sometimes adds."""
    return name.split(" (")[0].strip().lower() if name else None


def shared(rows: pl.DataFrame) -> pl.DataFrame:
    """Per league-season: matches, those with a venue, and how many of those were at a ground
    the away side also uses as home (MIN_HOME of its listed home matches that season). Columns
    in: league_id, season, home, away, ground. No score is read."""
    key = ["league_id", "season"]
    known = rows.filter(pl.col("ground").is_not_null())
    own = (known.group_by(*key, "home", "ground").len().filter(pl.col("len") >= MIN_HOME)
           .select(*key, away="home", ground="ground", own=pl.lit(1)))  # fmt: skip
    hit = known.join(own, on=[*key, "away", "ground"], how="left")
    return (
        rows.group_by(key).len("matches")
        .join(hit.group_by(key).agg(with_venue=pl.len(), shared=pl.col("own").fill_null(0).sum()),
              on=key, how="left")
        .with_columns(pl.col("with_venue", "shared").fill_null(0))
        .sort(key)
    )  # fmt: skip


def share(table: pl.DataFrame) -> float:
    n = int(table["with_venue"].sum())
    return int(table["shared"].sum()) / n if n else 0.0


def with_grounds(session: Session, df: pl.DataFrame) -> pl.DataFrame:
    M, V = models.Match, models.Venue
    got = session.execute(
        select(M.match_id, V.name).join(V, V.venue_id == M.venue_id)
        .where(M.match_id.in_(df["match_id"].to_list()))
    ).all()  # fmt: skip
    names = pl.DataFrame({"match_id": [int(m) for m, _ in got],
                          "ground": [ground(n) for _, n in got]},
                         schema={"match_id": pl.Int64, "ground": pl.Utf8})  # fmt: skip
    return df.select("match_id", "league_id", "season", "home", "away").join(
        names, on="match_id", how="left")  # fmt: skip


# --------------------------------------------------------------------------- dev and verdict


def paired(g: pl.DataFrame, metric: str, a: str, b: str, level: float = 0.95) -> dict[str, float]:
    """`harness.paired` relative to b's mean, with a normal interval at `level`."""
    p = harness.paired(g, metric, a, b)
    se = (p["hi"] - p["mean_diff"]) / 1.96
    z = NormalDist().inv_cdf(0.5 + level / 2)
    base = float(g.filter(pl.col("model") == b)[metric].mean())  # type: ignore[arg-type]
    return {"n": p["n"], "rel": p["mean_diff"] / base, "lo": (p["mean_diff"] - z * se) / base,
            "hi": (p["mean_diff"] + z * se) / base}  # fmt: skip


def dev_verdict(pred: pl.DataFrame, leagues: list[int]) -> dict[str, Any]:
    """(b): Z beats each league's base rates on 1X2 log loss (interval below 0), and over the
    leagues together is no worse than Phase 1a on the point estimate. Warm matches."""
    warm, m = pred.filter(~pl.col("cold_start")), "1X2:log_loss"
    per = {lg: paired(warm.filter(pl.col("league_id") == lg), m, Z, BASE) for lg in leagues}
    vs = {str(lg): paired(warm.filter(pl.col("league_id") == lg), m, Z, PHASE1A)
          for lg in leagues}  # fmt: skip
    pooled = paired(warm, m, Z, PHASE1A)
    return {"vs_base": per, "vs_phase1a": pooled, "vs_phase1a_by_league (reported)": vs,
            "go": all(p["hi"] < 0 for p in per.values()) and pooled["rel"] <= 0}  # fmt: skip


def league_verdict(g: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """(d): one league's warm matches of the window against its base rates."""
    checks: list[dict[str, Any]] = []
    for m in gate["metrics"]:
        p = paired(g, m, Z, BASE, gate["paired_interval"])
        checks.append({"check": f"1 {m}", **p, "pass": p["hi"] < 0})
    cols = ["p_home", "p_draw", "p_away"]
    a = g.filter(pl.col("model") == Z).sort("match_id")
    b = g.filter(pl.col("model") == BASE).sort("match_id")
    hg, ag = a["hg"].to_numpy(), a["ag"].to_numpy()
    outcome = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)
    for name, c in cal.check_1x2(a.select(cols).to_numpy(), b.select(cols).to_numpy(),
                                 outcome).items():  # fmt: skip
        checks.append({"check": f"2 calibration (D85) {name}", "spread_ok": c.spread_ok,
                       "level_ok": c.level_ok, "line": cal.line(c), "pass": c.passed})  # fmt: skip
    markets = {}
    for m in gate["market_metrics"]:
        p = paired(g, m, Z, BASE)
        markets[m] = {**p, "served": p["rel"] <= gate["max_market_rel_worse"]}
    return {"n": int(a.height), "checks": checks, "markets": markets,
            "pass": all(c["pass"] for c in checks)}  # fmt: skip


def dev(out: Path) -> dict[str, Any]:
    from adatta.model import backtest as bt

    gate, cfg = load_gate(), harness.load_config()
    leagues = p6a.load_config().bundles[gate["bundle"]]
    pred = predictions(bt._load(leagues), leagues, cfg, cfg.dev_seasons, phase1a=True)
    res = dev_verdict(pred, gate["leagues"])
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "dev.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def read(run_id: str, out: Path, now: datetime | None = None) -> dict[str, Any]:
    """(c)-(f): the one reading, after the window's end. Claims the opening first."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    gate, cfg = load_gate(), harness.load_config()
    end = datetime.fromisoformat(gate["end"].replace("Z", "+00:00"))
    if (now or datetime.now(UTC)) < end:
        raise SystemExit(f"D109's window runs to {gate['end']}: read once, after it ends")
    ho.claim(make_store(get_settings()), run_id, Z, _git_sha(), opening=gate["opening"])
    leagues = p6a.load_config().bundles[gate["bundle"]]
    with get_session() as s:
        df, _ = p6a.load_matches(s, leagues, cfg.result_available_after_hours)
        df = df.filter(pl.col("kickoff") < end)
        table = shared(with_grounds(s, df.filter(pl.col("season").is_in(gate["seasons"]))))
        s.rollback()
    pred = predictions(df, leagues, cfg, gate["seasons"])
    warm = pred.filter(~pl.col("cold_start"))
    verdicts = {}
    for lg in gate["leagues"]:
        v = league_verdict(warm.filter(pl.col("league_id") == lg), gate)
        v["shared"] = share(table.filter(pl.col("league_id") == lg))
        v["serve"] = v["pass"] and v["shared"] >= gate["min_shared"]
        verdicts[lg] = v
    res = {"run_id": run_id, "decision": gate["decision"], "verdicts": verdicts,
           "shared": table.to_dicts()}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "verdict.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.shared_grounds")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="(b): Z on dev against the base rates and Phase 1a")
    d.add_argument("--out", default="reports/p6m/dev")
    r = sub.add_parser("read", help="(c)-(f): the one reading, after the window's end")
    r.add_argument("--run-id", required=True)
    r.add_argument("--out", default="reports/p6m/read")
    args = ap.parse_args()
    if args.cmd == "dev":
        res = dev(Path(args.out) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    else:
        res = read(args.run_id, Path(args.out) / args.run_id)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
