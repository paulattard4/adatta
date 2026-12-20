"""Phase 6 wave D, second half (D120; docs/BEYOND_LEAGUES_PLAN.md "Wave D, second half (Asia,
Africa and Europe's four): acceptance"): 25 top flights on wave B's route. A new module: the
earlier waves' modules (`adatta/eval/p6a.py` to `adatta/eval/p6d.py`) and their configs are
part of their live fit keys, so they are reused, never edited.

From `config/p6e_bundles.yml` (wave B's shape): round labels classed regular / phase / excluded,
with C2's `scope`; targets: each bundle's top flight, one id each; second tiers are history,
training rows after their season (`second_tier_available`, check (d)).

    python -m adatta.eval.p6e report     # (a): rows kept per league-season
    python -m adatta.eval.p6e counts     # (b): enough matches (counts only)
    python -m adatta.eval.p6e grounds    # D109's rule: shared grounds, 2019-2023 (no score)
    python -m adatta.eval.p6e dev-bar    # (e): Phase 1a vs the baselines on dev
    python -m adatta.eval.p6e holdout --run-id <id>   # (f): once, after the gate is committed
    python -m adatta.eval.p6e record --verdict <json> --bar <json>
    python -m adatta.eval.p6e serving-check   # (g): reproduction and a metrics-only shadow
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from sqlalchemy.orm import Session

from adatta.eval import harness, p6a, p6b

FILE = "config/p6e_bundles.yml"
CODE = "adatta/eval/p6e.py"
OPENING = "p6e"
TAIL_MAX = p6b.TAIL_MAX


class P6eConfig(p6b.P6bConfig):
    def tier_of(self, league: int) -> int:
        """The tier a target belongs to: its bundle's first target (one id each here)."""
        for bundle in self.bundles:
            ts = self.targets_of(bundle)
            if int(league) in ts:
                return ts[0]
        raise ValueError(f"{league} is not a wave D second-half target")


def load_config(path: Path | str = FILE) -> P6eConfig:
    return P6eConfig(**yaml.safe_load(Path(path).read_text()))


def digest(files: tuple[str, ...] = (FILE, CODE)) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def bundle_for(leagues: list[int], conf: P6eConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


def load_matches(session: Session, leagues: list[int], lag_hours: float,
                 conf: P6eConfig | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """Wave A's `load_matches` on this file."""
    conf = conf or load_config()
    if bundle_for(leagues, conf) is None:
        raise ValueError(f"no wave D second-half bundle with leagues {leagues}")
    return p6a.load_matches(session, leagues, lag_hours, conf)


def with_tier(pred: pl.DataFrame, conf: P6eConfig) -> pl.DataFrame:
    """`pred` with `tier`: the target's tier (history rows get null)."""
    tiers = {lg: conf.tier_of(lg) for b in conf.bundles for lg in conf.targets_of(b)}
    return pred.with_columns(tier=pl.col("league_id").cast(pl.Int64).replace_strict(
        tiers, default=None, return_dtype=pl.Int64))  # fmt: skip


def dev_bar(out: Path) -> dict[str, Any]:
    """(e) on dev, warm matches: Phase 1a against league base rates and a league-only Poisson
    on 1X2 log loss (C2's `baseline_bar`), per tier (a country's ids together) and,
    reported, per group; every matrix's tail mass beyond 20 goals."""
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt

    conf, cfg = load_config(), harness.load_config()
    frames, groups = [], []  # groups: every target league id
    for name, leagues in conf.bundles.items():
        pred = p6b.predictions(bt._load(leagues), leagues, cfg, cfg.dev_seasons, conf)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        groups += conf.targets_of(name)
        print(f"{name}: {pred.filter(pl.col('model') == 'dixon_coles').height} predictions",
              flush=True)  # fmt: skip
    pred = with_tier(pl.concat(frames, how="diagonal_relaxed"), conf)
    tiers = sorted({conf.tier_of(g) for g in groups})
    by_tier = pred.filter(pl.col("tier").is_not_null()).with_columns(league_id=pl.col("tier"))
    bar = c2_serve.baseline_bar(by_tier, tiers)
    warm = pred.filter(~pl.col("cold_start"))
    seen = sorted(int(g) for g in warm["league_id"].unique().to_list())  # a group may have none
    bar["groups (reported)"] = c2_serve.baseline_bar(pred, seen)["leagues"]
    dc = pred.filter(pl.col("model") == "dixon_coles")
    tail = float(dc["tail_mass"].max()) if "tail_mass" in dc.columns else float("nan")  # type: ignore[arg-type]
    bar["tail_max"], bar["tail_ok"] = tail, bool(tail < TAIL_MAX)
    bar["no_home"] = conf.no_home
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "bar.json").write_text(json.dumps(bar, indent=2, default=str))
    print("\n".join(c2_serve.lines(bar)))
    print(f"tail max {tail:.2e} ({'ok' if bar['tail_ok'] else 'OVER'}); passed {bar['passed']}; "
          f"failed {bar['failed']}; written {out}")  # fmt: skip
    return bar


# ---------------------------------------------------------------------------- (f) holdout

GATE_FILE = "config/p6e_gate.yml"
MODEL_NAME = "phase1a_p6e"
COMPONENT = "p6e"


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["p6e_gate"]
    return gate


def holdout(run_id: str, out: Path) -> dict[str, Any]:
    """(f): claims the p6e opening once (refused if another run made it), scores each bundle's
    holdout seasons on the weekly plan under its key, and judges each tier alone (its groups
    together) with wave B's `league_verdict`."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    gate = load_gate()
    store = make_store(get_settings())
    ho.claim(store, run_id, MODEL_NAME, _git_sha(), opening=OPENING)
    key = ho.unlock(store, run_id, MODEL_NAME, OPENING)
    conf, cfg = load_config(), harness.load_config()
    frames, verdicts = [], {}
    for name, leagues in conf.bundles.items():
        pred = p6b.predictions(bt._load(leagues), leagues, cfg, cfg.holdout_seasons, conf, key)
        pred = with_tier(pred.with_columns(bundle=pl.lit(name)), conf)
        frames.append(pred)
        warm = pred.filter(~pl.col("cold_start"))
        tier = conf.targets_of(name)[0]
        verdicts[tier] = p6b.league_verdict(warm.filter(pl.col("tier") == tier), gate)
        print(f"{name} {tier}: {'pass' if verdicts[tier]['pass'] else 'FAIL'} "
              f"(n {verdicts[tier]['n']})", flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    pooled = p6b.league_verdict(pred.filter(~pl.col("cold_start")), gate)  # reported only
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    res = {"run_id": run_id, "verdicts": verdicts, "pooled (reported)": pooled,
           "passed": sorted(k for k, v in verdicts.items() if v["pass"]),
           "rejected": sorted(k for k, v in verdicts.items() if not v["pass"])}  # fmt: skip
    (out / "verdict.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def record(session: Session, res: dict[str, Any], bar: dict[str, Any],
           git_commit: str = "unknown") -> list[Any]:  # fmt: skip
    """(f): one `phase1a_p6e_<tier>` row per tier, `champion` or `rejected`, with its holdout
    checks, served markets, groups and dev bar. A tier already recorded is left as it is."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    conf = load_config()
    have = set(session.scalars(select(MR.model_name).where(MR.component == COMPONENT)))
    out = []
    for lg, v in sorted(res["verdicts"].items(), key=lambda x: int(x[0])):
        tier = int(lg)
        name = f"{MODEL_NAME}_{tier}"
        if name in have:
            continue
        status = "champion" if v["pass"] else "rejected"
        served = [m for m, x in v["markets"].items() if x["served"]] if v["pass"] else []
        groups = next(conf.targets_of(b) for b in conf.bundles if conf.targets_of(b)[0] == tier)
        row = MR(
            model_name=name, component=COMPONENT, status=status,
            created_at=datetime.now(UTC), as_of=None, window="holdout", git_commit=git_commit,
            config_hash=digest(), lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash="",
            seed=0, backtest_scores={"holdout": v, "dev_bar": bar["leagues"].get(str(tier))},
            manifest={"run": res["run_id"], "opening": OPENING, "league_id": str(tier),
                      "groups": groups, "decision": "D120", "verdict": status,
                      "markets_served": served,
                      "reasons": [c["check"] for c in v["checks"] if not c["pass"]]},
        )  # fmt: skip
        session.add(row)
        out.append(row)
    session.flush()
    return out


# ---------------------------------------------------------------------- (g) serving check


def _matrix_1x2(fit: Any, r: dict[str, Any], goals: int) -> float:
    """Largest |difference| between the fit's 1X2 for one scored row and the row's."""
    import numpy as np

    m, _ = fit.matrix(r["home"], r["away"], r["league_id"], goals)
    a, c = np.indices(m.shape)
    got = np.array((m[a > c].sum(), np.trace(m), m[a < c].sum()))
    return float(np.abs(got - (r["p_home"], r["p_draw"], r["p_away"])).max())


REPRODUCED = ("egypt", "russia", "uzbekistan", "san_marino")


def reproduce_all(bundles: tuple[str, ...] = REPRODUCED) -> dict[str, Any]:
    """(g) on four champion bundles: a top flight with three second-tier groups (Egypt), a
    July-to-May league with history (Russia), a calendar-year one with history (Uzbekistan) and
    a league alone with no home term (San Marino, D109)."""
    out = {}
    for b in bundles:
        out[b] = reproduce(b)
        print(json.dumps(out[b], default=str), flush=True)
    return out


def reproduce(bundle: str = "egypt", weeks: int = 3) -> dict[str, Any]:
    """(g): the live refit (`p6e_live.fit_as_of`) against (1) a cold one-week `walk_forward`
    refit of `p6b.predictions` on dev weeks (2023: the same model and arithmetic, to 1e-9) and
    (2) the holdout's scored forecasts on holdout weeks, read from its stored predictions
    (warm-started weekly, so within the optimiser's tolerance). Metrics only."""
    import numpy as np

    from adatta.model import backtest as bt
    from adatta.model import p6e_live

    conf = load_config()
    leagues = conf.bundles[bundle]
    cfg = p6e_live.scoring_config(bundle, conf)
    df = bt._load(leagues)
    plan = harness.refit_plan(df, cfg, [2023], 7)
    cold_max, n_cold = 0.0, 0
    for week in [plan[i][0] for i in np.linspace(0, len(plan) - 1, weeks).astype(int)]:
        end = week.timestamp() + 7 * 86400
        k = pl.col("kickoff").dt.epoch("s")
        one = df.with_columns(target=pl.col("target") & (k >= week.timestamp()) & (k < end))
        ref = p6b.predictions(one, leagues, cfg, [2023], conf)
        fit = p6e_live.fit_as_of(df, leagues, cfg, week, bundle, conf)
        for r in ref.filter(pl.col("model") == "dixon_coles").iter_rows(named=True):
            cold_max = max(cold_max, _matrix_1x2(fit, r, cfg.max_goals))
            n_cold += 1
    scored = pl.read_parquet("reports/p6e/holdout/local-p6e-20261220/predictions.parquet")
    mine = scored.filter((pl.col("model") == "dixon_coles") & (pl.col("bundle") == bundle))
    hw = sorted(mine["as_of"].unique().to_list())
    scored_max, n_scored = 0.0, 0
    for week in [hw[i] for i in np.linspace(0, len(hw) - 1, weeks).astype(int)]:
        fit = p6e_live.fit_as_of(df, leagues, cfg, week, bundle, conf)
        for r in mine.filter(pl.col("as_of") == week).iter_rows(named=True):
            scored_max = max(scored_max, _matrix_1x2(fit, r, cfg.max_goals))
            n_scored += 1
    return {"bundle": bundle, "cold_max": cold_max, "n_cold": n_cold, "cold_ok": cold_max < 1e-9,
            "scored_max": scored_max, "n_scored": n_scored}  # fmt: skip


def shadow(now: datetime | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    """(g): the serving code path (`p6e_live`'s fit, `sim.p6e_serve.markets`) on the champion
    tiers' matches since the holdout (the 2026 season: 2026 for the calendar-year leagues,
    2026/27 to date for the July-to-May ones), as of each Monday (C2's `shadow_bundle` and
    `shadow_verdict`), id by id with the fit on the whole bundle. The retested tiers are not
    scored here (O44 reads them once). Metrics only."""
    from adatta.db.session import get_session
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt
    from adatta.model import p6e_live
    from adatta.sim import p6e_serve

    now = now or datetime.now(UTC)
    conf = load_config()
    with get_session() as s:
        served = p6e_live.served_bundles(s, conf)
        s.rollback()

    def fit(df: pl.DataFrame, _leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
            bundle: str) -> Any:  # fmt: skip
        return p6e_live.fit_as_of(df, conf.bundles[bundle], cfg, as_of, bundle, conf)

    frames = []
    for name in served:
        leagues = conf.bundles[name]
        cfg = p6e_live.scoring_config(name, conf)
        df = bt._load(leagues)
        for g in conf.targets_of(name):  # `shadow_bundle` scores its first league: each id
            order = [g, *(lg for lg in leagues if lg != g)]
            pred = c2_serve.shadow_bundle(df, order, cfg, name, now,
                                          markets=p6e_serve.markets, fit_as_of=fit)  # fmt: skip
            frames.append(pred)
            print(f"{name} {g}: {pred.height // 2} matches", flush=True)
    pred = pl.concat([f for f in frames if f.height])
    return pred, c2_serve.shadow_verdict(pred)


def serving_check(out: Path) -> dict[str, Any]:
    from adatta.eval import c2_serve

    rep = reproduce_all()
    pred, verdict = shadow()
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    res = {"reproduce": rep, "shadow": verdict}
    (out / "serving_check.json").write_text(json.dumps(res, indent=2, default=str))
    print("\n".join(c2_serve.shadow_lines(verdict)))
    print(f"written {out}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.p6e")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "counts", "grounds"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="reports/p6e")
    d = sub.add_parser("dev-bar", help="(e): Phase 1a vs the baselines on dev")
    d.add_argument("--out", default="reports/p6e/dev_bar")
    h = sub.add_parser("holdout", help="(f): open the p6e holdout once and judge each tier")
    h.add_argument("--run-id", required=True)
    h.add_argument("--out", default="reports/p6e/holdout")
    sc = sub.add_parser("serving-check", help="(g): reproduction and a metrics-only shadow")
    sc.add_argument("--out", default="reports/p6e/serving")
    rc = sub.add_parser("record", help="(f): champion or rejected rows from a holdout verdict")
    rc.add_argument("--verdict", required=True)
    rc.add_argument("--bar", required=True)
    args = ap.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.cmd == "serving-check":
        serving_check(Path(args.out) / stamp)
        return
    if args.cmd == "holdout":
        got = holdout(args.run_id, Path(args.out) / args.run_id)
        print(f"passed {got['passed']}; rejected {got['rejected']}")
        return
    if args.cmd == "record":
        from adatta.db.session import get_session
        from adatta.eval.baseline import _git_sha

        verdict = json.loads(Path(args.verdict).read_text())
        bar = json.loads(Path(args.bar).read_text())
        with get_session() as s:
            rows = record(s, verdict, bar, _git_sha())
            s.commit()
            print([(r.model_name, r.status) for r in rows])
        return
    if args.cmd == "dev-bar":
        dev_bar(Path(args.out) / stamp)
        return
    from adatta.db.session import get_session

    cfg, conf = harness.load_config(), load_config()
    lag = cfg.result_available_after_hours
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with get_session() as s:
        if args.cmd == "grounds":
            res: Any = {str(k): v for k, v in p6b.grounds(s, conf, lag).items()}
            path = out / f"grounds_{stamp}.json"
            path.write_text(json.dumps(res, indent=1))
            for k, v in res.items():
                print(k, f"venue {v['coverage']:.0%} shared {v['shared']:.0%}",
                      "NO HOME" if v["no_home"] else "")  # fmt: skip
        elif args.cmd == "counts":
            res = {}
            for name, leagues in conf.bundles.items():
                df, _ = load_matches(s, leagues, lag, conf)
                tier = conf.targets_of(name)
                lg = pl.col("league_id")
                df = df.with_columns(league_id=pl.when(lg.is_in(tier)).then(tier[0]).otherwise(lg))
                res[str(tier[0])] = {"bundle": name, **p6b.counts(df, tier[0], cfg)}
                print(name, tier[0], res[str(tier[0])])
            path = out / f"counts_{stamp}.json"
            path.write_text(json.dumps(res, indent=1))
        else:
            rep = p6b.report(s, conf, lag)
            path = out / f"scope_{stamp}.csv"
            rep.write_csv(path)
            print(rep.filter(pl.col("season") <= 2025).select(
                pl.exclude("bundle", "league_id", "season", "target").sum()))  # fmt: skip
        s.rollback()
    print(f"written {path}")


if __name__ == "__main__":
    main()
