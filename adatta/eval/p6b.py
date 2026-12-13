"""Phase 6 wave B step 2 (D108; docs/BEYOND_LEAGUES_PLAN.md "Phase 6 wave B, step 2"): the 25
bundles on wave A's route. A new module: `adatta/eval/p6a.py` and its config are part of wave
A's live fit key (D105's window), so they are reused, never edited.

From `config/p6b_bundles.yml` (wave A's shape, plus `no_home`):
- round labels classed regular / phase / excluded, with C2's `scope`;
- targets: each bundle's top flight (D104);
- `available_at`: kickoff + the result lag for a target; for a second tier no earlier than its
  load after the season (1 July, or 1 January for the calendar-year second tiers, check (d));
- `no_home`: leagues fitted with no home advantage (D108 choice 3 (a), the D109 rule),
  measured from venues by `grounds` before any score.

    python -m adatta.eval.p6b report     # (a): rows kept per league-season
    python -m adatta.eval.p6b counts     # (b): enough matches (counts only)
    python -m adatta.eval.p6b grounds    # choice 3: shared grounds, 2019-2023 (no score)
    python -m adatta.eval.p6b dev-bar    # (e): Phase 1a vs the baselines on dev
    python -m adatta.eval.p6b holdout --run-id <id>   # (f): once, after the gate is committed
    python -m adatta.eval.p6b record --verdict <json> --bar <json>
    python -m adatta.eval.p6b shadow     # (g): the serving path since the holdout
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

from adatta.eval import harness, p6a, shared_grounds

FILE = "config/p6b_bundles.yml"
CODE = "adatta/eval/p6b.py"
OPENING = "p6b"
MAX_GOALS = p6a.MAX_GOALS  # D53: 20 goals a side
TAIL_MAX = p6a.TAIL_MAX
GROUND_SEASONS = (2019, 2023)  # D108 choice 3: the seasons the sharing is read over
MIN_VENUE = 0.80  # venues listed on at least this share of a league's matches
MIN_SHARED = 0.50  # at least this share of those at a ground the away side also uses
MIN_HOLDOUT_WARM = 150  # (b)
MIN_DEV_SEASONS = 2  # (b)


class P6bConfig(p6a.P6aConfig):
    no_home: list[int] = []
    max_goals_by_bundle: dict[str, int] = {}

    def max_goals(self, bundle: str) -> int:
        return self.max_goals_by_bundle.get(bundle, MAX_GOALS)


def load_config(path: Path | str = FILE) -> P6bConfig:
    return P6bConfig(**yaml.safe_load(Path(path).read_text()))


def digest(files: tuple[str, ...] = (FILE, CODE)) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def bundle_for(leagues: list[int], conf: P6bConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


def load_matches(session: Session, leagues: list[int], lag_hours: float,
                 conf: P6bConfig | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """Wave A's `load_matches` on this file: rows in scope with a known 90' score (plus
    `target`, `available_at`, `phase`), and the unscorable ones."""
    conf = conf or load_config()
    if bundle_for(leagues, conf) is None:
        raise ValueError(f"no wave B bundle with leagues {leagues}")
    return p6a.load_matches(session, leagues, lag_hours, conf)


def report(session: Session, conf: P6bConfig, lag_hours: float) -> pl.DataFrame:
    return p6a.report(session, conf, lag_hours)


def fitter(leagues: list[int], conf: P6bConfig) -> harness.Fitter | None:
    """Phase 1a, with the home term fixed at 0 for the bundle's `no_home` leagues (D109's fit);
    None (Phase 1a itself) when there are none."""
    zero = [i for i, lg in enumerate(leagues) if lg in conf.no_home]
    return shared_grounds.without_home(zero) if zero else None


# ------------------------------------------------------------------------- (b) and choice 3


def warm_flags(df: pl.DataFrame, min_prior: int) -> pl.DataFrame:
    """`df` with `warm`: both sides had at least `min_prior` earlier matches in the bundle's
    rows (any league). Reads kickoffs and sides only."""
    sides = pl.concat(
        [
            df.select("match_id", "kickoff", team="home"),
            df.select("match_id", "kickoff", team="away"),
        ]
    ).sort("kickoff", "match_id")
    sides = sides.with_columns(prior=pl.col("match_id").cum_count().over("team") - 1)
    h = sides.rename({"team": "home", "prior": "h_prior"}).select("match_id", "home", "h_prior")
    a = sides.rename({"team": "away", "prior": "a_prior"}).select("match_id", "away", "a_prior")
    return (df.join(h, on=["match_id", "home"]).join(a, on=["match_id", "away"])
            .with_columns(warm=pl.min_horizontal("h_prior", "a_prior") >= min_prior)
            .drop("h_prior", "a_prior"))  # fmt: skip


def counts(df: pl.DataFrame, target: int, cfg: harness.EvalConfig) -> dict[str, Any]:
    """(b) for one target: a season before its first scored dev season, MIN_DEV_SEASONS scored
    dev seasons, MIN_HOLDOUT_WARM warm holdout matches. Counts only: no score is read."""
    w = warm_flags(df.select("match_id", "league_id", "season", "kickoff", "home", "away"),
                   cfg.min_warmup_matches).filter(pl.col("league_id") == target)  # fmt: skip
    seasons = sorted(int(s) for s in w["season"].unique().to_list())
    first = seasons[0] if seasons else None
    dev = [s for s in cfg.dev_seasons if s in seasons and first is not None and s > first]
    hold = w.filter(pl.col("season").is_in(cfg.holdout_seasons))
    n_warm = int(hold["warm"].sum())
    return {"first_season": first, "scored_dev_seasons": dev, "holdout_matches": hold.height,
            "holdout_warm": n_warm,
            "pass": len(dev) >= MIN_DEV_SEASONS and n_warm >= MIN_HOLDOUT_WARM}  # fmt: skip


def ground_table(rows: pl.DataFrame) -> dict[str, Any]:
    """Choice 3 for one league from `shared_grounds.with_grounds` rows of GROUND_SEASONS."""
    t = shared_grounds.shared(rows)
    n, v = int(t["matches"].sum()), int(t["with_venue"].sum())
    cover = v / n if n else 0.0
    share = shared_grounds.share(t)
    return {"matches": n, "with_venue": v, "coverage": cover, "shared": share,
            "no_home": bool(cover >= MIN_VENUE and share >= MIN_SHARED)}  # fmt: skip


def grounds(session: Session, conf: P6bConfig, lag_hours: float) -> dict[int, dict[str, Any]]:
    lo, hi = GROUND_SEASONS
    out: dict[int, dict[str, Any]] = {}
    for leagues in conf.bundles.values():
        df, _ = load_matches(session, leagues, lag_hours, conf)
        df = df.filter(pl.col("season").is_between(lo, hi))
        rows = shared_grounds.with_grounds(session, df)
        for lg in leagues:
            out[lg] = ground_table(rows.filter(pl.col("league_id") == lg))
    return out


# ------------------------------------------------------------------------------ (e) dev bar


def predictions(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig,
                seasons: list[int], conf: P6bConfig,
                holdout: harness.HoldoutKey | None = None) -> pl.DataFrame:  # fmt: skip
    """Phase 1a (with `no_home`) and both baselines on the weekly plan, one row per match x
    model, with matrices to the bundle's `max_goals`."""
    from adatta.eval import c2_serve

    sel = cfg.phase1a_selected
    bundle = bundle_for(leagues, conf)
    if bundle is None:
        raise ValueError(f"no wave B bundle with leagues {leagues}")
    c = cfg.model_copy(update={"max_goals": conf.max_goals(bundle),
                               "refit_every_days": c2_serve.EVERY_DAYS})  # fmt: skip
    return harness.walk_forward(df, leagues, c, sel.half_life_days, seasons, harness.MODELS,
                                sel.team_prior_sd, holdout=holdout,
                                fit=fitter(leagues, conf))  # fmt: skip


def dev_bar(out: Path) -> dict[str, Any]:
    """(e) on dev, warm matches: Phase 1a against league base rates and a league-only Poisson
    on 1X2 log loss in each target (C2's `baseline_bar`), and every matrix's tail mass beyond
    its bundle's `max_goals`."""
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt

    conf, cfg = load_config(), harness.load_config()
    frames, targets = [], []
    for name, leagues in conf.bundles.items():
        pred = predictions(bt._load(leagues), leagues, cfg, cfg.dev_seasons, conf)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        targets += conf.targets_of(name)
        print(f"{name}: {pred.filter(pl.col('model') == 'dixon_coles').height} predictions",
              flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    bar = c2_serve.baseline_bar(pred, targets)
    dc = pred.filter(pl.col("model") == "dixon_coles")
    tail = float(dc["tail_mass"].max()) if "tail_mass" in dc.columns else float("nan")  # type: ignore[arg-type]
    bar["tail_max"], bar["tail_ok"] = tail, bool(tail < TAIL_MAX)
    bar["no_home"], bar["max_goals_by_bundle"] = conf.no_home, conf.max_goals_by_bundle
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "bar.json").write_text(json.dumps(bar, indent=2, default=str))
    print("\n".join(c2_serve.lines(bar)))
    print(f"tail max {tail:.2e} ({'ok' if bar['tail_ok'] else 'OVER'}); passed {bar['passed']}; "
          f"failed {bar['failed']}; written {out}")  # fmt: skip
    return bar


# ---------------------------------------------------------------------------- (f) holdout

GATE_FILE = "config/p6b_gate.yml"
MODEL_NAME = "phase1a_p6b"
COMPONENT = "p6b"


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["p6b_gate"]
    return gate


def league_verdict(g: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """One target's warm holdout matches (config/p6b_gate.yml): wave A's checks 1 (1X2 log loss
    and RPS, each interval below 0) and 2 (D85) decide; each goals market is served only if
    its point estimate is no more than max_market_rel_worse worse (D108 choice 1 (a))."""
    v = p6a.league_verdict(g, {**gate, "segment_metrics": []})
    comp = gate["comparator"]
    markets: dict[str, Any] = {}
    for m in gate["market_metrics"]:
        p = harness.paired(g, m, gate["model"], comp)
        base = float(g.filter(pl.col("model") == comp)[m].mean())
        rel = p["mean_diff"] / base
        markets[m] = {"rel": rel, "n": p["n"], "served": bool(rel <= gate["max_market_rel_worse"])}
    return {**v, "markets": markets}


def holdout(run_id: str, out: Path) -> dict[str, Any]:
    """(f): claims the p6b opening once (refused if another run made it), scores each bundle's
    holdout seasons on the weekly plan under its key, and judges each target alone."""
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
        pred = predictions(bt._load(leagues), leagues, cfg, cfg.holdout_seasons, conf, key)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        warm = pred.filter(~pl.col("cold_start"))
        for lg in conf.targets_of(name):
            verdicts[lg] = league_verdict(warm.filter(pl.col("league_id") == lg), gate)
            print(f"{name} {lg}: {'pass' if verdicts[lg]['pass'] else 'FAIL'} "
                  f"(n {verdicts[lg]['n']})", flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    pooled = league_verdict(pred.filter(~pl.col("cold_start")), gate)  # reported only
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    res = {"run_id": run_id, "verdicts": verdicts, "pooled (reported)": pooled,
           "passed": sorted(k for k, v in verdicts.items() if v["pass"]),
           "rejected": sorted(k for k, v in verdicts.items() if not v["pass"])}  # fmt: skip
    (out / "verdict.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def record(session: Session, res: dict[str, Any], bar: dict[str, Any],
           git_commit: str = "unknown") -> list[Any]:  # fmt: skip
    """(f): one `phase1a_p6b_<league>` row per target, `champion` or `rejected`, with its
    holdout checks, served markets and dev bar. A league already recorded is left as it is."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    have = set(session.scalars(select(MR.model_name).where(MR.component == COMPONENT)))
    out = []
    for lg, v in sorted(res["verdicts"].items(), key=lambda x: int(x[0])):
        name = f"{MODEL_NAME}_{int(lg)}"
        if name in have:
            continue
        status = "champion" if v["pass"] else "rejected"
        served = [m for m, x in v["markets"].items() if x["served"]] if v["pass"] else []
        row = MR(
            model_name=name, component=COMPONENT, status=status,
            created_at=datetime.now(UTC), as_of=None, window="holdout", git_commit=git_commit,
            config_hash=digest(), lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash="",
            seed=0, backtest_scores={"holdout": v, "dev_bar": bar["leagues"].get(str(int(lg)))},
            manifest={"run": res["run_id"], "opening": OPENING, "league_id": str(int(lg)),
                      "decision": "D108", "verdict": status, "markets_served": served,
                      "no_home": int(lg) in load_config().no_home,
                      "reasons": [c["check"] for c in v["checks"] if not c["pass"]]},
        )  # fmt: skip
        session.add(row)
        out.append(row)
    session.flush()
    return out


def shadow(out: Path, now: datetime | None = None) -> dict[str, Any]:
    """(g): the serving code path (`p6b_live`'s fit, `sim.p6b_serve.markets`) on the champion
    leagues' matches since the holdout (the 2026 season: 2026/27 to date, or the calendar-year
    leagues' 2026), as of each Monday (C2's `shadow_bundle` and `shadow_verdict`): milestones,
    markets summing to 1, truncation, and pooled 1X2 log loss below the base rates. Metrics
    only."""
    from functools import partial

    from adatta.db.session import get_session
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt
    from adatta.model import p6b_live
    from adatta.sim import p6b_serve

    now = now or datetime.now(UTC)
    conf, cfg = load_config(), p6b_live.scoring_config()
    with get_session() as s:
        champs = set(p6b_live.champions(s))
        s.rollback()
    frames = []
    for name, leagues in conf.bundles.items():
        if leagues[0] not in champs:
            continue
        fit = partial(p6b_live.fit_as_of, conf=conf)
        pred = c2_serve.shadow_bundle(bt._load(leagues), leagues, cfg, name, now,
                                      markets=p6b_serve.markets, fit_as_of=fit)  # fmt: skip
        frames.append(pred)
        print(f"{name}: {pred.height // 2} matches", flush=True)
    pred = pl.concat([f for f in frames if f.height])
    verdict = c2_serve.shadow_verdict(pred)
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
    print("\n".join(c2_serve.shadow_lines(verdict)))
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.p6b")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "counts", "grounds"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="reports/p6b")
    d = sub.add_parser("dev-bar", help="(e): Phase 1a vs the baselines on dev")
    d.add_argument("--out", default="reports/p6b/dev_bar")
    h = sub.add_parser("holdout", help="(f): open the p6b holdout once and judge each league")
    h.add_argument("--run-id", required=True)
    h.add_argument("--out", default="reports/p6b/holdout")
    sh = sub.add_parser("shadow", help="(g): the serving path since the holdout, metrics only")
    sh.add_argument("--out", default="reports/p6b/shadow")
    rc = sub.add_parser("record", help="(f): champion or rejected rows from a holdout verdict")
    rc.add_argument("--verdict", required=True)
    rc.add_argument("--bar", required=True)
    args = ap.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.cmd == "shadow":
        shadow(Path(args.out) / stamp)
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
            res: Any = {str(k): v for k, v in grounds(s, conf, lag).items()}
            path = out / f"grounds_{stamp}.json"
            path.write_text(json.dumps(res, indent=1))
            for k, v in res.items():
                print(k, f"venue {v['coverage']:.0%} shared {v['shared']:.0%}",
                      "NO HOME" if v["no_home"] else "")  # fmt: skip
        elif args.cmd == "counts":
            res = {}
            for name, leagues in conf.bundles.items():
                df, _ = load_matches(s, leagues, lag, conf)
                for t in conf.targets_of(name):
                    res[str(t)] = {"bundle": name, **counts(df, t, cfg)}
                    print(name, t, res[str(t)])
            path = out / f"counts_{stamp}.json"
            path.write_text(json.dumps(res, indent=1))
        else:
            rep = report(s, conf, lag)
            path = out / f"scope_{stamp}.csv"
            rep.write_csv(path)
            print(rep.filter(pl.col("season") <= 2025).select(
                pl.exclude("bundle", "league_id", "season", "target").sum()))  # fmt: skip
        s.rollback()
    print(f"written {path}")


if __name__ == "__main__":
    main()
