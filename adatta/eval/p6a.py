"""Phase 6 wave A step 2 (D103; docs/BEYOND_LEAGUES_PLAN.md "Phase 6 wave A, step 2"): the 11
bundles' data scope, on C2's rules (`adatta/eval/c2.py`, reused, not edited: its digest is
part of the C2 fit cache key).

From `config/p6a_bundles.yml`:
- round labels classed regular / phase / excluded, with C2's `scope` (a phase match counts
  only between the league-season's regular-season sides; a group under three sides is a tie);
- `target`: the bundle's target leagues (the top flight; both tiers for England's and Malta's
  bundles, D103 choice 2 (a));
- `available_at`: kickoff + the result lag for a target league; for a history-only league no
  earlier than its refresh after the season (1 July, or 1 January for Norway's and Sweden's
  second tiers, D103 choice 3 (a)).
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from sqlalchemy.orm import Session

from adatta.eval import c2, harness

FILE = "config/p6a_bundles.yml"
CODE = "adatta/eval/p6a.py"
OPENING = "p6a"


class P6aConfig(c2.C2Config):
    second_tier_by_league: dict[int, str] = {}
    targets: dict[str, list[int]] = {}

    def loaded(self, league: int, season: int) -> datetime:
        """When a history-only league's season becomes training data."""
        md = self.second_tier_by_league.get(int(league), self.second_tier_available)
        month, day = (int(x) for x in md.split("-"))
        return datetime(season + 1, month, day, tzinfo=UTC)

    def targets_of(self, bundle: str) -> list[int]:
        return self.targets.get(bundle, self.bundles[bundle][:1])


def load_config(path: Path | str = FILE) -> P6aConfig:
    return P6aConfig(**yaml.safe_load(Path(path).read_text()))


def digest(files: tuple[str, ...] = (FILE, CODE)) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def bundle_for(leagues: list[int], conf: P6aConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


def annotate(df: pl.DataFrame, bundle: str, conf: P6aConfig, lag_hours: float) -> pl.DataFrame:
    lag = timedelta(hours=lag_hours)
    targets = conf.targets_of(bundle)
    pairs = df.select("league_id", "season").unique().rows()
    load = pl.DataFrame(
        {"league_id": [int(lg) for lg, _ in pairs], "season": [int(s) for _, s in pairs],
         "loaded": [conf.loaded(int(lg), int(s)) for lg, s in pairs]},
        schema={"league_id": pl.Int64, "season": pl.Int64, "loaded": pl.Datetime("us", "UTC")},
    )  # fmt: skip
    is_t = pl.col("league_id").is_in(targets)
    return (
        df.join(load, on=["league_id", "season"], how="left")
        .with_columns(target=is_t,
                      available_at=pl.when(is_t).then(pl.col("kickoff") + lag)
                      .otherwise(pl.max_horizontal(pl.col("kickoff") + lag, pl.col("loaded"))))
        .drop("loaded")
    )  # fmt: skip


def load_matches(session: Session, leagues: list[int], lag_hours: float,
                 conf: P6aConfig | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """Rows in scope with a known 90' score (plus `target`, `available_at`, `phase`), and the
    unscorable ones with the reason."""
    conf = conf or load_config()
    bundle = bundle_for(leagues, conf)
    if bundle is None:
        raise ValueError(f"no wave A bundle with leagues {leagues}")
    kept, _ = c2.scope(harness.finished_rows(session, leagues), conf)
    df, unscorable = harness.split_known(harness.dedupe(kept))
    return annotate(df, bundle, conf, lag_hours), unscorable


def report(session: Session, conf: P6aConfig, lag_hours: float) -> pl.DataFrame:
    """Rows per league-season by fate, plus kept and unscorable (counts only)."""
    out: list[dict[str, Any]] = []
    for bundle, leagues in conf.bundles.items():
        _, fates = c2.scope(harness.finished_rows(session, leagues), conf)
        kept, unscorable = load_matches(session, leagues, lag_hours, conf)
        counts = fates.group_by("league_id", "season", "fate").len()
        for (lg, season), g in counts.group_by("league_id", "season"):
            row: dict[str, Any] = {"bundle": bundle, "league_id": int(lg), "season": int(season),
                                   "target": int(lg) in conf.targets_of(bundle)}  # fmt: skip
            row |= {f: 0 for f in ("regular", "phase", "excluded", "cross-tier", "tie")}
            row |= dict(zip(g["fate"].to_list(), g["len"].to_list(), strict=True))
            sel = (pl.col("league_id") == lg) & (pl.col("season") == season)
            row["kept"] = kept.filter(sel).height
            row["unscorable"] = unscorable.filter(sel).height
            out.append(row)
    return pl.DataFrame(out).sort("bundle", "league_id", "season")


MAX_GOALS = 20  # D53: matrices to 20 goals a side, as C2
TAIL_MAX = 1e-4  # (e)


def dev_bar(out: Path) -> dict[str, Any]:
    """(d) and (e) on dev, warm matches: Phase 1a against league base rates and a league-only
    Poisson on 1X2 log loss in each target league (C2's `baseline_bar`), and every Phase 1a
    matrix's tail mass at MAX_GOALS. Local: Phase 1a is an L-BFGS point fit."""
    import json

    from adatta.eval import c2_serve
    from adatta.model import backtest as bt

    conf = load_config()
    cfg = harness.load_config().model_copy(update={"max_goals": MAX_GOALS})
    frames, targets = [], []
    for name, leagues in conf.bundles.items():
        pred = c2_serve.baseline_predictions(bt._load(leagues), leagues, cfg, cfg.dev_seasons)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        targets += conf.targets_of(name)
        print(f"{name}: {pred.filter(pl.col('model') == 'dixon_coles').height} predictions",
              flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    bar = c2_serve.baseline_bar(pred, targets)
    dc = pred.filter(pl.col("model") == "dixon_coles")
    tail = float(dc["tail_mass"].max()) if "tail_mass" in dc.columns else float("nan")  # type: ignore[arg-type]
    bar["tail_max"], bar["tail_ok"] = tail, bool(tail < TAIL_MAX)
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "bar.json").write_text(json.dumps(bar, indent=2, default=str))
    print("\n".join(c2_serve.lines(bar)))
    print(f"tail max {tail:.2e} ({'ok' if bar['tail_ok'] else 'OVER'}); passed {bar['passed']}; "
          f"failed {bar['failed']}; written {out}")  # fmt: skip
    return bar


GATE_FILE = "config/p6a_gate.yml"


def league_verdict(g: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """One league's holdout judgement (config/p6a_gate.yml): Phase 1a against its base rates
    on warm matches."""
    import numpy as np

    from adatta.eval import calibration as cal

    model, comp = gate["model"], gate["comparator"]
    checks: list[dict[str, Any]] = []
    for m in gate["metrics"]:
        p = harness.paired(g, m, model, comp)
        base = float(g.filter(pl.col("model") == comp)[m].mean())
        checks.append({"check": f"1 {m}", "rel": p["mean_diff"] / base, "lo": p["lo"] / base,
                       "hi": p["hi"] / base, "n": p["n"], "pass": p["hi"] < 0})  # fmt: skip
    a = g.filter(pl.col("model") == model).sort("match_id")
    b = g.filter(pl.col("model") == comp).sort("match_id")
    q = b.select("match_id", q_home="p_home", q_draw="p_draw", q_away="p_away")
    j = a.select("match_id", "hg", "ag", "p_home", "p_draw", "p_away").join(q, on="match_id")
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    outcome = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)
    for name, c in cal.check_1x2(j.select("p_home", "p_draw", "p_away").to_numpy(),
                                 j.select("q_home", "q_draw", "q_away").to_numpy(),
                                 outcome).items():  # fmt: skip
        ok = c.spread_ok and c.level_ok
        checks.append({"check": f"2 calibration (D85) {name}", "slope": c.slope,
                       "bias": c.bias, "ece": c.ece, "pass": ok})  # fmt: skip
    for m in gate["segment_metrics"]:
        if m not in g.columns or g.filter(pl.col("model") == comp)[m].null_count() == g.height // 2:
            continue
        p = harness.paired(g, m, model, comp)
        base = float(g.filter(pl.col("model") == comp)[m].mean())
        rel = p["mean_diff"] / base
        checks.append({"check": f"3 segment {m}", "rel": rel,
                       "pass": rel <= gate["max_segment_rel_worse"]})  # fmt: skip
    return {"n": int(a.height), "checks": checks, "pass": all(c["pass"] for c in checks)}


def holdout(run_id: str, out: Path) -> dict[str, Any]:
    """(f): claims the p6a opening once (refused if another run made it), scores each bundle's
    holdout seasons on the weekly plan under its key, and judges each target league alone."""
    import json

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import c2_serve
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    gate = yaml.safe_load(Path(GATE_FILE).read_text())["p6a_gate"]
    store = make_store(get_settings())
    ho.claim(store, run_id, "phase1a_p6a", _git_sha(), opening=OPENING)
    key = ho.unlock(store, run_id, "phase1a_p6a", OPENING)
    conf = load_config()
    cfg = harness.load_config().model_copy(
        update={"max_goals": MAX_GOALS, "refit_every_days": c2_serve.EVERY_DAYS}
    )
    sel = cfg.phase1a_selected
    frames, verdicts = [], {}
    for name, leagues in conf.bundles.items():
        pred = harness.walk_forward(bt._load(leagues), leagues, cfg, sel.half_life_days,
                                    cfg.holdout_seasons, harness.MODELS, sel.team_prior_sd,
                                    holdout=key)  # fmt: skip
        pred = pred.with_columns(bundle=pl.lit(name))
        frames.append(pred)
        warm = pred.filter(~pl.col("cold_start"))
        for lg in conf.targets_of(name):
            verdicts[lg] = league_verdict(warm.filter(pl.col("league_id") == lg), gate)
            print(f"{name} {lg}: {'pass' if verdicts[lg]['pass'] else 'FAIL'} "
                  f"(n {verdicts[lg]['n']})", flush=True)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    pl.concat(frames, how="diagonal_relaxed").write_parquet(out / "predictions.parquet")
    res = {"run_id": run_id, "verdicts": verdicts,
           "passed": sorted(k for k, v in verdicts.items() if v["pass"]),
           "rejected": sorted(k for k, v in verdicts.items() if not v["pass"])}  # fmt: skip
    (out / "verdict.json").write_text(json.dumps(res, indent=2, default=str))
    return res


COMPONENT = "p6a"


def record(session: Session, res: dict[str, Any], bar: dict[str, Any],
           git_commit: str = "unknown") -> list[Any]:  # fmt: skip
    """(f): one `phase1a_p6a_<league>` row per target league, `champion` or `rejected`, with
    its holdout checks and dev bar. A league already recorded is left as it is."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    have = set(session.scalars(select(MR.model_name).where(MR.component == COMPONENT)))
    out = []
    for lg, v in sorted(res["verdicts"].items(), key=lambda x: int(x[0])):
        name = f"phase1a_p6a_{int(lg)}"
        if name in have:
            continue
        reasons = [c["check"] for c in v["checks"] if not c["pass"]]
        row = MR(
            model_name=name, component=COMPONENT,
            status="champion" if v["pass"] else "rejected", created_at=datetime.now(UTC),
            as_of=None, window="holdout", git_commit=git_commit, config_hash=digest(),
            lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash="", seed=0,
            backtest_scores={"holdout": v, "dev_bar": bar["leagues"].get(str(int(lg)))},
            manifest={"run": res["run_id"], "opening": OPENING, "league_id": str(int(lg)),
                      "decision": "D103", "verdict": "champion" if v["pass"] else "rejected",
                      "reasons": reasons},
        )  # fmt: skip
        session.add(row)
        out.append(row)
    session.flush()
    return out


def shadow(out: Path, now: datetime | None = None) -> dict[str, Any]:
    """(g): the serving code path (`p6a_live`'s fit, `sim.p6a_serve.markets`) on the champion
    leagues' 2026/27 matches played so far, as of each Monday (C2's `shadow_bundle` and
    `shadow_verdict`, D54 (d)): milestones, markets summing to 1, truncation, and pooled 1X2
    log loss below the base rates. Metrics only."""
    import json

    from adatta.db.session import get_session
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt
    from adatta.model import p6a_live
    from adatta.sim import p6a_serve

    now = now or datetime.now(UTC)
    conf, cfg = load_config(), p6a_live.scoring_config()
    with get_session() as s:
        champs = set(p6a_live.champions(s))
        s.rollback()
    frames = []
    for name, leagues in conf.bundles.items():
        if leagues[0] not in champs:  # every wave A champion heads its bundle
            continue
        pred = c2_serve.shadow_bundle(bt._load(leagues), leagues, cfg, name, now,
                                      markets=p6a_serve.markets)  # fmt: skip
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
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.p6a")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", default="reports/p6a")
    d = sub.add_parser("dev-bar", help="(d), (e): Phase 1a vs the baselines on dev")
    d.add_argument("--out", default="reports/p6a/dev_bar")
    h = sub.add_parser("holdout", help="(f): open the p6a holdout once and judge each league")
    h.add_argument("--run-id", required=True)
    h.add_argument("--out", default="reports/p6a/holdout")
    sh = sub.add_parser("shadow", help="(g): the serving path on 2026/27 to date, metrics only")
    sh.add_argument("--out", default="reports/p6a/shadow")
    rc = sub.add_parser("record", help="(f): champion or rejected rows from a holdout verdict")
    rc.add_argument("--verdict", required=True)
    rc.add_argument("--bar", required=True)
    args = ap.parse_args()
    if args.cmd == "shadow":
        shadow(Path(args.out) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
        return
    if args.cmd == "record":
        import json

        from adatta.db.session import get_session
        from adatta.eval.baseline import _git_sha

        res = json.loads(Path(args.verdict).read_text())
        bar = json.loads(Path(args.bar).read_text())
        with get_session() as s:
            rows = record(s, res, bar, _git_sha())
            s.commit()
            print([(r.model_name, r.status) for r in rows])
        return
    if args.cmd == "holdout":
        res = holdout(args.run_id, Path(args.out) / args.run_id)
        print(f"passed {res['passed']}; rejected {res['rejected']}")
        return
    if args.cmd == "dev-bar":
        dev_bar(Path(args.out) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
        return
    from adatta.db.session import get_session

    cfg = harness.load_config()
    conf = load_config()
    with get_session() as s:
        rep = report(s, conf, cfg.result_available_after_hours)
        s.rollback()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"scope_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.csv"
    rep.write_csv(path)
    with pl.Config(tbl_rows=300, tbl_cols=20, tbl_width_chars=200):
        print(rep.filter(pl.col("season") <= 2025))
    print(
        rep.filter(pl.col("season") <= 2025).select(
            pl.exclude("bundle", "league_id", "season", "target").sum()
        )
    )
    print(f"report {path}")


if __name__ == "__main__":
    main()
