"""Phase 6 wave C (D120; docs/BEYOND_LEAGUES_PLAN.md "Wave C: acceptance"): the four third
tiers on wave B's route. A new module: `adatta/eval/p6a.py`, `adatta/eval/p6b.py` and their
configs are part of waves A's and B's live fit keys, so they are reused, never edited.

From `config/p6c_bundles.yml` (wave B's shape, plus `live_history`):
- round labels classed regular / phase / excluded, with C2's `scope`;
- targets: each bundle's third tier (Italy's and Spain's groups together are one tier);
- `available_at`: kickoff + the result lag for a target, and for a `live_history` second tier
  (captured live as a target of the five bundles, check (d)).

    python -m adatta.eval.p6c report     # (a): rows kept per league-season
    python -m adatta.eval.p6c counts     # (b): enough matches (counts only)
    python -m adatta.eval.p6c grounds    # D109's rule: shared grounds, 2019-2023 (no score)
    python -m adatta.eval.p6c dev-bar    # (e): Phase 1a vs the baselines on dev
    python -m adatta.eval.p6c holdout --run-id <id>   # (f): once, after the gate is committed
    python -m adatta.eval.p6c record --verdict <json> --bar <json>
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

FILE = "config/p6c_bundles.yml"
CODE = "adatta/eval/p6c.py"
OPENING = "p6c"
TAIL_MAX = p6b.TAIL_MAX
EARLIEST = datetime(1900, 1, 1, tzinfo=UTC)


class P6cConfig(p6b.P6bConfig):
    live_history: list[int] = []

    def loaded(self, league: int, season: int) -> datetime:
        """A live-captured second tier is training data from kickoff + the result lag (the
        caller takes the later of the two); any other history league as wave A's."""
        if int(league) in self.live_history:
            return EARLIEST
        return super().loaded(league, season)

    def tier_of(self, league: int) -> int:
        """The tier a target belongs to: its bundle's first target (Italy's groups -> 138)."""
        for bundle in self.bundles:
            ts = self.targets_of(bundle)
            if int(league) in ts:
                return ts[0]
        raise ValueError(f"{league} is not a wave C target")


def load_config(path: Path | str = FILE) -> P6cConfig:
    return P6cConfig(**yaml.safe_load(Path(path).read_text()))


def digest(files: tuple[str, ...] = (FILE, CODE)) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def bundle_for(leagues: list[int], conf: P6cConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


def load_matches(session: Session, leagues: list[int], lag_hours: float,
                 conf: P6cConfig | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """Wave A's `load_matches` on this file."""
    conf = conf or load_config()
    if bundle_for(leagues, conf) is None:
        raise ValueError(f"no wave C bundle with leagues {leagues}")
    return p6a.load_matches(session, leagues, lag_hours, conf)


def with_tier(pred: pl.DataFrame, conf: P6cConfig) -> pl.DataFrame:
    """`pred` with `tier`: the target's tier (history rows get null)."""
    tiers = {lg: conf.tier_of(lg) for b in conf.bundles for lg in conf.targets_of(b)}
    return pred.with_columns(tier=pl.col("league_id").cast(pl.Int64).replace_strict(
        tiers, default=None, return_dtype=pl.Int64))  # fmt: skip


def dev_bar(out: Path) -> dict[str, Any]:
    """(e) on dev, warm matches: Phase 1a against league base rates and a league-only Poisson
    on 1X2 log loss (C2's `baseline_bar`), per tier (Italy's and Spain's groups together) and,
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

GATE_FILE = "config/p6c_gate.yml"
MODEL_NAME = "phase1a_p6c"
COMPONENT = "p6c"


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["p6c_gate"]
    return gate


def holdout(run_id: str, out: Path) -> dict[str, Any]:
    """(f): claims the p6c opening once (refused if another run made it), scores each bundle's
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
    """(f): one `phase1a_p6c_<tier>` row per tier, `champion` or `rejected`, with its holdout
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


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.p6c")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "counts", "grounds"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="reports/p6c")
    d = sub.add_parser("dev-bar", help="(e): Phase 1a vs the baselines on dev")
    d.add_argument("--out", default="reports/p6c/dev_bar")
    h = sub.add_parser("holdout", help="(f): open the p6c holdout once and judge each tier")
    h.add_argument("--run-id", required=True)
    h.add_argument("--out", default="reports/p6c/holdout")
    rc = sub.add_parser("record", help="(f): champion or rejected rows from a holdout verdict")
    rc.add_argument("--verdict", required=True)
    rc.add_argument("--bar", required=True)
    args = ap.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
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
