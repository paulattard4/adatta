"""D152 (docs/BEYOND_LEAGUES_PLAN.md "Second divisions: forecasting them"): can the second
divisions stored as history be forecast themselves?

Phase 1a untuned on each country's two divisions, as the served fits, except that a second-division
result is training data three hours after its kickoff instead of the summer after its season. The
fit is this module's own: the families' modules and configs are read, never edited, so the served
top-flight fits do not change. Divisions: `config/tier2.yml`; checks: `config/tier2_gate.yml`.

    python -m adatta.eval.tier2 prepare   # counts, shared grounds, timed rehearsals on 2018
    python -m adatta.eval.tier2 dev       # once: go or stop, each division alone
    python -m adatta.eval.tier2 holdout   # once: the divisions that passed dev
    python -m adatta.eval.tier2 record    # model_run rows from the stored holdout verdict
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from sqlalchemy.orm import Session

from adatta.eval import c2, harness, p6b, shared_grounds
from adatta.eval.calibration import check_1x2, line

FILE = "config/tier2.yml"
GATE_FILE = "config/tier2_gate.yml"
CODE = "adatta/eval/tier2.py"
PREFIX = "tier2"
MODEL_NAME = "phase1a_tier2"
REHEARSAL = 2018  # before every judged season
WORKERS = 4


def gate(path: Path | str = GATE_FILE) -> dict[str, Any]:
    g: dict[str, Any] = yaml.safe_load(Path(path).read_text())["tier2_gate"]
    return g


@dataclass(frozen=True)
class Division:
    family: str
    bundle: str
    stored: tuple[int, ...]  # the family's league ids, top flight first
    merged: tuple[int, ...]  # each one's id in the fit: a renamed division's is its new id
    leagues: tuple[int, ...]  # the fit's leagues: `merged`, each once
    second: tuple[int, ...]  # the fit's leagues that make up the second division
    no_home: tuple[int, ...]

    @property
    def id(self) -> int:
        return self.second[0]


def family_config(family: str) -> c2.C2Config:
    conf: c2.C2Config = importlib.import_module(f"adatta.eval.{family}").load_config()
    return conf


def divisions(path: Path | str = FILE) -> list[Division]:
    raw = yaml.safe_load(Path(path).read_text())
    renamed: dict[int, int] = raw["renamed"]
    out = []
    for family, bundles in raw["tier2"].items():
        conf = family_config(family)
        for b in bundles:
            stored = [int(x) for x in conf.bundles[b]]
            top = conf.targets_of(b) if hasattr(conf, "targets_of") else stored[:1]
            merged = [renamed.get(x, x) for x in stored]
            leagues = list(dict.fromkeys(merged))
            zero = {*getattr(conf, "no_home", []), *raw["no_home"]}
            out.append(Division(family, b, tuple(stored), tuple(merged), tuple(leagues),
                                tuple(x for x in leagues if x not in top),
                                tuple(x for x in leagues if x in zero)))  # fmt: skip
    return out


def digest() -> str:
    """This config, gate and code, and the family configs the scopes come from."""
    fams = yaml.safe_load(Path(FILE).read_text())["tier2"]
    files = [FILE, GATE_FILE, CODE,
             *(importlib.import_module(f"adatta.eval.{f}").FILE for f in fams)]  # fmt: skip
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def annotate(df: pl.DataFrame, d: Division, lag_hours: float) -> pl.DataFrame:
    """`target` (the second division) and `available_at`: kickoff + the lag for every row."""
    merge = {a: b for a, b in zip(d.stored, d.merged, strict=True) if a != b}
    if merge:
        df = df.with_columns(pl.col("league_id").replace(merge))
    return df.with_columns(target=pl.col("league_id").is_in(d.second),
                           available_at=pl.col("kickoff") + timedelta(hours=lag_hours))  # fmt: skip


def load_matches(session: Session, d: Division, lag_hours: float) -> pl.DataFrame:
    """The family's rows in scope with a known 90-minute score, on this module's availability."""
    kept, _ = c2.scope(harness.finished_rows(session, list(d.stored)), family_config(d.family))
    df, _ = harness.split_known(harness.dedupe(kept))
    return annotate(df, d, lag_hours)


def as_division(df: pl.DataFrame, d: Division) -> pl.DataFrame:
    """Regional groups under the division's first id."""
    lg = pl.col("league_id")
    return df.with_columns(league_id=pl.when(lg.is_in(d.second)).then(d.id).otherwise(lg))


def config(g: dict[str, Any]) -> harness.EvalConfig:
    from adatta.eval import c2_serve

    return harness.load_config().model_copy(
        update={"max_goals": g["max_goals"], "refit_every_days": c2_serve.EVERY_DAYS}
    )


def predictions(df: pl.DataFrame, d: Division, cfg: harness.EvalConfig, seasons: list[int],
                holdout: harness.HoldoutKey | None = None) -> pl.DataFrame:  # fmt: skip
    """Phase 1a and both baselines on the weekly plan, one row per match x model."""
    sel = cfg.phase1a_selected
    zero = [i for i, lg in enumerate(d.leagues) if lg in d.no_home]
    fit = shared_grounds.without_home(zero) if zero else None
    pred = harness.walk_forward(df, list(d.leagues), cfg, sel.half_life_days, seasons,
                                harness.MODELS, sel.team_prior_sd, holdout=holdout,
                                fit=fit)  # fmt: skip
    return as_division(pred, d) if pred.height else pred


# ------------------------------------------------------------------------------- the checks


def _against(p: pl.DataFrame, metric: str, model: str, other: str) -> dict[str, float]:
    """The paired difference relative to `other`'s mean, and the smallest gain it could find."""
    r = harness.paired(p, metric, model, other)
    base = float(p.filter(pl.col("model") == other)[metric].mean())  # type: ignore[arg-type]
    sd = (r["hi"] - r["lo"]) / (2 * 1.96) * float(np.sqrt(r["n"]))
    return {"n": int(r["n"]), "rel": r["mean_diff"] / base, "lo": r["lo"] / base,
            "hi": r["hi"] / base, "sd": sd / base,
            "detectable": 2.8 * sd / base / float(np.sqrt(r["n"]))}  # fmt: skip


def _warm(pred: pl.DataFrame) -> pl.DataFrame:
    return pred.filter(~pl.col("cold_start"))


def dev_verdict(pred: pl.DataFrame, g: dict[str, Any], holdout_warm: int) -> dict[str, Any]:
    """One division on dev: 1X2 log loss under both baselines, and the matrices' tail."""
    p, model = _warm(pred), g["model"]
    bar = {b: _against(p, "1X2:log_loss", model, b) for b in g["dev_baselines"]}
    tail = float(pred.filter(pl.col("model") == model)["tail_mass"].max())  # type: ignore[arg-type]
    base = bar[g["comparator"]]
    return {"n": base["n"], "baselines": bar, "tail": tail, "holdout_warm": holdout_warm,
            "detectable_on_holdout": 2.8 * base["sd"] / float(np.sqrt(max(holdout_warm, 1))),
            "pass": all(x["rel"] < 0 for x in bar.values()) and tail < g["max_tail"]}  # fmt: skip


def holdout_verdict(pred: pl.DataFrame, g: dict[str, Any]) -> dict[str, Any]:
    """One division on the holdout (config/tier2_gate.yml)."""
    p, model, comp = _warm(pred), g["model"], g["comparator"]
    checks: list[dict[str, Any]] = []
    for m in g["metrics"]:
        r = _against(p, m, model, comp)
        checks.append({"check": m, **r, "pass": r["hi"] < 0})
    cols = ["p_home", "p_draw", "p_away"]
    a = p.filter(pl.col("model") == model).sort("match_id")
    b = p.filter(pl.col("model") == comp).sort("match_id")
    if a["match_id"].to_list() != b["match_id"].to_list():
        raise ValueError("the model and its base rates cover different matches")
    y = a.select(pl.when(pl.col("hg") > pl.col("ag")).then(0)
                 .when(pl.col("hg") == pl.col("ag")).then(1).otherwise(2)
                 .cast(pl.Int64)).to_series().to_numpy()  # fmt: skip
    for name, c in check_1x2(a.select(cols).to_numpy(), b.select(cols).to_numpy(), y,
                             baseline=True).items():  # fmt: skip
        checks.append({"check": f"calibration {name}", "line": line(c),
                       "pass": c.spread_ok and c.level_ok})  # fmt: skip
    markets = {}
    for m in g["market_metrics"]:
        r = _against(p, m, model, comp)
        markets[m] = {**r, "served": r["rel"] <= g["max_market_rel_worse"]}
    return {"n": a.height, "checks": checks, "markets": markets,
            "pass": all(c["pass"] for c in checks)}  # fmt: skip


# --------------------------------------------------------------------------------- the runs


def _work(job: tuple[Division, list[int], harness.HoldoutKey | None]) -> dict[str, Any]:
    d, seasons, key = job
    from adatta.db.session import get_session

    cfg = config(gate())
    with get_session() as s:
        df = load_matches(s, d, cfg.result_available_after_hours)
        s.rollback()
    c = p6b.counts(as_division(df, d), d.id, cfg)
    t = time.monotonic()
    pred = predictions(df, d, cfg, seasons, key)
    rows = df.select("match_id", "hg", "ag").sort("match_id").write_csv().encode()
    return {"division": d, "pred": pred, "counts": c, "seconds": time.monotonic() - t,
            "data": hashlib.sha256(rows).hexdigest()}  # fmt: skip


def _all(ds: Sequence[Division], seasons: list[int],
         key: harness.HoldoutKey | None = None) -> list[dict[str, Any]]:  # fmt: skip
    out = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for r in ex.map(_work, [(d, seasons, key) for d in ds]):
            print(
                f"{r['division'].family}/{r['division'].bundle}: {r['seconds']:.0f} s", flush=True
            )
            out.append(r)
    return out


def manifest(run: str, got: Sequence[dict[str, Any]], seasons: Sequence[int]) -> dict[str, Any]:
    import platform
    from importlib.metadata import version

    from adatta.eval.baseline import _git_sha

    data = hashlib.sha256("".join(r["data"] for r in got).encode()).hexdigest()
    return {"run": run, "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "code_sha": _git_sha(), "config": digest(), "seasons": list(seasons), "seed": 0,
            "data": data, "gate": gate(), "python": platform.python_version(),
            "versions": {p: version(p) for p in ("numpy", "polars", "scipy")}}  # fmt: skip


def _run(store: Any, window: str, run: str, out: Path) -> dict[str, Any]:
    from adatta.adapters.storage import try_get
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    g, ds = gate(), divisions()
    stored = f"{PREFIX}/{window}.json"
    if try_get(store, stored) is not None:
        raise SystemExit(f"{window} has been judged already ({stored}); it is read once")
    key, seasons = None, g["dev_seasons"]
    if window == "holdout":
        raw = try_get(store, f"{PREFIX}/dev.json")
        passed = json.loads(raw)["passed"] if raw is not None else []
        ds = [d for d in ds if d.id in passed]
        if not ds:
            raise SystemExit("the holdout opens only for divisions that passed dev (D152)")
        ho.claim(store, run, MODEL_NAME, _git_sha(), g["opening"])
        key, seasons = ho.unlock(store, run, MODEL_NAME, g["opening"]), g["holdout_seasons"]
    got = _all(ds, seasons, key)
    verdicts = {}
    for r in got:
        d = r["division"]
        v = (dev_verdict(r["pred"], g, r["counts"]["holdout_warm"]) if window == "dev"
             else holdout_verdict(r["pred"], g))  # fmt: skip
        verdicts[d.id] = {"family": d.family, "bundle": d.bundle, **v}
    pred = pl.concat([r["pred"] for r in got], how="diagonal_relaxed")
    buf = io.BytesIO()
    pred.write_parquet(buf)
    rep = {"window": window, "verdicts": verdicts,
           "passed": sorted(k for k, v in verdicts.items() if v["pass"]),
           "failed": sorted(k for k, v in verdicts.items() if not v["pass"]),
           "pooled (reported)": {m: _against(_warm(pred), m, g["model"], g["comparator"])
                                 for m in (*g["metrics"], *g["market_metrics"])},
           "manifest": manifest(run, got, seasons)}  # fmt: skip
    store.put(f"{PREFIX}/{run}/{window}.parquet", buf.getvalue())  # match level: the store only
    store.put(stored, json.dumps(rep).encode())
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{window}.json").write_text(json.dumps(rep, indent=1))
    return rep


def show(rep: dict[str, Any]) -> list[str]:
    n = len(rep["verdicts"])
    out = [f"{rep['window']}: {len(rep['passed'])} of {n} divisions pass"]
    for k, v in rep["verdicts"].items():
        head = f"  {'pass' if v['pass'] else 'FAIL'}  {v['bundle']} {k} (n {v['n']})"
        if rep["window"] == "dev":
            b = v["baselines"]
            out.append(f"{head}: {b['base_rate']['rel']:+.2%} vs base rates, "
                       f"{b['league_poisson']['rel']:+.2%} vs Poisson; detectable on the holdout "
                       f"{v['detectable_on_holdout']:.1%}; tail {v['tail']:.1e}")  # fmt: skip
            continue
        ll = v["checks"][0]
        why = [c["check"] for c in v["checks"] if not c["pass"]]
        held = [m for m, x in v["markets"].items() if not x["served"]]
        out.append(f"{head}: {ll['rel']:+.2%} [{ll['lo']:+.2%}, {ll['hi']:+.2%}]"
                   f"{'; failed ' + ', '.join(why) if why else ''}"
                   f"{'; withheld ' + ', '.join(held) if v['pass'] and held else ''}")  # fmt: skip
    out += [f"  pooled (reported) {m}: {r['rel']:+.2%} [{r['lo']:+.2%}, {r['hi']:+.2%}]"
            for m, r in rep["pooled (reported)"].items()]  # fmt: skip
    return out


def record(session: Session, rep: dict[str, Any], dev: dict[str, Any],
           git_commit: str = "unknown") -> list[Any]:  # fmt: skip
    """One `phase1a_tier2_<id>` row per judged division, `champion` or `rejected`. A division
    already recorded is left as it is. Nothing is served by this alone."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    have = set(session.scalars(select(MR.model_name).where(MR.component == PREFIX)))
    out = []
    for lg, v in sorted(rep["verdicts"].items(), key=lambda x: int(x[0])):
        name = f"{MODEL_NAME}_{int(lg)}"
        if name in have:
            continue
        status = "champion" if v["pass"] else "rejected"
        served = [m for m, x in v["markets"].items() if x["served"]] if v["pass"] else []
        row = MR(
            model_name=name, component=PREFIX, status=status, created_at=datetime.now(UTC),
            as_of=None, window="holdout", git_commit=git_commit, config_hash=digest(),
            lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash=rep["manifest"]["data"],
            seed=0, backtest_scores={"holdout": v, "dev_bar": dev["verdicts"].get(str(lg))},
            manifest={"run": rep["manifest"]["run"], "opening": gate()["opening"],
                      "league_id": str(int(lg)), "decision": "D152", "verdict": status,
                      "markets_served": served,
                      "reasons": [c["check"] for c in v["checks"] if not c["pass"]]},
        )  # fmt: skip
        session.add(row)
        out.append(row)
    session.flush()
    return out


def prepare(session: Session, out: Path) -> dict[str, Any]:
    """Counts (check (b)) and D109's shared-ground rule on 2019-2023. No score is read."""
    g = gate()
    cfg = config(g)
    lo, hi = p6b.GROUND_SEASONS
    res: dict[str, Any] = {}
    for d in divisions():
        df = load_matches(session, d, cfg.result_available_after_hours)
        c = p6b.counts(as_division(df, d), d.id, cfg)
        rows = shared_grounds.with_grounds(session, df.filter(
            pl.col("season").is_between(lo, hi) & pl.col("target")))  # fmt: skip
        r = {"family": d.family, "bundle": d.bundle, "ids": d.second, **c,
             "pass": len(c["scored_dev_seasons"]) >= g["min_dev_seasons"]
             and c["holdout_warm"] >= g["min_holdout_warm"],
             "grounds": {lg: p6b.ground_table(rows.filter(pl.col("league_id") == lg))
                         for lg in d.second},
             "no_home": d.no_home}  # fmt: skip
        res[str(d.id)] = r
    session.rollback()
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare.json").write_text(json.dumps(res, indent=1))
    short = [k for k, r in res.items() if not r["pass"]]
    shared = {lg: round(t["shared"], 2) for r in res.values() for lg, t in r["grounds"].items()
              if t["no_home"]}  # fmt: skip
    print(
        f"{len(res)} divisions; {sum(r['holdout_warm'] for r in res.values())} warm holdout "
        f"matches; short of matches: {short or 'none'}; shared grounds: {shared or 'none'}"
    )
    return res


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.tier2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("prepare", "counts, grounds and a rehearsal; judges nothing"),
                       ("dev", "judge dev, once"), ("holdout", "judge the holdout, once"),
                       ("record", "model_run rows from the stored verdict")):  # fmt: skip
        p = sub.add_parser(name, help=text)
        p.add_argument("--out", default="reports/tier2")
        if name == "prepare":
            text = f"time these bundles on {REHEARSAL}, which no window judges"
            p.add_argument("--rehearse", nargs="*", default=[], metavar="BUNDLE", help=text)
        if name == "holdout":
            p.add_argument("--run-id", help="finish a holdout run that stopped before its verdict")
    args = ap.parse_args(argv)

    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    if args.cmd == "prepare":
        with get_session() as s:
            prepare(s, Path(args.out))
        ds = [d for d in divisions() if d.bundle in args.rehearse]
        for r in _all(ds, [REHEARSAL]) if ds else []:
            if r["pred"].is_empty():
                print(f"rehearsal {r['division'].bundle}: no {REHEARSAL} season")
                continue
            n, tail = r["pred"].height // len(harness.MODELS), r["pred"]["tail_mass"].max()
            print(f"rehearsal {r['division'].bundle} {REHEARSAL}: {n} matches, tail {tail:.1e}")
        return
    store = make_store(get_settings())
    if args.cmd == "record":
        raw, dev = (try_get(store, f"{PREFIX}/{w}.json") for w in ("holdout", "dev"))
        if raw is None or dev is None:
            raise SystemExit("no holdout verdict stored")
        with get_session() as s:
            rows = record(s, json.loads(raw), json.loads(dev), _git_sha())
            s.commit()
            print([(r.model_name, r.status) for r in rows])
        return
    run = getattr(args, "run_id", None) or f"{args.cmd}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    print("\n".join(show(_run(store, args.cmd, run, Path(args.out)))))


if __name__ == "__main__":
    main()
