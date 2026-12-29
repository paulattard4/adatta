"""D170: O3 judged now, on the fresh window (docs/BEYOND_LEAGUES_PLAN.md "O3 judged now";
register O61; config/c2_fresh_gate.yml).

The full model (the production spec, unchanged from the c2 holdout) against Phase 1a on each
of the eight C2 top flights alone, on their 2026/27 matches, at two looks. Run on GitHub
(`.github/workflows/c2_fresh.yml`) in stages:

- `claim`: the due look, once: refuses on a Monday, records the look as claimed by this run
  id before any score, with the leagues still open;
- `refit`: one bundle's weekly refits up to the look's end, in parts (`backtest.run`,
  unchanged), targets kicking off before the look's end; stored in the private bucket;
- `failing`: the refits failing the gates, in chunks for the redo (D128, as D166);
- `redo`: those refits once at 4,000 draws and target_accept 0.99;
- `judge`: Phase 1a on the same plan (`backtest.phase1a_on_grid`, unchanged), the
  league-by-league verdict at the look's interval, stored once; metrics only in the log.

The repo is public: logs and the verdict carry metrics only; match-level parts stay in the
bucket.
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import looks

GATE_FILE = "config/c2_fresh_gate.yml"
LEDGER = "fresh/d170"
OUT = Path("reports/c2_fresh")
REFERENCE = "dixon_coles"  # Phase 1a's model name on the walk-forward grid
KEY = ("match_id", "as_of")
SCORES = ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "BTTS:log_loss", "total:crps")
PROBS = ("p_home", "p_draw", "p_away", "p_over25")
REDO_CHUNK = 6  # redone refits per job, as D166


# -------------------------------------------------------------------------------- the gate


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["c2_fresh"]
    gate["league_gate"] = yaml.safe_load(Path(gate["gate"]).read_text())["c2_league_gate"]
    return gate


def gate_looks(gate: dict[str, Any]) -> list[looks.Look]:
    return looks.load_looks({"looks": gate["looks"]})


def top_flights() -> dict[int, str]:
    """Top flight -> its C2 bundle (the bundle's first league)."""
    from adatta.eval import c2

    return {int(lg[0]): b for b, lg in c2.load_config().bundles.items()}


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(UTC)


def _json(store: RawStore, key: str) -> dict[str, Any] | None:
    raw = try_get(store, key)
    return None if raw is None else dict(json.loads(raw))


def due(gate: dict[str, Any], store: RawStore, now: datetime | None,
        ) -> tuple[looks.Look, list[int]]:  # fmt: skip
    """The look to claim and the top flights still open (not passed at an earlier look).
    With `now` None, the next look whatever its date (counts only)."""
    tops = sorted(int(x) for x in gate["league_gate"]["top_flights"])
    passed: set[int] = set()
    for lk in gate_looks(gate):
        if _json(store, f"{LEDGER}/{lk.name}/claim.json") is not None:
            v = _json(store, f"{LEDGER}/{lk.name}/verdict.json")
            if v is None:
                raise SystemExit(f"look {lk.name} was claimed but has no verdict: a technical "
                                 "failure, reported to the owner, not re-run")  # fmt: skip
            passed |= {int(x) for x in v["passed"]}
            continue
        if now is not None and now < lk.opens_after:
            raise SystemExit(f"look {lk.name} is read once, after "
                             f"{lk.opens_after.date().isoformat()}")  # fmt: skip
        return lk, [t for t in tops if t not in passed]
    raise SystemExit("every look was read; the fresh window is never re-judged")


def claim(store: RawStore, run_id: str, commit: str, now: datetime | None = None
          ) -> dict[str, Any]:  # fmt: skip
    """Claims the due look for `run_id`, before any score."""
    now = _now(now)
    if now.weekday() == 0:
        raise SystemExit("not on a Monday (the refit day): claim on another day")
    gate = load_gate()
    lk, open_ = due(gate, store, now)
    if not open_:
        raise SystemExit("no top flight is left to judge")
    body = {"decision": gate["decision"], "register": gate["register"], "look": lk.name,
            "run_id": str(run_id), "commit": commit, "claimed_at": now.isoformat(),
            "open": open_, "interval": lk.interval}  # fmt: skip
    store.put(f"{LEDGER}/{lk.name}/claim.json", json.dumps(body).encode())
    return body


def claimed(store: RawStore, run_id: str) -> tuple[looks.Look, list[int]]:
    """The look `run_id` claimed and its open top flights; refuses any other run."""
    gate = load_gate()
    for lk in gate_looks(gate):
        c = _json(store, f"{LEDGER}/{lk.name}/claim.json")
        if c is None:
            break
        if c["run_id"] == str(run_id):
            if _json(store, f"{LEDGER}/{lk.name}/verdict.json") is not None:
                raise SystemExit(f"look {lk.name} already has its verdict: never re-judged")
            return lk, [int(x) for x in c["open"]]
    raise SystemExit(f"run {run_id} holds no open claim of the fresh window")


# ------------------------------------------------------------------------------- the refits


def trim(pred: pl.DataFrame, final_by: datetime) -> pl.DataFrame:
    """The targets inside the look: kicking off, and forecast, before its end."""
    return pred.filter((pl.col("kickoff") < final_by) & (pl.col("as_of") < final_by))


def plan_dates(df: pl.DataFrame, cfg: Any, season: int, every_days: int,
               final_by: datetime) -> list[str]:  # fmt: skip
    """The refit dates (YYYY-MM-DD) of the season's weekly plan before the look's end."""
    from adatta.eval import harness

    plan = harness.refit_plan(df, cfg, [season], every_days, None)
    return [a.date().isoformat() for a, _, _ in plan if a < final_by]


def _part_key(look: str, run_id: str, model: str, bundle: str, part: tuple[int, int]) -> str:
    from adatta.model import backtest as bt

    return f"{LEDGER}/{look}/parts/{run_id}/{model}_{bundle}{bt.part_suffix(part)}.parquet"


def _redo_key(look: str, run_id: str, model: str, bundle: str, tag: str) -> str:
    return f"{LEDGER}/{look}/redo/{run_id}/{model}_{bundle}_{tag}.parquet"


def _fit(bundle: str, final_by: datetime, season: int, store: RawStore, part: tuple[int, int],
         only: frozenset[str] | None, redo: dict[str, Any] | None) -> pl.DataFrame:  # fmt: skip
    from adatta.eval import c2, harness
    from adatta.model import backtest as bt

    cfg = harness.load_config()
    spec = bt.production_spec(cfg)
    if redo is not None:
        spec = replace(spec, draws=int(redo["redo_draws"]),
                       target_accept=float(redo["redo_target_accept"]))  # fmt: skip
    leagues = c2.leagues_of(bundle, cfg.bundles)
    df = bt._load(leagues, spec.xg, spec.manager)
    if only is None:
        only = frozenset(plan_dates(df, cfg, season, spec.every_days, final_by))
    if not only:
        raise SystemExit(f"{bundle}: no refit before {final_by.date().isoformat()}")
    pred = bt.run(df, leagues, bundle, cfg, [season], spec, store, part=part, only=only)
    return trim(pred, final_by)


def refit(bundle: str, part: tuple[int, int], run_id: str, store: RawStore) -> str | None:
    """One part of a bundle's refits for the claimed look; None if its top flight is closed."""
    from adatta.eval import harness
    from adatta.model import backtest as bt

    gate = load_gate()
    lk, open_ = claimed(store, run_id)
    tops = {b: t for t, b in top_flights().items()}
    if tops[bundle] not in open_:
        print(f"{bundle}: closed at an earlier look, nothing to fit")
        return None
    assert lk.final_by is not None
    pred = _fit(bundle, lk.final_by, int(gate["season"]), store, part, None, None)
    model = bt.production_spec(harness.load_config()).model_name
    buf = io.BytesIO()
    pred.write_parquet(buf)
    key = _part_key(lk.name, run_id, model, bundle, part)
    store.put(key, buf.getvalue())
    warm = pred.filter(~pl.col("cold_start"))
    print(
        f"{bundle} part {part[0]}/{part[1]}: {pred.height} targets ({warm.height} warm), "
        f"{pred['as_of'].n_unique()} refits -> {key}"
    )  # counts only, no score
    return key


def refits(df: pl.DataFrame) -> pl.DataFrame:
    """One row per refit with its diagnostics."""
    cols = [c for c in df.columns if c.startswith("refit_")]
    return df.group_by("as_of").agg(pl.col(cols).first()).sort("as_of")


def gates_ok(r: pl.DataFrame) -> pl.Series:
    from adatta.model import diagnostics as dg

    return ((r["refit_rhat_max"] <= dg.RHAT_MAX) & (r["refit_ess_bulk_min"] >= dg.ESS_MIN)
            & (r["refit_ess_tail_min"] >= dg.ESS_MIN)
            & (r["refit_divergences"] <= dg.DIVERGENCES_MAX))  # fmt: skip


def _fetch(store: RawStore, key: str) -> pl.DataFrame:
    raw = try_get(store, key)
    if raw is None:
        raise SystemExit(f"missing {key}")
    return pl.read_parquet(io.BytesIO(raw))


def bundle_parts(store: RawStore, look: str, run_id: str, model: str, bundle: str,
                 parts: list[tuple[int, int]]) -> pl.DataFrame:  # fmt: skip
    got = pl.concat([_fetch(store, _part_key(look, run_id, model, bundle, p)) for p in parts],
                    how="diagonal_relaxed")  # fmt: skip
    if got.select(KEY).is_duplicated().any():
        raise SystemExit(f"{bundle}: a target appears in more than one part")
    return got


def redo_plan(store: RawStore, run_id: str, parts: list[tuple[int, int]],
              chunk: int = REDO_CHUNK) -> list[dict[str, Any]]:  # fmt: skip
    """One entry per redo job: bundle, tag and its as-of dates. Deterministic from the stored
    parts, so the judge rebuilds it to find every redone piece."""
    from adatta.eval import harness
    from adatta.model import backtest as bt

    lk, open_ = claimed(store, run_id)
    model = bt.production_spec(harness.load_config()).model_name
    out = []
    for top, b in sorted(top_flights().items()):
        if top not in open_:
            continue
        r = refits(bundle_parts(store, lk.name, run_id, model, b, parts))
        dates = [d.date().isoformat() for d in r.filter(~gates_ok(r))["as_of"].to_list()]
        for k in range(0, len(dates), chunk):
            out.append({"bundle": b, "tag": f"redo{k // chunk}",
                        "only": ",".join(dates[k:k + chunk])})  # fmt: skip
    return out


def redo(bundle: str, tag: str, only: str, run_id: str, store: RawStore) -> str:
    from adatta.eval import harness
    from adatta.model import backtest as bt

    gate = load_gate()
    lk, _ = claimed(store, run_id)
    assert lk.final_by is not None
    pred = _fit(bundle, lk.final_by, int(gate["season"]), store, (0, 1),
                frozenset(only.split(",")), gate)  # fmt: skip
    model = bt.production_spec(harness.load_config()).model_name
    buf = io.BytesIO()
    pred.write_parquet(buf)
    key = _redo_key(lk.name, run_id, model, bundle, tag)
    store.put(key, buf.getvalue())
    print(f"{bundle} {tag}: {pred['as_of'].n_unique()} refits redone -> {key}")
    return key


def merge_redo(base: pl.DataFrame, new: pl.DataFrame, dates: set[str], label: str
               ) -> pl.DataFrame:  # fmt: skip
    """The base rows with the redone refits' rows in their place; the same targets each."""
    day = pl.col("as_of").dt.date().cast(pl.Utf8)
    got = set(new.select(day.alias("d"))["d"].to_list())
    if got != dates:
        raise SystemExit(f"{label}: redo has refits {sorted(got)}, wanted {sorted(dates)}")
    old = base.filter(day.is_in(list(dates)))
    if not old.select(KEY).sort(KEY).equals(new.select(KEY).sort(KEY)):
        raise SystemExit(f"{label}: the redone refits score other targets than the first fits")
    kept = base.filter(~day.is_in(list(dates))).with_columns(redone=pl.lit(False))
    return pl.concat([kept, new.with_columns(redone=pl.lit(True))], how="diagonal_relaxed")


# -------------------------------------------------------------------------------- the judge


def _paired(ch: np.ndarray, ref: np.ndarray, z: float) -> dict[str, float]:
    d = ch - ref
    n = len(d)
    base = float(ref.mean())
    mean = float(d.mean())
    half = z * float(d.std(ddof=1)) / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "rel": mean / base, "rel_lo": (mean - half) / base,
            "rel_hi": (mean + half) / base}  # fmt: skip


def _hits(j: pl.DataFrame) -> dict[str, np.ndarray]:
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    return {"p_home": (hg > ag).astype(float), "p_draw": (hg == ag).astype(float),
            "p_away": (hg < ag).astype(float), "p_over25": (hg + ag > 2).astype(float)}  # fmt: skip


def noise_floor(p: np.ndarray, sims: int, quantile: float, seed: int = 20261229
                ) -> dict[str, float]:  # fmt: skip
    """Per 1X2 outcome, the `quantile` of the ECE when outcomes are drawn from `p` (n x 3)."""
    from adatta.eval import phase2

    rng = np.random.default_rng(seed)
    cum = p.cumsum(axis=1)
    got: list[list[float]] = [[], [], []]
    for _ in range(sims):
        ys = (rng.random(len(p))[:, None] > cum).sum(axis=1)
        for k in range(3):
            got[k].append(phase2.ece(p[:, k], (ys == k).astype(float)))
    return {name: float(np.quantile(got[k], quantile))
            for k, name in enumerate(("p_home", "p_draw", "p_away"))}  # fmt: skip


def league_verdict(j: pl.DataFrame, bundle_refits: pl.DataFrame, gate: dict[str, Any],
                   z: float) -> dict[str, Any]:  # fmt: skip
    """One top flight: `j` its warm targets with the full model's columns and Phase 1a's
    (suffix `_p`), `bundle_refits` its bundle's refits after the redo."""
    from adatta.eval import phase2

    lg = gate["league_gate"]
    margin, tol = float(lg["margin"]), float(lg["ece_2t_tolerance"])
    if j.height == 0:
        return {"n": 0, "pass": False, "routes": [], "failed": ["no warm match"]}
    m = {s: _paired(j[s].to_numpy(), j[f"{s}_p"].to_numpy(), z) for s in SCORES}
    hits = _hits(j)
    ece = {c: phase2.ece(j[c].to_numpy(), hits[c]) for c in PROBS}
    ece_p = {c: phase2.ece(j[f"{c}_p"].to_numpy(), hits[c]) for c in PROBS}
    ll, rps, ou, crps = (m["1X2:log_loss"], m["1X2:rps"], m["OU2.5:log_loss"],
                         m["total:crps"])  # fmt: skip
    routes = {
        "1": ll["rel_hi"] < 0 and rps["rel_hi"] < 0,
        "2": ll["rel"] < 0 and rps["rel"] < 0 and ll["rel_hi"] < margin and rps["rel_hi"] < margin,
        "2T": crps["rel"] < 0
        and ou["rel"] < 0
        and crps["rel_hi"] < margin
        and ou["rel_hi"] < margin
        and ll["rel"] <= 0
        and rps["rel"] <= 0
        and all(ece[c] - ece_p[c] <= tol for c in PROBS),
    }
    routes = {k: bool(v) for k, v in routes.items() if k in {str(x) for x in lg["routes"]}}
    p = j.select("p_home", "p_draw", "p_away").to_numpy()
    floor = noise_floor(p, int(gate["ece_sims"]), float(gate["ece_quantile"]))
    seg = {s: m[s]["rel"] <= float(lg["max_segment_rel_worse"]) for s in lg["segment_metrics"]}
    r = bundle_refits
    bad_fit = int((~gates_ok(r)).sum()) if r.height else 0
    slow = int((r["refit_fit_s"].fill_null(0) > float(gate["runtime_max_s"])).sum()) \
        if r.height and "refit_fit_s" in r.columns else 0  # fmt: skip
    safe = {
        "segments": all(seg.values()),
        "ece": all(ece[c] <= floor[c] for c in ("p_home", "p_draw", "p_away")),
        "inference": r.height > 0 and bad_fit == 0,
        "runtime": slow == 0,
    }
    passed = [k for k, v in routes.items() if v]
    failed = ([] if passed else ["no route"]) + [k for k, v in safe.items() if not v]
    return {
        "n": j.height, "metrics": m, "ece": ece, "ece_phase1a": ece_p, "ece_floor": floor,
        "segments": seg, "refits": r.height, "refits_failing": bad_fit, "refits_slow": slow,
        "routes": passed, "safeguards": safe, "pass": bool(passed) and all(safe.values()),
        "failed": failed,
    }  # fmt: skip


def pair(ch: pl.DataFrame, ref: pl.DataFrame, label: str) -> pl.DataFrame:
    """The full model's and Phase 1a's targets side by side; the same pairs or no verdict."""
    if ch.height != ref.height or not ch.select(KEY).sort(KEY).equals(ref.select(KEY).sort(KEY)):
        raise SystemExit(f"{label}: the full model has {ch.height} targets, Phase 1a "
                         f"{ref.height}, not the same pairs: no verdict")  # fmt: skip
    keep = [*KEY, "league_id", "hg", "ag", "cold_start", *PROBS, *SCORES]
    j = ch.select(keep).join(ref.select([*KEY, "cold_start", *PROBS, *SCORES]), on=KEY,
                             suffix="_p")  # fmt: skip
    if not (j["cold_start"] == j["cold_start_p"]).all():
        raise SystemExit(f"{label}: the two disagree on which targets are warm")
    return j


def judge(run_id: str, parts: list[tuple[int, int]], store: RawStore, out: Path = OUT,
          now: datetime | None = None) -> dict[str, Any]:  # fmt: skip
    """Phase 1a on the same plan and the verdict per open top flight, stored once."""
    from adatta.eval import c2, harness
    from adatta.model import backtest as bt

    now = _now(now)
    if now.weekday() == 0:
        raise SystemExit("the judge does not land on a Monday")
    gate = load_gate()
    lk, open_ = claimed(store, run_id)
    assert lk.final_by is not None
    cfg = harness.load_config()
    spec = bt.production_spec(cfg)
    plan = redo_plan(store, run_id, parts)
    season = int(gate["season"])
    res: dict[str, Any] = {"decision": gate["decision"], "register": gate["register"],
                           "look": lk.name, "interval": lk.interval, "z": lk.z,
                           "final_by": lk.final_by.isoformat(), "run_id": str(run_id),
                           "judged_at": now.isoformat(), "leagues": {}}  # fmt: skip
    for top, b in sorted(top_flights().items()):
        if top not in open_:
            continue
        ch = bundle_parts(store, lk.name, run_id, spec.model_name, b, parts)
        mine = [e for e in plan if e["bundle"] == b]
        if mine:
            new = pl.concat([_fetch(store, _redo_key(lk.name, run_id, spec.model_name, b,
                                                     e["tag"])) for e in mine],
                            how="diagonal_relaxed")  # fmt: skip
            ch = merge_redo(ch, new, {d for e in mine for d in e["only"].split(",")}, b)
        leagues = c2.leagues_of(b, cfg.bundles)
        a = bt.phase1a_on_grid(bt._load(leagues), leagues, bt.scoring_config(cfg, b),
                               [season], spec.every_days)  # fmt: skip
        dates = {d.date().isoformat() for d in ch["as_of"].unique().to_list()}
        a = trim(a, lk.final_by).filter(pl.col("as_of").dt.date().cast(pl.Utf8).is_in(list(dates)))
        j = pair(ch, a, b)
        warm = j.filter((~pl.col("cold_start")) & (pl.col("league_id") == top))
        v = league_verdict(warm, refits(ch), gate, lk.z)
        v["bundle"] = b
        v["redone"] = sum(len(e["only"].split(",")) for e in mine)
        res["leagues"][str(top)] = v
        print(
            f"{b} ({top}): n {v['n']}, routes {v['routes'] or '-'}, "
            f"{'PASS' if v['pass'] else 'fail: ' + ', '.join(v['failed'])}",
            flush=True,
        )
    res["passed"] = sorted(int(t) for t, v in res["leagues"].items() if v["pass"])
    res["failed"] = sorted(int(t) for t, v in res["leagues"].items() if not v["pass"])
    body = json.dumps(res, indent=2, default=str)
    store.put(f"{LEDGER}/{lk.name}/verdict.json", body.encode())
    d = out / lk.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "verdict.json").write_text(body)
    return res


def lines(res: dict[str, Any]) -> list[str]:
    """Metrics only, for the job summary."""
    out = [f"## D170 {res['look']} ({100 * res['interval']:.2f}%), kickoffs before "
           f"{res['final_by'][:10]}: passed {res['passed'] or 'none'}", "",
           "| league | n | 1X2 log loss | RPS | OU2.5 | total CRPS | routes | result |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip

    def f(x: dict[str, float]) -> str:
        return f"{100 * x['rel']:+.2f}% [{100 * x['rel_lo']:+.2f}, {100 * x['rel_hi']:+.2f}]"

    for t, v in res["leagues"].items():
        if not v["n"]:
            out.append(f"| {t} | 0 | | | | | | fail: no warm match |")
            continue
        mm = v["metrics"]
        out.append(f"| {t} | {v['n']} | {f(mm['1X2:log_loss'])} | {f(mm['1X2:rps'])} | "
                   f"{f(mm['OU2.5:log_loss'])} | {f(mm['total:crps'])} | "
                   f"{', '.join(v['routes']) or '-'} | "
                   f"{'pass' if v['pass'] else 'fail: ' + ', '.join(v['failed'])} |")  # fmt: skip
    return out


# ---------------------------------------------------------------------------------- counts


def counts(store: RawStore | None = None) -> dict[str, Any]:
    """The next look's size: warm-eligible targets and refits per top flight (no score)."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import c2, harness
    from adatta.model import backtest as bt

    store = store if store is not None else make_store(get_settings())
    gate = load_gate()
    lk, open_ = due(gate, store, None)
    assert lk.final_by is not None
    cfg = harness.load_config()
    spec = bt.production_spec(cfg)
    season = int(gate["season"])
    res: dict[str, Any] = {"look": lk.name, "final_by": lk.final_by.isoformat(), "leagues": {}}
    for top, b in sorted(top_flights().items()):
        if top not in open_:
            continue
        leagues = c2.leagues_of(b, cfg.bundles)
        df = bt._load(leagues, spec.xg, spec.manager)
        dates = plan_dates(df, cfg, season, spec.every_days, lk.final_by)
        tg = df.filter((pl.col("league_id") == top) & (pl.col("season") == season)
                       & (pl.col("kickoff") < lk.final_by))  # fmt: skip
        res["leagues"][str(top)] = {"bundle": b, "targets": tg.height, "refits": len(dates)}
    return res


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    ap = argparse.ArgumentParser(prog="python -m adatta.eval.c2_fresh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("claim")
    c.add_argument("--run-id", required=True)
    c.add_argument("--commit", required=True)
    r = sub.add_parser("refit")
    r.add_argument("--run-id", required=True)
    r.add_argument("--bundle", required=True)
    r.add_argument("--part", default="0/1")
    f = sub.add_parser("failing")
    f.add_argument("--run-id", required=True)
    f.add_argument("--parts", required=True, help='JSON list, e.g. ["0/2","1/2"]')
    d = sub.add_parser("redo")
    d.add_argument("--run-id", required=True)
    d.add_argument("--bundle", required=True)
    d.add_argument("--tag", required=True)
    d.add_argument("--only", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--run-id", required=True)
    j.add_argument("--parts", required=True)
    sub.add_parser("counts")
    a = ap.parse_args()

    def parts(s: str) -> list[tuple[int, int]]:
        return [(int(x.split("/")[0]), int(x.split("/")[1])) for x in json.loads(s)]

    store = make_store(get_settings())
    if a.cmd == "claim":
        print(json.dumps(claim(store, a.run_id, a.commit), indent=2))
    elif a.cmd == "refit":
        k, n = (int(x) for x in a.part.split("/"))
        refit(a.bundle, (k, n), a.run_id, store)
    elif a.cmd == "failing":
        plan = redo_plan(store, a.run_id, parts(a.parts))
        for e in plan:
            print(f"{e['bundle']} {e['tag']}: {e['only']}")
        print(json.dumps(plan))
    elif a.cmd == "redo":
        redo(a.bundle, a.tag, a.only, a.run_id, store)
    elif a.cmd == "judge":
        print("\n".join(lines(judge(a.run_id, parts(a.parts), store))))
    else:
        print(json.dumps(counts(store), indent=2))


if __name__ == "__main__":
    main()
