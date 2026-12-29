"""D125: the eight C2 top flights with Laplace draws (`adatta.model.laplace`), checked on dev
(docs/PHASE1B_TASKS.md section 11, "B's acceptance").

    python -m adatta.eval.c2_laplace dev     # local, never on a Monday; minutes
    python -m adatta.eval.c2_laplace read --run-id <id>   # O28's live read, once, on read_on
    python -m adatta.eval.c2_laplace holdout --run-id <id>   # D167: O28 on the holdout, once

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
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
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
COMPONENT = "c2_laplace"
SCORED = ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "BTTS:log_loss", "total:crps")

Step = tuple[laplace.Laplace, pl.DataFrame, pl.DataFrame, str, list[int]]


def steps(bundle: str, leagues: list[int], df: pl.DataFrame, seasons: list[int],
          holdout: harness.HoldoutKey | None = None) -> Iterator[Step]:  # fmt: skip
    """Each weekly refit of a bundle with its draws and its warm top-flight targets. Dev
    seasons only, unless a registered holdout read's key is given (D167)."""
    if holdout is None and set(seasons) - set(DEV):
        raise SystemExit(f"dev seasons only: {sorted(set(seasons) - set(DEV))}")
    cfg = c2_live.scoring_config()
    for season in seasons:
        for as_of, tgt, _ in harness.refit_plan(df, cfg, [season], 7, holdout):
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
        out += [_row(r, model, m) for model, m in (("point", point), ("laplace", new))]
    return out


def _row(r: dict[str, Any], model: str, m: Arr) -> dict[str, Any]:
    mk = metrics.markets(m)
    return {"match_id": r["match_id"], "league_id": r["league_id"], "season": r["season"],
            "model": model, "hg": r["hg"], "ag": r["ag"],
            "p_home": float(mk["1X2"][0]), "p_draw": float(mk["1X2"][1]),
            "p_over": float(mk["OU2.5"][0]), "p_btts": float(mk["BTTS"][0]),
            **metrics.score_markets(mk, int(r["hg"]), int(r["ag"]))}  # fmt: skip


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


# ------------------------------------------------------------------------- the live read

LIVE_VERDICT = "c2_laplace/live.json"  # metrics only
OPENING = "c2_laplace_live"
CREDIBLE_ALONE = "credible_alone"  # D164


def eight_level(store: RawStore, gate: dict[str, Any]) -> set[int]:
    """D125 (2) (a): the eight top flights served with D110's level at the read, the leagues
    O17's look judged for group eight if it passed there (D164: a league it dropped stays on
    the point fit); empty if no look passed it."""
    from adatta.eval import goal_level

    for look in (1, 2):
        raw = try_get(store, goal_level.VERDICT.format(look))
        v = json.loads(raw)["verdicts"].get("eight") if raw else None
        if v and v["pass"]:
            return set(v.get("judged_leagues", gate["top_flights"])) & set(gate["top_flights"])
    return set()


def live_frame(session: Session, store: RawStore, gate: dict[str, Any], now: datetime
               ) -> tuple[pl.DataFrame, dict[str, int]]:  # fmt: skip
    """The window's finished in-scope top-flight matches with both arms' T-24h rows, warm, one
    row per match and arm (the dev judge's shape), with D110's level on both arms where it is
    served; and the counts (finished, unpaired, cold, levelled), none imputed."""
    from adatta.eval import goal_level as gle
    from adatta.model import backtest as bt
    from adatta.model import c2_laplace_live as cl
    from adatta.sim import goal_level as gls

    cfg = c2_live.scoring_config()
    lag = cfg.result_available_after_hours
    levelled = eight_level(store, gate)
    lv = gate["level_if_o17_passed"]
    pair = (int(lv["days"]), int(lv["k"]))
    S = models.C2LaplaceShadow
    rows: list[dict[str, Any]] = []
    count = {"finished": 0, "unpaired": 0, "cold": 0, "levelled": 0}
    refits: dict[int, gle.Refit] = {}
    for leagues in cl.eight().values():
        df = bt._load(leagues)
        t = df.filter((pl.col("league_id") == leagues[0]) & (pl.col("season") == gate["season"])
                      & (pl.col("kickoff") >= cl.opens()) & (pl.col("kickoff") < cl.closes())
                      & (pl.col("kickoff") < now))  # fmt: skip
        if "target" in t.columns:
            t = t.filter(pl.col("target"))
        ids = t["match_id"].to_list()
        shadow = {(x.match_id, x.arm): x for x in session.scalars(
            select(S).where(S.match_id.in_(ids), S.milestone == gate["milestone"]))}  # fmt: skip
        for r in t.iter_rows(named=True):
            count["finished"] += 1
            arms = {a: shadow.get((int(r["match_id"]), a)) for a in ("laplace", "point")}
            if any(x is None for x in arms.values()):
                count["unpaired"] += 1
                continue
            got = {a: x for a, x in arms.items() if x is not None}
            if not all(x.warm for x in got.values()):
                count["cold"] += 1
                continue
            n = int(round(len(got["point"].matrix) ** 0.5))
            mats = {a: np.asarray(x.matrix, dtype=np.float64).reshape(n, n)
                    for a, x in got.items()}  # fmt: skip
            if int(r["league_id"]) in levelled:
                rid = got["point"].model_run_id
                if rid not in refits:
                    run = session.get(models.ModelRun, rid)
                    if run is None:
                        raise SystemExit(f"model_run {rid} is missing")
                    refits[rid] = gle.from_fit(c2_live.load(store, run), cfg.max_goals)
                f = gle.levels(refits[rid], df, int(r["league_id"]), [pair], lag)[pair]
                mats = {a: gls.adjust(m[None], f).mean(axis=0) for a, m in mats.items()}
                count["levelled"] += 1
            rows += [_row(r, "point" if a == "point" else "laplace", m) for a, m in mats.items()]
    return pl.DataFrame(rows), count


def judge_live(pred: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """The gate's checks 1-3 on the pairs. D164 (owner, 2026-12-27): a league fails check 2
    only when credibly worse (`looks.segment_fails`: over max_league_rel on the point estimate
    and its paired interval wholly above 0), and a league that fails is judged alone: left on
    what is served, checks 1 and 3 judged on the other leagues. Every league's check 2 is
    reported."""
    from adatta.eval import looks

    fixed = {"interval": INTERVAL, "max_rel_hi": MAX_REL_HI, "x12_tol": X12_TOL,
             "max_league_rel": MAX_LEAGUE_REL}  # fmt: skip
    if any(gate[k] != v for k, v in fixed.items()) or tuple(gate["league_metrics"]) != (
        LEAGUE_METRICS
    ):
        raise SystemExit("config/c2_laplace_gate.yml and this judge disagree: nothing read")
    wide = pred.pivot(on="model", index=["match_id", "league_id", "season", "hg", "ag"],
                      values=list(LEAGUE_METRICS))  # fmt: skip
    credible = gate.get("league_rule") == CREDIBLE_ALONE
    c2: list[dict[str, Any]] = []
    dropped: set[int] = set()
    for lg in sorted(wide["league_id"].unique().to_list()):
        rows = wide.filter(pl.col("league_id") == lg)
        for m in LEAGUE_METRICS:
            p = paired(rows[f"{m}_laplace"].to_numpy(), rows[f"{m}_point"].to_numpy(),
                       gate["interval"])  # fmt: skip
            worse = (looks.segment_fails(p["rel"], p["lo"], gate["max_league_rel"]) if credible
                     else p["rel"] > gate["max_league_rel"])  # fmt: skip
            c2.append({"check": f"2 league {lg} {m}", **p, "pass": not worse})
            dropped |= {int(lg)} if worse and credible else set()
    keep = set(int(x) for x in wide["league_id"].unique()) - dropped
    rest = pred.filter(pl.col("league_id").is_in(sorted(keep)))
    base = {"dropped_leagues": sorted(dropped), "judged_leagues": sorted(keep)}
    if rest["match_id"].n_unique() < 2:
        return {"n": wide.height, "checks": c2, "pass": False, **base}
    v = judge(rest)
    others = [c for c in v["checks"] if not str(c["check"]).startswith("2 ")]
    # credible_alone: a dropped league fails alone; else (the gate as first written) any fails all
    ok = all(bool(c["pass"]) for c in others + ([] if credible else c2))
    return {**v, "checks": others + c2, "pass": ok, **base}


def read(run_id: str, out: Path, now: datetime | None = None) -> dict[str, Any]:
    """O28's one read, on or after `read_on`: the holdout-style opening is claimed first, so a
    second read is refused."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha
    from adatta.model import c2_laplace_live as cl

    gate = cl.gate()
    now = now or datetime.now(UTC)
    if now.date() < datetime.fromisoformat(gate["read_on"]).date():
        raise SystemExit(f"O28 is read once, on or after {gate['read_on']}")
    store = make_store(get_settings())
    if try_get(store, LIVE_VERDICT) is not None:
        raise SystemExit("O28 has been read; it is read once")
    ho.claim(store, run_id, COMPONENT, _git_sha(), opening=OPENING)
    MR = models.ModelRun
    with get_session() as s:
        pred, count = live_frame(s, store, gate, now)
        failed = len(s.scalars(select(MR.model_run_id).where(
            MR.component == cl.COMPONENT, MR.window == cl.WINDOW, MR.status == "failed",
            MR.as_of >= cl.opens() - cl.LEAD, MR.as_of < cl.closes())).all())  # fmt: skip
        s.rollback()
    if pred.is_empty():
        raise SystemExit(f"no pair to judge: {count}")
    v = judge_live(pred, gate)
    res = {"decision": gate["decision"], "register": gate["register"], "run_id": run_id,
           "counts": {**count, "failed_draws": failed}, "levelled_leagues":
           sorted(eight_level(store, gate)), **v}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    text = json.dumps(res, indent=1)
    (out / "verdict.json").write_text(text)
    store.put(LIVE_VERDICT, text.encode())
    return res


# ---------------------------------------------------------------- D167: the holdout read

HOLDOUT_GATE_FILE = "config/c2_laplace_holdout_gate.yml"
HOLDOUT_VERDICT = "c2_laplace/holdout/verdict.json"  # metrics only


def holdout_gate(path: str = HOLDOUT_GATE_FILE) -> dict[str, Any]:
    import yaml

    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["c2_laplace_holdout_gate"]
    if gate["model"] != laplace_model() or gate["reference_model"] != c2_live.MODEL:
        raise SystemExit(f"{path} names other models than this judge scores")
    return gate


def laplace_model() -> str:
    from adatta.model import c2_laplace_live as cl

    return cl.MODEL


def claim_holdout(store: RawStore, run_id: str, commit: str, gate: dict[str, Any]
                  ) -> dict[str, Any]:  # fmt: skip
    """D165: register the read before any holdout refit; refused if its tally rank would need
    another interval than the gate states."""
    import math

    from adatta.eval import holdout as ho

    reads = ho.tally(store, gate["opening"])
    if not any(r["run_id"] == run_id for r in reads):
        want = round(math.erf(ho.reread_z(len(reads) + 1) / math.sqrt(2.0)), 4)
        if want != gate["interval"]:
            raise SystemExit(f"rank {len(reads) + 1} on {gate['opening']} reads at {want}, the "
                             f"gate at {gate['interval']}: the gate is wrong")  # fmt: skip
    return ho.claim_reread(store, gate["opening"], gate["challenger"], run_id, gate["model"],
                           commit, models=[gate["model"], gate["reference_model"]])  # fmt: skip


def holdout(run_id: str, out: Path, now: datetime | None = None, store: RawStore | None = None,
            bundles: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """D167: O28's checks on the eight's holdout, once. The read is registered in the opening's
    tally first (D165), then every weekly refit of the holdout seasons is scored with its
    draws, as on dev; the verdict is stored and never recomputed."""
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    if (now or datetime.now(UTC)).weekday() == 0:
        raise SystemExit("no backtest on a Monday (the live refits run): try again tomorrow")
    gate = holdout_gate()
    if store is None:
        from adatta.adapters.storage import make_store
        from adatta.config import get_settings

        store = make_store(get_settings())
    if try_get(store, HOLDOUT_VERDICT) is not None:
        raise SystemExit("O28's holdout read is stored; a verdict is never re-read")
    cfg = c2_live.scoring_config()
    if sorted(gate["seasons"]) != sorted(cfg.holdout_seasons):
        raise SystemExit(f"the gate reads {gate['seasons']}, the holdout is {cfg.holdout_seasons}")
    entry = claim_holdout(store, run_id, _git_sha(), gate)
    print(f"D165 read {entry['rank']} of {gate['opening']}: interval {entry['interval']}",
          flush=True)  # fmt: skip
    key = ho.unlock_reread(store, run_id, gate["model"], gate["opening"])
    conf = c2.load_config()
    rows: list[dict[str, Any]] = []
    refits: list[Step] = []
    for bundle in bundles or list(conf.bundles):
        leagues = c2.leagues_of(bundle, harness.load_config().bundles, conf)
        print(f"{bundle} {gate['seasons']}", flush=True)
        for step in steps(bundle, leagues, bt._load(leagues), gate["seasons"], key):
            rows += score(step[1], step[0], cfg.max_goals)
            refits.append(step)
    pred = pl.DataFrame(rows)
    v = judge_live(pred, gate)
    jitters = [s[0].jitter for s in refits]
    v["checks"].append({"check": "4 Hessian", "refits": len(jitters),
                        "jittered": sum(j > 0 for j in jitters),
                        "max_jitter": max(jitters, default=0.0), "pass": True})  # fmt: skip
    rng = np.random.default_rng(laplace.SEED)
    pick = rng.choice(len(refits), min(LEAKAGE_REFITS, len(refits)), replace=False)
    bad = sum(leaks(refits[i][0], refits[i][2], refits[i][3], refits[i][4]) for i in pick)
    v["checks"].append({"check": "5 leakage", "refits": len(pick), "leaks": int(bad),
                        "pass": bad == 0})  # fmt: skip
    res = {"decision": gate["decision"], "register": gate["register"], "run_id": run_id,
           "read": entry, **v, "pass": bool(v["pass"]) and bad == 0,
           "settings": {"scale": laplace.SCALE, "draws": laplace.DRAWS, "seed": laplace.SEED,
                        "seasons": gate["seasons"]}}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    text = json.dumps(res, indent=1)
    (out / "verdict.json").write_text(text)
    store.put(HOLDOUT_VERDICT, text.encode())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.c2_laplace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="the eight's dev seasons, point fit against its draws")
    d.add_argument("--out", default="reports/c2_laplace/dev")
    d.add_argument("--bundle", action="append")
    r = sub.add_parser("read", help="O28's live read, once, on or after read_on")
    r.add_argument("--run-id", required=True)
    r.add_argument("--out", default="reports/c2_laplace/live")
    h = sub.add_parser("holdout", help="D167: O28's checks on the eight's holdout, once")
    h.add_argument("--run-id", required=True)
    h.add_argument("--out", default="reports/c2_laplace/holdout")
    args = ap.parse_args()
    if args.cmd == "holdout":
        res = holdout(args.run_id, Path(args.out))
    elif args.cmd == "read":
        res = read(args.run_id, Path(args.out) / args.run_id)
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        res = dev(Path(args.out) / stamp, bundles=args.bundle)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
