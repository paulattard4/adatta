"""D154: D110's goal level for the Phase 1a leagues it does not cover (docs/PHASE1B_TASKS.md
section 12; gate config/goal_level_more_gate.yml; register O49).

    python -m adatta.eval.goal_level_more dev     # local, once, never on a Monday
    python -m adatta.eval.goal_level_more read --look 1 --run-id <id>   # once per look

Every served league of the families in the gate's groups (`c2_serve.families`: waves A to D,
the women's and youth leagues), refitted weekly as served (`adatta.model.ranges.fit_as_of`,
wave B's own fit where a league has no home term), its warm matches the targets. W and K per
group from the fit seasons, written before the check seasons are scored; then D110's checks
1-6, unchanged (`adatta.eval.goal_level.judge`), each group apart. Read once: the verdict goes
to the store and a second run refuses. Metrics only to stdout; match rows stay local.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from adatta.eval import goal_level as gle
from adatta.eval import harness
from adatta.eval import ranges as rg
from adatta.model import ranges
from adatta.sim import goal_level as gl

GATE_FILE = "config/goal_level_more_gate.yml"
VERDICT = "goal_level_more/dev.json"  # the dev verdict in the store (metrics only)
LOOK = "goal_level_more/look{}.json"  # a live look's verdict in the store (metrics only)
OUT = "reports/goal_level_more/dev"
WORKERS = 4


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["goal_level_more_gate"]
    gle._check_dev(list(gate["fit_seasons"]) + list(gate["check_seasons"]))
    if set(gate["fit_seasons"]) & set(gate["check_seasons"]):
        raise ValueError("the gate must use each dev season once")
    return gate


@dataclass(frozen=True)
class Bundle:
    family: str
    group: str
    bundle: str
    leagues: tuple[int, ...]  # its served leagues, the targets


def bundles(session: Any, gate: dict[str, Any]) -> list[Bundle]:
    """Each served bundle of the gate's families, with its served leagues."""
    from adatta.sim import c2_serve

    out = []
    for fam in c2_serve.families():
        if fam.name not in gate["groups"]:
            continue
        _, bundle_of, _ = fam.served(session)
        by: dict[str, list[int]] = {}
        for lg, b in sorted(bundle_of.items()):
            by.setdefault(b, []).append(int(lg))
        out += [Bundle(fam.name, gate["groups"][fam.name], b, tuple(ls))
                for b, ls in sorted(by.items())]  # fmt: skip
    return out


Step = tuple[gle.Refit, pl.DataFrame, pl.DataFrame]  # refit, its warm targets, the frame


def steps(item: Bundle, seasons: list[int], df: pl.DataFrame | None = None,
          at: Callable[[datetime], bool] = lambda _: True) -> Iterator[Step]:  # fmt: skip
    """Each weekly refit of the bundle, as served, with its served leagues' warm targets."""
    from adatta.model import backtest as bt

    gle._check_dev(seasons)
    conf, lgs, cfg = rg.scope(item.family, item.bundle)
    df = bt._load(lgs) if df is None else df
    for season in seasons:
        for as_of, tgt, _ in harness.refit_plan(df, cfg, [season], 7):
            t = df[tgt].filter(pl.col("league_id").is_in(list(item.leagues)))
            if not t.height or not at(as_of):
                continue
            try:
                fit = ranges.fit_as_of(df, lgs, cfg, as_of, item.bundle, conf)
            except ValueError:  # nothing to train on yet
                continue
            warm = [min(fit.n_prior(int(h)), fit.n_prior(int(a))) >= cfg.min_warmup_matches
                    for h, a in t.select("home", "away").iter_rows()]  # fmt: skip
            yield gle.from_fit(fit, cfg.max_goals), t.filter(pl.Series(warm)), df


def lag_of(item: Bundle) -> float:
    return float(rg.scope(item.family, item.bundle)[2].result_available_after_hours)


def _fit(task: tuple[Bundle, list[gle.Pair], list[int]]) -> tuple[str, dict[gle.Pair, float], int]:
    item, pairs, seasons = task
    ll, n = gle.fit_pairs(steps(item, seasons), pairs, lag_of(item))
    return item.group, ll, n


def _score(task: tuple[Bundle, gle.Pair, list[int]]
           ) -> tuple[str, gle.Scored, list[tuple[Bundle, datetime, int]]]:  # fmt: skip
    item, pair, seasons = task
    used: list[tuple[Any, ...]] = []
    s = gle.score(steps(item, seasons), pair, lag_of(item), used)
    return item.group, s, [(item, r.as_of, int(lg)) for r, _, lg in used]


def _leaks(task: tuple[Bundle, datetime, int, gle.Pair, list[int]]) -> bool:
    item, as_of, league, pair, seasons = task
    for refit, _, df in steps(item, seasons, at=lambda t: t == as_of):
        return gle.leaks(refit, df, league, pair, lag_of(item))
    raise SystemExit(f"{item.bundle}: no refit at {as_of}")


def choose(gate: dict[str, Any], fits: list[tuple[str, dict[gle.Pair, float], int]]
           ) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Per group: the summed likelihoods and D110's choice (ties to the smaller change)."""
    out: dict[str, dict[str, Any]] = {}
    for group, ll, n in fits:
        g = out.setdefault(group, {"ll": dict.fromkeys(ll, 0.0), "n": 0})
        for p, v in ll.items():
            g["ll"][p] += v
        g["n"] += n
    return {group: {"days": (p := gle.choose(g["ll"]))[0], "k": p[1], "n": g["n"],
                    "log_lik": {f"W{w} K{k}": v for (w, k), v in g["ll"].items()}}
            for group, g in sorted(out.items())}  # fmt: skip


def dev(items: list[Bundle], gate: dict[str, Any], out: Path,
        run: Callable[..., Any] = map) -> dict[str, Any]:  # fmt: skip
    pairs = [(w, k) for w in gate["grid"]["days"] for k in gate["grid"]["k"]]
    fit_s, check_s = list(gate["fit_seasons"]), list(gate["check_seasons"])
    chosen = choose(gate, list(run(_fit, [(i, pairs, fit_s) for i in items])))
    out.mkdir(parents=True, exist_ok=True)
    (out / "chosen.json").write_text(json.dumps(chosen, indent=1))  # before any scoring
    for g, c in chosen.items():
        print(f"{g}: W {c['days']} days, K {c['k']} on {c['n']} matches", flush=True)
    pair_of = {g: (c["days"], c["k"]) for g, c in chosen.items()}
    scored: dict[str, gle.Scored] = {}
    used: dict[str, list[tuple[Bundle, datetime, int]]] = {}
    for group, s, u in run(_score, [(i, pair_of[i.group], check_s) for i in items]):
        scored.setdefault(group, gle.Scored()).extend(s)
        used.setdefault(group, []).extend(u)
    res: dict[str, Any] = {}
    for group in sorted(scored):
        v = gle.judge(scored[group], gate["market_scope"], gate, gate["dev_interval"], live=False)
        rng = np.random.default_rng(gl.SEED)
        u = used[group]
        pick = rng.choice(len(u), min(gate["leakage_refits"], len(u)), replace=False)
        tasks = [(u[i][0], u[i][1], u[i][2], pair_of[group], check_s) for i in pick]
        bad = sum(bool(x) for x in run(_leaks, tasks))
        v["checks"].append({"check": "6 leakage", "refits": len(pick), "leaks": bad,
                            "pass": bad == 0})  # fmt: skip
        v["pass"] = v["pass"] and bad == 0
        res[group] = {"chosen": chosen[group], **v}
        (out / group).mkdir(exist_ok=True)
        scored[group].frame().write_parquet(out / group / "predictions.parquet")  # local only
    for group in set(chosen) - set(scored):
        res[group] = {"chosen": chosen[group], "pass": False, "note": "no warm check match"}
    return res


def lines(res: dict[str, Any]) -> list[str]:
    out = []
    for g, v in sorted(res.items()):
        failed = [c["check"] for c in v.get("checks", []) if not c["pass"]]
        c1 = {c["check"]: c for c in v.get("checks", []) if c["check"].startswith("1 ")}
        nums = ", ".join(f"{k[2:]} {c['rel']:+.3%} (hi {c['hi']:+.3%})" for k, c in c1.items())
        out.append(f"{g}: {'PASS' if v['pass'] else 'FAIL'} on {v.get('n', 0)} matches; {nums}"
                   + (f"; failed: {', '.join(failed[:6])}" if failed else ""))  # fmt: skip
    return out


# --------------------------------------------------------------------------- the live looks


def live_rows(session: Any, store: Any, item: Bundle, pair: gle.Pair, gate: dict[str, Any],
              end: datetime, out: gle.Scored) -> dict[str, int]:  # fmt: skip
    """One bundle's window to `end`: every warm finished match of its served leagues with a
    forecast served at the milestone from the champion's refit (a league served blended,
    D158 part 2, is not this test's), rebuilt from that refit and checked against the stored
    rows, added to `out`."""
    from adatta.db import models
    from adatta.model import backtest as bt
    from adatta.model import c2_live
    from adatta.sim import c2_serve, serve

    _, lgs, cfg = rg.scope(item.family, item.bundle)
    lag = float(cfg.result_available_after_hours)
    df = bt._load(lgs)
    start = gle._date(gate["window_from"])
    t = df.filter((pl.col("kickoff") >= start) & (pl.col("kickoff") < end)
                  & pl.col("league_id").is_in(list(item.leagues)))  # fmt: skip
    if "target" in t.columns:
        t = t.filter(pl.col("target"))
    served = gle.served_rows(session, t["match_id"].to_list(), gate["milestone"])
    count = {"finished": 0, "no_forecast": 0, "blended": 0, "full_model": 0, "cold": 0}
    refits: dict[int, gle.Refit] = {}
    for r in t.iter_rows(named=True):
        count["finished"] += 1
        cv, probs = served.get(int(r["match_id"]), ({}, {}))
        if item.bundle not in cv:
            count["no_forecast"] += 1
            continue
        if str(r["league_id"]) in (cv[item.bundle].get(c2_serve.BLEND_KEY) or {}):
            count["blended"] += 1
            continue
        if "full_model" in cv[item.bundle]:  # D170: served on the full model, not Phase 1a
            count["full_model"] += 1
            continue
        rid = int(cv[item.bundle]["model_run_id"])
        if rid not in refits:
            run = session.get(models.ModelRun, rid)
            if run is None:
                raise SystemExit(f"model_run {rid} is missing")
            refits[rid] = gle.from_fit(c2_live.load(store, run), cfg.max_goals)
        refit = refits[rid]
        if min(refit.n_prior(int(r["home"])), refit.n_prior(int(r["away"]))) < (
            cfg.min_warmup_matches
        ):
            count["cold"] += 1
            continue
        m = refit.matrices(gle._fixtures(t.filter(pl.col("match_id") == r["match_id"])))[0]
        mine = serve.market_draws(m)
        if max(abs(float(mine[k].mean()) - p) for k, p in probs.items()) > 1e-9:
            raise SystemExit(f"{item.bundle}: match {r['match_id']} differs from its served rows")
        f = gle.levels(refit, df, int(r["league_id"]), [pair], lag)[pair]
        out.add(r, m, f)
    return count


def read(look: int, run_id: str, out: Path, now: datetime | None = None) -> dict[str, Any]:
    """One look, once: the passing groups in the gate file, less any that passed look 1."""
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    gate = load_gate()
    g = gate["looks"][look]
    if (now or datetime.now(UTC)).date() <= gle._date(g["opens_after"]).date():
        raise SystemExit(f"D154's look {look} is read once, after {g['opens_after']}")
    groups = dict(gate["chosen"])
    if not groups or not gate.get("window_from"):
        raise SystemExit("D154's live lines are not filled: nothing to read")
    store = make_store(get_settings())
    if look > 1:
        raw = try_get(store, LOOK.format(1))
        if raw is None:
            raise SystemExit("D154's look 1 comes first")
        done = {k for k, v in json.loads(raw)["verdicts"].items() if v["pass"]}
        groups = {k: v for k, v in groups.items() if k not in done}
        if not groups:
            raise SystemExit("every group passed look 1: nothing to read")
    ho.claim(store, run_id, "goal_level_more", _git_sha(), opening=f"goal_level_more_{look}")
    verdicts: dict[str, Any] = {}
    out.mkdir(parents=True, exist_ok=True)
    with get_session() as session:
        items = [i for i in bundles(session, gate) if i.group in groups]
        for group, p in sorted(groups.items()):
            s, counts = (
                gle.Scored(),
                {"finished": 0, "no_forecast": 0, "blended": 0, "full_model": 0, "cold": 0},
            )
            for item in (i for i in items if i.group == group):
                c = live_rows(session, store, item, (int(p["days"]), int(p["k"])), gate,
                              gle._date(g["to"]), s)  # fmt: skip
                counts = {k: counts[k] + c[k] for k in counts}
            v = gle.judge(s, gate["market_scope"], gate, g["interval"], live=True)
            verdicts[group] = {**v, "counts": counts}
            (out / group).mkdir(exist_ok=True)
            s.frame().write_parquet(out / group / "predictions.parquet")  # local only
        session.rollback()
    res = {"decision": gate["decision"], "look": look, "run_id": run_id, "verdicts": verdicts}
    text = json.dumps(res, indent=1, default=str)
    (out / "verdict.json").write_text(text)
    store.put(LOOK.format(look), text.encode())
    return res


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.db.session import get_session

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="the dev check, once (local, never on a Monday)")
    d.add_argument("--out", default=OUT)
    r = sub.add_parser("read", help="one live look, once, after its date")
    r.add_argument("--look", type=int, choices=(1, 2), required=True)
    r.add_argument("--run-id", required=True)
    r.add_argument("--out", default="reports/goal_level_more/read")
    args = ap.parse_args(argv)
    if args.cmd == "read":
        res = read(args.look, args.run_id, Path(args.out) / f"look{args.look}_{args.run_id}")
        print(json.dumps(res, indent=1, default=str))
        return
    if datetime.now(UTC).weekday() == 0:
        raise SystemExit("no backtest on a Monday (the live refits run): try again tomorrow")
    store, gate = make_store(get_settings()), load_gate()
    if try_get(store, VERDICT) is not None:
        raise SystemExit("the dev check is read once, and it has been")
    with get_session() as s:
        items = bundles(s, gate)
        s.rollback()
    with ProcessPoolExecutor(WORKERS) as pool:
        res = dev(items, gate, Path(args.out), pool.map)
    store.put(VERDICT, json.dumps(res, default=str).encode())
    (Path(args.out) / "dev.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n".join(lines(res)))


if __name__ == "__main__":
    main()
