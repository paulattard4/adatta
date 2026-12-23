"""D157's checks: the second form of the ranges beside the Phase 1a numbers
(config/ranges_drift_gate.yml; docs/PHASE1B_TASKS.md section 11, "Ranges, a second form").

The statistic is D153's r (adatta.eval.ranges): how much two different matches of one side miss
together, against how much the draws say they should. The draws are the fit's own curvature at
width 1 plus drift (adatta.model.ranges_drift); the drift's yearly sd tau is fitted on the fit
seasons, one for the men's groups and one for the women's, then checked.

    python -m adatta.eval.ranges_drift counts   # leagues and runs; fits nothing, compares no result
    python -m adatta.eval.ranges_drift dev      # once, never on a Monday: tau, then the checks
    python -m adatta.eval.ranges_drift live     # once, from read_on, after a dev pass

Metrics only go to stdout and the report; nothing is written at match level. The locked holdout is
never loaded as a target.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray

from adatta.eval import harness, p6b
from adatta.eval import ranges as r1
from adatta.model import c2_live, laplace, ranges
from adatta.model import dixon_coles as dc
from adatta.model import ranges_drift as rd

Arr = NDArray[np.float64]
GATE_FILE = "config/ranges_drift_gate.yml"
PREFIX = "ranges_drift"
WORKERS = 4
RUN_SCHEMA: dict[str, Any] = {
    **r1.RUN_SCHEMA, "drawn_c": pl.Float64, "drawn_u": pl.Float64,
}  # fmt: skip


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    g: dict[str, Any] = yaml.safe_load(Path(path).read_text())["ranges_drift_gate"]
    dev, locked = harness.load_config().dev_seasons, harness.load_config().holdout_seasons
    judged = [*g["fit_seasons"], *g["check_seasons"]]
    if set(judged) - set(dev) or set(judged) & set(locked) or len(set(judged)) != len(judged):
        raise ValueError(f"{path}: tau and its checks take each dev season once")
    return g


def sex(group: str, gate: dict[str, Any]) -> str:
    return "women" if group in gate["women"] else "men"


def leagues(session: Any, gate: dict[str, Any]) -> list[r1.League]:
    """Every league served on a Phase 1a point fit (`c2_serve.families`' champions). A second
    division is in the women's group when its division is a women's league (wclub)."""
    from adatta.model import tier2_live
    from adatta.sim import c2_serve

    division = tier2_live.load_config().division_of
    out = []
    for fam in c2_serve.families():
        _, bundle_of, _ = fam.served(session)
        for lg, b in sorted(bundle_of.items()):
            group = gate["groups"][fam.name]
            if fam.name == "tier2" and division[b].family == "wclub":
                group = "women"
            out.append(r1.League(fam.name, group, b, lg))
    return out


@dataclass(frozen=True)
class Scope:
    conf: Any
    leagues: list[int]
    cfg: harness.EvalConfig
    load: Callable[[], pl.DataFrame]
    fit_as_of: Callable[[pl.DataFrame, datetime], c2_live.Fit]


def scope(family: str, bundle: str) -> Scope:
    """The family's config, the bundle's leagues, the settings, rows and fitter its live refits
    use (the second divisions: `tier2_live`'s)."""
    from adatta.model import backtest as bt

    if family == "tier2":
        from adatta.db.session import get_session
        from adatta.model import tier2_live

        conf, cfg = tier2_live.load_config(), tier2_live.scoring_config()
        lgs = list(conf.bundles[bundle])

        def load() -> pl.DataFrame:
            with get_session() as s:
                return tier2_live.load(s, bundle, cfg, conf)

        def fit(df: pl.DataFrame, at: datetime) -> c2_live.Fit:
            return tier2_live.fit_as_of(df, lgs, cfg, at, bundle, conf)

        return Scope(conf, lgs, cfg, load, fit)
    conf, lgs, cfg = r1.scope(family, bundle)
    return Scope(conf, lgs, cfg, lambda: bt._load(lgs),
                 lambda df, at: ranges.fit_as_of(df, lgs, cfg, at, bundle, conf))  # fmt: skip


def half_life(cfg: harness.EvalConfig) -> float:
    h = cfg.phase1a_selected.half_life_days
    if h is None:
        raise ValueError("drift needs the fit's half-life")
    return float(h)


# ----------------------------------------------------------------------------- the runs


def _drawn(sp: rd.DriftSpread, h: Arr, a: Arr, weeks: list[int], league: int,
           warm: NDArray[np.bool_], n: int) -> Arr:  # fmt: skip
    out = np.zeros((n, len(h)))
    for i in np.flatnonzero(warm):
        lam, mu = sp.rates(int(h[i]), int(a[i]), league, weeks[i])
        out[:, i] = (lam - mu) - (lam - mu).mean()
    return out


def runs_of(item: r1.League, take: Callable[[pl.DataFrame], pl.DataFrame],
            taus: dict[str, float] | None, gate: dict[str, Any],
            df: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict[str, int]]:  # fmt: skip
    """The runs of one league's matches that `take` keeps, each from its window's refit.
    `taus` None (the fit seasons): drawn_c, the curvature alone, and drawn_u, the drift alone
    per unit tau^2. Otherwise drawn, the full range at the item's tau."""
    sc = scope(item.family, item.bundle)
    df = sc.load() if df is None else df
    hl, n, ref = half_life(sc.cfg), gate["draws"], gate["tau_ref"]
    held = [i for i, lg in enumerate(sc.leagues) if lg in getattr(sc.conf, "no_home", ())]
    rows, note = [], {"refits": 0, "no range": 0}
    mine = take(df.filter(pl.col("league_id") == item.league))
    for (season,), part in mine.group_by("season", maintain_order=True):
        for as_of, m in r1.windows(part, gate["run_matches"]):
            try:
                fit = sc.fit_as_of(df, as_of)
            except ValueError:  # nothing to train on yet
                continue
            note["refits"] += 1
            d = laplace.training(df, sc.leagues, sc.cfg, as_of)

            rngs = (laplace.rng_for(item.bundle, as_of), rd.rng_for(item.bundle, as_of))
            if taus is None:
                parts = {"drawn_c": rd.of_data(d, fit, hl, 0.0, n, *rngs, held),
                         "drawn_u": rd.of_data(d, fit, hl, ref, n,
                                               laplace.rng_for(item.bundle, as_of),
                                               rd.rng_for(item.bundle, as_of), held,
                                               curvature=False)}  # fmt: skip
            else:
                parts = {"drawn": rd.of_data(d, fit, hl, taus[sex(item.group, gate)], n, *rngs,
                                             held)}  # fmt: skip
            if any(p is None for p in parts.values()):
                note["no range"] += 1
                continue
            h, a = m["home"].to_numpy(), m["away"].to_numpy()
            prior = np.array([[fit.n_prior(int(t)) for t in side] for side in (h, a)])
            warm = prior.min(axis=0) >= sc.cfg.min_warmup_matches
            weeks = [rd.week_of(as_of, k) for k in m["kickoff"].to_list()]
            centre = ranges.Spread(fit, laplace.pack(fit.params)[None, :])
            gd = (m["hg"] - m["ag"]).to_numpy().astype(np.float64)
            miss = np.zeros(len(h))
            for i in np.flatnonzero(warm):
                lam, mu = centre.rates(int(h[i]), int(a[i]), item.league)
                miss[i] = gd[i] - float((lam - mu)[0])
            got = {k: r1.side_runs(h, a, miss, _drawn(p, h, a, weeks, item.league, warm, n),
                                   warm, gate["run_matches"], gate["min_usable"])
                   for k, p in parts.items() if p is not None}  # fmt: skip
            first = next(iter(got.values()))
            for j, (k, s, _) in enumerate(first):
                row = {"family": item.family, "group": item.group, "league": item.league,
                       "season": int(season), "as_of": as_of, "n": k, "seen": s,
                       "drawn": np.nan, "drawn_c": np.nan, "drawn_u": np.nan}  # fmt: skip
                for name, runs in got.items():
                    row[name] = runs[j][2] / (ref**2 if name == "drawn_u" else 1.0)
                rows.append(row)
    return pl.DataFrame(rows, schema=RUN_SCHEMA), note


# ------------------------------------------------------------------------------ tau and r


def tau_of(runs: pl.DataFrame, sims: int, seed: int = laplace.SEED) -> dict[str, Any]:
    """seen = drawn_c + tau^2 drawn_u over the runs: tau, with a 95% bootstrap interval over
    league-seasons (0 where the curvature alone is wide enough)."""
    by = runs.group_by("league", "season").agg(pl.col("seen", "drawn_c", "drawn_u").sum())
    by = by.sort("league", "season")
    s, c, u = (by[k].to_numpy() for k in ("seen", "drawn_c", "drawn_u"))
    if not len(s) or u.sum() <= 0:
        return {"runs": runs.height, "clusters": len(s), "tau": None, "lo": None, "hi": None}

    def tau(ix: NDArray[np.int64]) -> Arr:
        out: Arr = np.sqrt(np.maximum(0.0, (s[ix].sum(-1) - c[ix].sum(-1)) / u[ix].sum(-1)))
        return out

    ix = np.random.default_rng(seed).integers(0, len(s), (sims, len(s)))
    lo, hi = np.quantile(tau(ix), [0.025, 0.975])
    return {"runs": runs.height, "clusters": len(s), "tau": float(tau(np.arange(len(s)))),
            "curvature r": float(s.sum() / c.sum()), "lo": float(lo), "hi": float(hi)}  # fmt: skip


# ------------------------------------------------------------------- check 3, made-up scores


def imagined(task: tuple[str, str, float, dict[str, Any]]) -> dict[str, float]:
    """One bundle with made-up scores drifting at `tau`: how often the 90% range of a home win,
    draw and away win (week 0) holds the true chance."""
    from adatta.model import backtest as bt

    family, bundle, tau, gate = task
    _, lgs, cfg = r1.scope(family, bundle)
    hl = half_life(cfg)
    as_of = datetime.fromisoformat(gate["coverage_as_of"]).replace(tzinfo=UTC)
    df = bt._load(lgs)
    fit, d = c2_live.fit_as_of(df, lgs, cfg, as_of, bundle), laplace.training(df, lgs, cfg, as_of)
    recent = (d.league == 0) & (d.weight > 2 ** (-0.5 * 365 / hl))
    teams = np.unique(np.concatenate([d.home[recent], d.away[recent]]))
    rng = np.random.default_rng([laplace.SEED, 157, *bundle.encode(), round(tau * 1000)])
    truth = ranges.Spread(fit, laplace.pack(fit.params)[None, :])
    held = []
    for _ in range(gate["coverage_repeats"]):
        made = r1.drifted(fit.params, d, hl, tau, rng)
        p, _ = dc.fit(made, None)
        again = replace(fit, params=p)
        sp = rd.of_data(made, again, hl, tau, gate["draws"], rng, rng)
        if sp is None:
            continue
        mid = ranges.Spread(again, laplace.pack(p)[None, :])
        order = rng.permutation(teams)
        for i, t in enumerate(order):
            h, a = int(fit.team_ids[t]), int(fit.team_ids[order[(i + 1) % len(order)]])
            point = mid.chances(h, a, lgs[0], 12)[0]
            lo, hi = sp.interval(h, a, lgs[0], 0, point, 12, tuple(gate["interval"]))
            true = truth.chances(h, a, lgs[0], 12)[0]
            held.append((lo <= true) & (true <= hi))
    return {"held": float(np.mean(held)) if held else float("nan"), "n": len(held) * 3}


def coverage(gate: dict[str, Any], taus: dict[str, float], run: Callable[..., Any] = map
             ) -> dict[str, Any]:  # fmt: skip
    """Check 3: at each sex's fitted tau, how often the range holds the truth, pooled."""
    tasks = [(f, b, taus["women" if f == "wclub" else "men"], gate)
             for f, b in gate["coverage_bundles"]]  # fmt: skip
    got = list(run(imagined, tasks))
    ok_rows = [x for x in got if x["n"]]
    share = float(np.average([x["held"] for x in ok_rows], weights=[x["n"] for x in ok_rows]))
    lo, hi = gate["coverage"]
    return {"held": share, "ok": bool(lo <= share <= hi),
            "by bundle": [{"bundle": f"{f}/{b}", **x}
                          for (f, b), x in zip(gate["coverage_bundles"], got,
                                               strict=True)]}  # fmt: skip


# ---------------------------------------------------------------------------- the windows


def _task(task: tuple[r1.League, list[int], dict[str, float] | None, dict[str, Any]]
          ) -> tuple[Any, Any]:  # fmt: skip
    item, seasons, taus, gate = task
    if set(seasons) - set(harness.load_config().dev_seasons):
        raise harness.HoldoutLocked(f"dev seasons only, not {seasons}")
    return runs_of(item, lambda d: d.filter(pl.col("season").is_in(seasons)), taus, gate)


def _live(task: tuple[r1.League, dict[str, float], dict[str, Any]]) -> tuple[Any, Any]:
    item, taus, gate = task
    lo, hi = (datetime.fromisoformat(gate["live"][k]).replace(tzinfo=UTC)
              for k in ("opens", "closes"))  # fmt: skip
    keep = (pl.col("kickoff") >= lo) & (pl.col("kickoff") < hi)
    return runs_of(item, lambda d: d.filter(keep), taus, gate)


def leaks(task: tuple[r1.League, datetime, dict[str, float], dict[str, Any]]) -> bool:
    """Check 4: whether a refit's draws move when every score not final by it is changed."""
    item, as_of, taus, gate = task
    sc = scope(item.family, item.bundle)
    df = sc.load()
    late = pl.col("kickoff") + timedelta(hours=sc.cfg.result_available_after_hours) > as_of
    held = [i for i, lg in enumerate(sc.leagues) if lg in getattr(sc.conf, "no_home", ())]
    got = []
    for x in (df, df.with_columns(hg=pl.when(late).then(9).otherwise(pl.col("hg")))):
        fit = sc.fit_as_of(x, as_of)
        d = laplace.training(x, sc.leagues, sc.cfg, as_of)
        sp = rd.of_data(d, fit, half_life(sc.cfg), taus[sex(item.group, gate)], gate["draws"],
                        laplace.rng_for(item.bundle, as_of), rd.rng_for(item.bundle, as_of),
                        held)  # fmt: skip
        got.append(None if sp is None else np.concatenate([sp.base.xs.ravel(), sp.path.ravel()]))
    if got[0] is None or got[1] is None:
        return (got[0] is None) != (got[1] is None)
    return not np.array_equal(got[0], got[1])


def _joined(got: list[tuple[pl.DataFrame, dict[str, int]]]) -> tuple[pl.DataFrame, dict[str, int]]:
    note = {k: sum(n[k] for _, n in got) for k in ("refits", "no range")}
    return pl.concat([r for r, _ in got]), note


def dev(items: list[r1.League], gate: dict[str, Any], run: Callable[..., Any] = map
        ) -> dict[str, Any]:  # fmt: skip
    """tau by sex from fit_seasons, then checks 1-4 on check_seasons."""
    first, note = _joined(list(run(_task, [(i, gate["fit_seasons"], None, gate) for i in items])))
    women = pl.col("group").is_in(gate["women"])
    fitted = {k: tau_of(first.filter(w), gate["bootstrap"])
              for k, w in (("men", ~women), ("women", women))}  # fmt: skip
    if any(v["tau"] is None for v in fitted.values()):
        return {"tau": fitted, "pass": False, "why": "no tau on the fit seasons"}
    taus = {k: float(v["tau"]) for k, v in fitted.items()}
    print(f"tau men {taus['men']:.3f}, women {taus['women']:.3f}", flush=True)
    runs, then = _joined(list(run(_task, [(i, gate["check_seasons"], taus, gate)
                                          for i in items])))  # fmt: skip
    v = r1.judge(runs, gate)
    seen = coverage(gate, taus, run)
    at = runs.select("league", "as_of").unique().sort("league", "as_of")
    pick = np.random.default_rng(laplace.SEED).choice(
        at.height, min(gate["leakage_refits"], at.height), replace=False)  # fmt: skip
    by = {i.league: i for i in items}
    moved = sum(run(leaks, [(by[at["league"][int(k)]], at["as_of"][int(k)], taus, gate)
                            for k in pick]))  # fmt: skip
    ok = v["pooled_ok"] and seen["ok"] and moved == 0
    shown = [i.league for i in items if i.group not in v["failed_groups"]]
    return {"tau": fitted, "taus": taus, **v, "coverage": seen,
            "leakage": {"refits": len(pick), "moved": int(moved)},
            "refits": {"fit seasons": note, "check seasons": then},
            "pass": bool(ok and shown), "shown": sorted(shown) if ok else []}  # fmt: skip


def _count(task: tuple[r1.League, dict[str, Any]]) -> tuple[str, dict[str, int]]:
    item, gate = task
    sc = scope(item.family, item.bundle)
    df = p6b.warm_flags(sc.load().drop("hg", "ag"), sc.cfg.min_warmup_matches)
    out = {"leagues": 1}
    for name in ("fit", "check"):
        rows = df.filter((pl.col("league_id") == item.league)
                         & pl.col("season").is_in(gate[f"{name}_seasons"]))  # fmt: skip
        k = 0
        for _, part in rows.group_by("season", maintain_order=True):
            for _, m in r1.windows(part, gate["run_matches"]):
                zero = np.zeros(m.height)
                k += len(r1.side_runs(m["home"].to_numpy(), m["away"].to_numpy(), zero,
                                      zero[None, :], m["warm"].to_numpy(), gate["run_matches"],
                                      gate["min_usable"]))  # fmt: skip
        out[f"{name} runs"] = k
    return item.group, out


def counts(items: list[r1.League], gate: dict[str, Any], run: Callable[..., Any] = map
           ) -> dict[str, dict[str, int]]:  # fmt: skip
    """Leagues and runs by group, from fixtures alone."""
    out: dict[str, dict[str, int]] = {}
    for group, c in run(_count, [(i, gate) for i in items]):
        had = out.setdefault(group, dict.fromkeys(c, 0))
        for k, x in c.items():
            had[k] += x
    return out


# ------------------------------------------------------------------------------------ CLI


def lines(v: dict[str, Any]) -> list[str]:
    def one(x: dict[str, Any]) -> str:
        if x["r"] is None:
            return "no runs"
        return f"r {x['r']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}], {x['runs']} runs"

    out = [f"D157 ranges with drift: {'PASS' if v['pass'] else 'FAIL'}"]
    for k, t in v.get("tau", {}).items():
        if t["tau"] is not None:
            out.append(f"- tau {k}: {t['tau']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}] a year "
                       f"(curvature alone r {t['curvature r']:.2f}), {t['runs']} runs")  # fmt: skip
    if "pooled" not in v:
        return [*out, f"- {v.get('why', '')}"]
    out.append(f"- {'pass' if v['pooled_ok'] else 'FAIL'}: 1 pooled {one(v['pooled'])}")
    out += [f"- {'FAIL' if g in v['failed_groups'] else 'pass'}: 2 {g} {one(x)}"
            for g, x in v["groups"].items()]  # fmt: skip
    if "coverage" in v:
        c, lk = v["coverage"], v["leakage"]
        out.append(f"- {'pass' if c['ok'] else 'FAIL'}: 3 a 90% range holds the truth "
                   f"{c['held']:.1%} of the time")  # fmt: skip
        out.append(f"- {'FAIL' if lk['moved'] else 'pass'}: 4 leakage {lk['moved']} of "
                   f"{lk['refits']}; refits {v['refits']}")  # fmt: skip
        out.append(f"- shown: {len(v['shown'])} leagues")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.ranges_drift")
    ap.add_argument("cmd", choices=("counts", "dev", "live"))
    ap.add_argument("--out", default="reports/ranges_drift")
    args = ap.parse_args(argv)

    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    gate, now, store = load_gate(), datetime.now(UTC), make_store(get_settings())
    key, taus, shown = f"{PREFIX}/{args.cmd}.json", dict[str, float](), set[int]()
    if args.cmd != "counts":
        if try_get(store, key) is not None:
            raise SystemExit(f"{args.cmd} has been judged already ({key}); it is read once")
        if now.weekday() == 0:
            raise SystemExit("no backtest on a Monday (the live refits run): try again tomorrow")
    if args.cmd == "live":
        if now < datetime.fromisoformat(gate["live"]["read_on"]).replace(tzinfo=UTC):
            raise SystemExit(f"the live check is read once, from {gate['live']['read_on']}")
        raw = try_get(store, f"{PREFIX}/dev.json")
        passed = json.loads(raw) if raw is not None else {}
        if not passed.get("pass"):
            raise SystemExit("the live check follows a dev pass (D157)")
        taus, shown = {k: float(x) for k, x in passed["taus"].items()}, set(passed["shown"])
    with get_session() as s:
        items = leagues(s, gate)
        s.rollback()
    with ProcessPoolExecutor(WORKERS) as pool:
        if args.cmd == "counts":
            got = counts(items, gate, pool.map)
            print(json.dumps(got, indent=1))
            print(
                {k: sum(c[k] for c in got.values()) for k in ("leagues", "fit runs", "check runs")}
            )
            return
        if args.cmd == "dev":
            v = dev(items, gate, pool.map)
        else:
            items = [i for i in items if i.league in shown]
            runs, note = _joined(list(pool.map(_live, [(i, taus, gate) for i in items])))
            v = r1.judge(runs, gate) | {"taus": taus, "refits": note}
            v["pass"] = v["pooled_ok"]
    v |= {"manifest": {"decision": gate["decision"], "code": _git_sha(), "seed": laplace.SEED,
                       "leagues": len(items), "read_at": now.isoformat()}}  # fmt: skip
    store.put(key, json.dumps(v).encode())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.cmd}.json").write_text(json.dumps(v, indent=1))
    print("\n".join(lines(v)))


if __name__ == "__main__":
    main()
