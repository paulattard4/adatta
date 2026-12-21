"""D153's checks: is the range beside a Phase 1a number the right width? (config/ranges_gate.yml)

A match's true chance is never seen, but a side's misses over several matches are: if its strength
is wrong, it beats or falls short of its forecasts again and again. r compares how much two matches
of one side miss together with how much the draws say they should.

    python -m adatta.eval.ranges counts   # leagues and runs; fits nothing, compares no result
    python -m adatta.eval.ranges dev      # once, never on a Monday: the width, then the checks
    python -m adatta.eval.ranges live     # once, from read_on, after a dev pass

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
from adatta.model import dixon_coles as dc
from adatta.model import laplace, ranges

Arr = NDArray[np.float64]
GATE_FILE = "config/ranges_gate.yml"
PREFIX = "ranges"
WORKERS = 4
WEEK = timedelta(days=7)
DONE_SHARE = 0.9  # a window ends once this share of the sides that will finish a run have
RUN_SCHEMA: dict[str, Any] = {
    "family": pl.Utf8, "group": pl.Utf8, "league": pl.Int64, "season": pl.Int64,
    "as_of": pl.Datetime("us", "UTC"), "n": pl.Int64, "seen": pl.Float64, "drawn": pl.Float64,
}  # fmt: skip


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    g: dict[str, Any] = yaml.safe_load(Path(path).read_text())["ranges_gate"]
    dev, locked = harness.load_config().dev_seasons, harness.load_config().holdout_seasons
    judged = [*g["fit_seasons"], *g["check_seasons"]]
    if set(judged) - set(dev) or set(judged) & set(locked) or len(set(judged)) != len(judged):
        raise ValueError(f"{path}: the width and its checks take each dev season once")
    return g


@dataclass(frozen=True)
class League:
    family: str
    group: str
    bundle: str
    league: int


def leagues(session: Any, gate: dict[str, Any]) -> list[League]:
    """Every league served on a Phase 1a point fit (`c2_serve.families`' champions)."""
    from adatta.sim import c2_serve

    out = []
    for fam in c2_serve.families():
        _, bundle_of, _ = fam.served(session)
        out += [League(fam.name, gate["groups"][fam.name], b, lg)
                for lg, b in sorted(bundle_of.items())]  # fmt: skip
    return out


def scope(family: str, bundle: str) -> tuple[Any, list[int], harness.EvalConfig]:
    """(the family's config, the bundle's leagues, the settings its live refits use)."""
    from adatta.eval import wclub
    from adatta.model import c2_live
    from adatta.sim import c2_serve

    conf = next(f for f in c2_serve.families() if f.name == family).config()
    cfg = c2_live.scoring_config()
    if family == "wclub":
        cfg = wclub.settings_for(cfg, conf, bundle)
    return conf, list(conf.bundles[bundle]), cfg


# ----------------------------------------------------------------------------- the runs


def windows(rows: pl.DataFrame, n: int) -> list[tuple[datetime, pl.DataFrame]]:
    """(refit Monday, its matches) for one league-season's fixtures: each window runs until
    DONE_SHARE of the sides that still have `n` matches to play have played them. The matches
    left when fewer than half the sides can finish a run are not used."""
    out: list[tuple[datetime, pl.DataFrame]] = []
    rows = rows.sort("kickoff", "match_id")
    while rows.height:
        start = harness.week_start(rows["kickoff"][0])
        sides = pl.concat([rows.select("kickoff", t=c) for c in ("home", "away")]).sort("kickoff")
        at = pl.col("kickoff").get(n - 1, null_on_oob=True)
        nth = sides.group_by("t").agg(pl.len().alias("n"), at)
        full = nth.filter(pl.col("n") >= n)["kickoff"].sort().to_list()
        if len(full) * 2 < nth.height or not full:
            break
        last = full[min(len(full) - 1, int(np.ceil(DONE_SHARE * len(full))) - 1)]
        end = harness.week_start(last) + WEEK
        out.append((start, rows.filter(pl.col("kickoff") < end)))
        rows = rows.filter(pl.col("kickoff") >= end)
    return out


def side_runs(home: Arr, away: Arr, miss: Arr, drawn: Arr, usable: NDArray[np.bool_], n: int,
              least: int) -> list[tuple[int, float, float]]:  # fmt: skip
    """(matches, seen, drawn) per side with at least `least` usable among its first `n` matches.
    `miss` is goal difference less forecast per match, `drawn` (draws, matches) each draw's
    goal difference less the draws' mean. Both sums hold only products of two different
    matches, so nothing within one match enters."""
    out = []
    for t in np.unique(np.concatenate([home, away])):
        at = np.flatnonzero((home == t) | (away == t))[:n]
        at = at[usable[at]]
        if len(at) < least:
            continue
        sign = np.where(home[at] == t, 1.0, -1.0)
        e, x = sign * miss[at], sign[None, :] * drawn[:, at]
        out.append((len(at), float(e.sum() ** 2 - (e**2).sum()),
                    float((x.sum(axis=1) ** 2 - (x**2).sum(axis=1)).mean())))  # fmt: skip
    return out


def runs_of(item: League, take: Callable[[pl.DataFrame], pl.DataFrame], scale: float,
            gate: dict[str, Any], df: pl.DataFrame | None = None
            ) -> tuple[pl.DataFrame, dict[str, int]]:  # fmt: skip
    """The runs of one league's matches that `take` keeps, each from its window's refit."""
    from adatta.model import backtest as bt

    conf, lgs, cfg = scope(item.family, item.bundle)
    df = bt._load(lgs) if df is None else df
    rows, note = [], {"refits": 0, "no range": 0}
    mine = take(df.filter(pl.col("league_id") == item.league))
    for (season,), part in mine.group_by("season", maintain_order=True):
        for as_of, m in windows(part, gate["run_matches"]):
            try:
                fit = ranges.fit_as_of(df, lgs, cfg, as_of, item.bundle, conf)
            except ValueError:  # nothing to train on yet
                continue
            note["refits"] += 1
            sp = ranges.spread(df, lgs, cfg, as_of, item.bundle, fit, scale, gate["draws"],
                               getattr(conf, "no_home", ()))  # fmt: skip
            if sp is None:
                note["no range"] += 1
                continue
            h, a = m["home"].to_numpy(), m["away"].to_numpy()
            prior = np.array([[fit.n_prior(int(t)) for t in side] for side in (h, a)])
            warm = prior.min(axis=0) >= cfg.min_warmup_matches
            miss, drawn = np.zeros(len(h)), np.zeros((gate["draws"], len(h)))
            centre = ranges.Spread(fit, laplace.pack(fit.params)[None, :])
            gd = (m["hg"] - m["ag"]).to_numpy().astype(np.float64)
            for i in np.flatnonzero(warm):
                lam, mu = centre.rates(int(h[i]), int(a[i]), item.league)
                miss[i] = gd[i] - float((lam - mu)[0])
                lam, mu = sp.rates(int(h[i]), int(a[i]), item.league)
                drawn[:, i] = (lam - mu) - (lam - mu).mean()
            rows += [{"family": item.family, "group": item.group, "league": item.league,
                      "season": int(season), "as_of": as_of, "n": k, "seen": s, "drawn": x}
                     for k, s, x in side_runs(h, a, miss, drawn, warm, gate["run_matches"],
                                              gate["min_usable"])]  # fmt: skip
    return pl.DataFrame(rows, schema=RUN_SCHEMA), note


# ----------------------------------------------------------------------- r and the checks


def ratio(runs: pl.DataFrame, sims: int, seed: int = laplace.SEED) -> dict[str, Any]:
    """r = seen / drawn over the runs, with a 95% bootstrap interval over league-seasons."""
    by = runs.group_by("league", "season").agg(pl.col("seen", "drawn").sum())
    by = by.sort("league", "season")
    s, d = by["seen"].to_numpy(), by["drawn"].to_numpy()
    if not len(s):
        return {"runs": 0, "clusters": 0, "r": None, "lo": None, "hi": None}
    ix = np.random.default_rng(seed).integers(0, len(s), (sims, len(s)))
    lo, hi = np.quantile(s[ix].sum(axis=1) / d[ix].sum(axis=1), [0.025, 0.975])
    return {"runs": runs.height, "clusters": len(s), "r": float(s.sum() / d.sum()),
            "lo": float(lo), "hi": float(hi)}  # fmt: skip


def pooled_ok(x: dict[str, Any], limits: Sequence[float]) -> bool:
    """Check 1: r inside the limits, its interval holding 1."""
    return x["r"] is not None and limits[0] <= x["r"] <= limits[1] and x["lo"] <= 1 <= x["hi"]


def group_fails(x: dict[str, Any], limits: Sequence[float]) -> bool:
    """Check 2: credibly off. No runs at all is a fail too: nothing was checked."""
    if x["r"] is None:
        return True
    return not limits[0] <= x["r"] <= limits[1] and not x["lo"] <= 1 <= x["hi"]


def judge(runs: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """Checks 1 and 2 on runs made with the scaled draws, and r by league (reported)."""
    n = gate["bootstrap"]
    groups = {g: ratio(runs.filter(pl.col("group") == g), n)
              for g in sorted(set(gate["groups"].values()))}  # fmt: skip
    pooled = ratio(runs, n)
    each = {str(lg): ratio(x, n) for (lg,), x in runs.group_by("league", maintain_order=True)}
    return {"pooled": pooled, "pooled_ok": pooled_ok(pooled, gate["pooled"]), "groups": groups,
            "failed_groups": [g for g, x in groups.items() if group_fails(x, gate["group"])],
            "leagues (reported)": each}  # fmt: skip


# ------------------------------------------------------------------- check 3, made-up scores


def drifted(p: dc.Params, d: dc.MatchData, half_life: float, drift: float,
            rng: np.random.Generator) -> dc.MatchData:  # fmt: skip
    """The training rows with made-up scores: each side's attack and defence are the refit's
    now, and wander back in time with yearly sd `drift`."""
    years = -np.log2(d.weight) * half_life / 365
    steps = np.arange(0, years.max() + 0.5, 0.25)
    walk = np.cumsum(np.concatenate([np.zeros((1, 2, d.n_teams)),
                                     rng.normal(0, drift / 2, (len(steps) - 1, 2, d.n_teams))]),
                     axis=0)  # fmt: skip
    at = np.minimum((years / 0.25).astype(int), len(steps) - 1)
    att, dfn = p.attack[None] + walk[:, 0], p.defence[None] + walk[:, 1]
    base = p.mu + p.mu_league[d.league]
    lam = np.exp(base + p.home_league[d.league] + att[at, d.home] - dfn[at, d.away])
    mu = np.exp(base + att[at, d.away] - dfn[at, d.home])
    return replace(d, hg=rng.poisson(lam).astype(np.int64), ag=rng.poisson(mu).astype(np.int64))


def imagined(task: tuple[str, str, float, float, dict[str, Any]]) -> dict[str, float]:
    """One bundle at one drift: r against the hidden truth, and how often the 90% range of a
    home win, draw and away win holds the true chance."""
    from adatta.model import backtest as bt
    from adatta.model import c2_live

    family, bundle, drift, scale, gate = task
    _, lgs, cfg = scope(family, bundle)
    half_life = cfg.phase1a_selected.half_life_days
    assert half_life is not None
    as_of = datetime.fromisoformat(gate["coverage_as_of"]).replace(tzinfo=UTC)
    df = bt._load(lgs)
    fit, d = c2_live.fit_as_of(df, lgs, cfg, as_of, bundle), laplace.training(df, lgs, cfg, as_of)
    recent = (d.league == 0) & (d.weight > 2 ** (-0.5 * 365 / half_life))
    teams = np.unique(np.concatenate([d.home[recent], d.away[recent]]))
    rng = np.random.default_rng([laplace.SEED, *bundle.encode(), round(drift * 100)])
    truth = ranges.Spread(fit, laplace.pack(fit.params)[None, :])
    seen = drawn = 0.0
    held = []
    for _ in range(gate["coverage_repeats"]):
        made = drifted(fit.params, d, half_life, drift, rng)
        p, _ = dc.fit(made, None)
        xs = ranges.draws(laplace.pack(p), made, rng, scale, gate["draws"])
        if xs is None:
            continue
        again = replace(fit, params=p)
        sp, mid = ranges.Spread(again, xs), ranges.Spread(again, laplace.pack(p)[None, :])
        order = rng.permutation(teams)
        for i, t in enumerate(order):
            others = [int(fit.team_ids[order[(i + k) % len(order)]]) for k in range(1, 9)]
            me, e, x = int(fit.team_ids[t]), [], []
            for k, o in enumerate(others):
                h, a, sign = (me, o, 1.0) if k % 2 else (o, me, -1.0)
                gd = [np.subtract(*s.rates(h, a, lgs[0])) for s in (truth, mid, sp)]
                e.append(sign * float(gd[0][0] - gd[1][0]))
                x.append(sign * (gd[2] - gd[2].mean()))
            ev, xv = np.array(e), np.stack(x, axis=1)
            seen += float(ev.sum() ** 2 - (ev**2).sum())
            drawn += float((xv.sum(axis=1) ** 2 - (xv**2).sum(axis=1)).mean())
            h, a = me, others[0]
            point = mid.chances(h, a, lgs[0], 12)[0]
            lo, hi = sp.interval(h, a, lgs[0], point, 12, tuple(gate["interval"]))
            true = truth.chances(h, a, lgs[0], 12)[0]
            held.append((lo <= true) & (true <= hi))
    return {"seen": seen, "drawn": drawn, "held": float(np.mean(held)), "n": len(held) * 3}


def coverage(gate: dict[str, Any], scale: float, run: Callable[..., Any] = map) -> dict[str, Any]:
    """Check 3: at the drift that makes full-width draws `scale` too narrow, how often the
    scaled range holds the truth (between drifts, by interpolation)."""
    at = gate["drifts"]
    tasks = [(f, b, x, scale, gate) for x in at for f, b in gate["coverage_bundles"]]
    got = list(run(imagined, tasks))
    n = len(gate["coverage_bundles"])
    rows = [got[i * n : (i + 1) * n] for i in range(len(at))]
    # r against the scaled draws; times the scale, against full-width ones
    r = [scale * sum(x["seen"] for x in g) / sum(x["drawn"] for x in g) for g in rows]
    held = [float(np.average([x["held"] for x in g], weights=[x["n"] for x in g])) for g in rows]
    drift = float(np.interp(scale, np.maximum.accumulate(r), at))
    share = float(np.interp(drift, at, held))
    lo, hi = gate["coverage"]
    return {"drift": drift, "held": share, "ok": bool(lo <= share <= hi and scale <= max(r)),
            "by drift": [{"drift": a, "r": b, "held": c}
                         for a, b, c in zip(at, r, held, strict=True)]}  # fmt: skip


# ---------------------------------------------------------------------------- the windows


def _seasons(which: Sequence[int]) -> pl.Expr:
    return pl.col("season").is_in(list(which))


def _task(task: tuple[League, list[int], float, dict[str, Any]]) -> tuple[Any, Any]:
    item, seasons, scale, gate = task
    if set(seasons) - set(harness.load_config().dev_seasons):
        raise harness.HoldoutLocked(f"dev seasons only, not {seasons}")
    return runs_of(item, lambda d: d.filter(_seasons(seasons)), scale, gate)


def _live(task: tuple[League, float, dict[str, Any]]) -> tuple[Any, Any]:
    item, scale, gate = task
    lo, hi = (datetime.fromisoformat(gate["live"][k]).replace(tzinfo=UTC)
              for k in ("opens", "closes"))  # fmt: skip
    keep = (pl.col("kickoff") >= lo) & (pl.col("kickoff") < hi)
    return runs_of(item, lambda d: d.filter(keep), scale, gate)


def leaks(task: tuple[League, datetime, float, dict[str, Any]]) -> bool:
    """Check 4: whether a refit's draws move when every score not final by it is changed."""
    from adatta.model import backtest as bt

    item, as_of, scale, gate = task
    conf, lgs, cfg = scope(item.family, item.bundle)
    df = bt._load(lgs)
    late = pl.col("kickoff") + timedelta(hours=cfg.result_available_after_hours) > as_of
    got = []
    for x in (df, df.with_columns(hg=pl.when(late).then(9).otherwise(pl.col("hg")))):
        fit = ranges.fit_as_of(x, lgs, cfg, as_of, item.bundle, conf)
        sp = ranges.spread(x, lgs, cfg, as_of, item.bundle, fit, scale, gate["draws"],
                           getattr(conf, "no_home", ()))  # fmt: skip
        got.append(None if sp is None else sp.xs)
    if got[0] is None or got[1] is None:
        return (got[0] is None) != (got[1] is None)
    return not np.array_equal(got[0], got[1])


def _joined(got: list[tuple[pl.DataFrame, dict[str, int]]]) -> tuple[pl.DataFrame, dict[str, int]]:
    note = {k: sum(n[k] for _, n in got) for k in ("refits", "no range")}
    return pl.concat([r for r, _ in got]), note


def dev(items: list[League], gate: dict[str, Any], run: Callable[..., Any] = map) -> dict[str, Any]:
    """The width from fit_seasons with full-width draws, then checks 1-4 on check_seasons."""
    first, note = _joined(list(run(_task, [(i, gate["fit_seasons"], 1.0, gate) for i in items])))
    width = ratio(first, gate["bootstrap"])
    if width["r"] is None or width["r"] <= 0:
        return {"width": width, "pass": False, "why": "no positive width on the fit seasons"}
    scale = float(width["r"])
    print(f"width {scale:.2f} [{width['lo']:.2f}, {width['hi']:.2f}]", flush=True)
    runs, then = _joined(list(run(_task, [(i, gate["check_seasons"], scale, gate)
                                          for i in items])))  # fmt: skip
    v = judge(runs, gate)
    seen = coverage(gate, scale, run)
    at = runs.select("league", "as_of").unique().sort("league", "as_of")
    pick = np.random.default_rng(laplace.SEED).choice(
        at.height, min(gate["leakage_refits"], at.height), replace=False)  # fmt: skip
    by = {i.league: i for i in items}
    moved = sum(run(leaks, [(by[at["league"][int(k)]], at["as_of"][int(k)], scale, gate)
                            for k in pick]))  # fmt: skip
    ok = v["pooled_ok"] and seen["ok"] and moved == 0
    shown = [i.league for i in items if i.group not in v["failed_groups"]]
    return {"width": width, "scale": scale, **v, "coverage": seen,
            "leakage": {"refits": len(pick), "moved": int(moved)},
            "refits": {"fit seasons": note, "check seasons": then},
            "pass": bool(ok and shown), "shown": sorted(shown) if ok else []}  # fmt: skip


def _count(task: tuple[League, dict[str, Any]]) -> tuple[str, dict[str, int]]:
    from adatta.model import backtest as bt

    item, gate = task
    _, lgs, cfg = scope(item.family, item.bundle)
    df = p6b.warm_flags(bt._load(lgs).drop("hg", "ag"), cfg.min_warmup_matches)
    out = {"leagues": 1}
    for name in ("fit", "check"):
        rows = df.filter((pl.col("league_id") == item.league) & _seasons(gate[f"{name}_seasons"]))
        n = 0
        for _, part in rows.group_by("season", maintain_order=True):
            for _, m in windows(part, gate["run_matches"]):
                zero = np.zeros(m.height)
                n += len(side_runs(m["home"].to_numpy(), m["away"].to_numpy(), zero, zero[None, :],
                                   m["warm"].to_numpy(), gate["run_matches"],
                                   gate["min_usable"]))  # fmt: skip
        out[f"{name} runs"] = n
    return item.group, out


def counts(items: list[League], gate: dict[str, Any], run: Callable[..., Any] = map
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

    out = [f"D153 ranges: {'PASS' if v['pass'] else 'FAIL'}"]
    if "width" in v:
        out.append(f"- width: {one(v['width'])}")
    if "pooled" not in v:
        return [*out, f"- {v['why']}"]
    out.append(f"- {'pass' if v['pooled_ok'] else 'FAIL'}: 1 pooled {one(v['pooled'])}")
    out += [f"- {'FAIL' if g in v['failed_groups'] else 'pass'}: 2 {g} {one(x)}"
            for g, x in v["groups"].items()]  # fmt: skip
    if "coverage" in v:
        c, lk = v["coverage"], v["leakage"]
        out.append(f"- {'pass' if c['ok'] else 'FAIL'}: 3 a 90% range holds the truth "
                   f"{c['held']:.1%} of the time at drift {c['drift']:.2f}")  # fmt: skip
        out.append(f"- {'FAIL' if lk['moved'] else 'pass'}: 4 leakage {lk['moved']} of "
                   f"{lk['refits']}; refits {v['refits']}")  # fmt: skip
        out.append(f"- shown: {len(v['shown'])} leagues")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.ranges")
    ap.add_argument("cmd", choices=("counts", "dev", "live"))
    ap.add_argument("--out", default="reports/ranges")
    args = ap.parse_args(argv)

    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    gate, now, store = load_gate(), datetime.now(UTC), make_store(get_settings())
    key, scale, shown = f"{PREFIX}/{args.cmd}.json", 0.0, set[int]()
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
            raise SystemExit("the live check follows a dev pass (D153)")
        scale, shown = float(passed["scale"]), set(passed["shown"])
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
            runs, note = _joined(list(pool.map(_live, [(i, scale, gate) for i in items])))
            v = judge(runs, gate) | {"scale": scale, "refits": note}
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
