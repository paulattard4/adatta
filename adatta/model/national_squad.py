"""D150: the national squad offset, the dev test (docs/BEYOND_LEAGUES_PLAN.md "National squad
offset: the dev build"). The served national model plus one term,

    log lambda_home + beta (x_home - x_away) / 2,  log lambda_away - beta (x_home - x_away) / 2

x being how much stronger or weaker a UEFA side's recent squads are, by their clubs, than its
own usual (`adatta.features.squad_offset`), 0 where unknown. Against the served model on today's
host roles (D126's base arm, run BASE): the same 151 weekly refits, the 2019-2023 matches where
at least one side has an x. The international holdout is never loaded.

    python -m adatta.model.national_squad prepare --upload RUN       # x, and the leakage check
    python -m adatta.model.national_squad refits --part i/n --upload RUN
    python -m adatta.model.national_squad sens --beta-sd S --upload RUN   # S 0.25 or 1
    python -m adatta.model.national_squad judge --run RUN --parts n
One backtest-type run at a time, never on a Monday. The repo is public: logs carry metrics,
never data; match rows and draws go to R2.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from adatta.adapters.storage import RawStore, make_store
from adatta.config import get_settings
from adatta.eval.harness import stamp
from adatta.features import squad_coverage as sq
from adatta.features import squad_offset as so
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model.national_regulars import MARGIN, OUTCOMES, SAME, SEGMENT_MAX, SENS_SD, _json

PREFIX = f"{nt.PREFIX}/squad"
VERSION = "v1"
BASE = "48629053709"  # D126's dev run: its base arm is the served model on today's host roles
LEAK_TOL = 1e-9


def with_x(tg: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """The targets with each side's x (null without one) and the match's: the home side's less
    the away side's, a missing one counting as 0."""
    out = tg
    for side in ("home", "away"):
        mine = x.select("match_id", pl.col("team_id").alias(side), pl.col("x").alias(f"x_{side}"))
        out = out.join(mine, on=["match_id", side], how="left")
    h, a = pl.col("x_home"), pl.col("x_away")
    return out.with_columns(
        x=h.fill_null(0.0) - a.fill_null(0.0), has_x=h.is_not_null() | a.is_not_null(),
        both_x=h.is_not_null() & a.is_not_null(),
    ).sort("kickoff", "match_id")  # fmt: skip


def baseline(store: RawStore) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(store.get(f"{nt.PREFIX}/travel/{BASE}/scored.parquet")))


def same_matches(dev: pl.DataFrame, base: pl.DataFrame) -> None:
    """The stored forecasts are of today's dev matches, as they stand now."""
    if not (dev.select(SAME).sort("match_id").rows() == base.select(SAME).sort("match_id").rows()):
        raise ValueError(f"not the baseline's matches: {dev.height} now, {base.height} stored")


def _put(store: RawStore, key: str, frame: pl.DataFrame) -> None:
    buf = io.BytesIO()
    frame.write_parquet(buf, compression="zstd")
    store.put(key, buf.getvalue())


def leakage(raw: so.Raw, tg: pl.DataFrame, n: int = nt.LEAKAGE_N) -> dict[str, Any]:
    """Check 6: the x of sampled dev matches from only what was final by then: the sides'
    earlier lineups, their players' clubs, and club results (so the Elo and league levels)."""
    dev = tg.filter(nt.in_window(nt.DEV) & pl.col("has_x"))
    idx = np.random.default_rng(nt.SEED).choice(dev.height, min(n, dev.height), replace=False)
    bad = 0
    for i in idx:
        r = dev.row(int(i), named=True)
        mid, sides = r["match_id"], {r["home"], r["away"]}
        cut = raw.until(r["kickoff"] - sq.LEAD, mid, sides)
        again = {
            t: v for t, v in so.measure(cut.squads(), {mid}).select("team_id", "x").iter_rows()
        }
        for side in ("home", "away"):
            was, now = r[f"x_{side}"], again.get(r[side])
            same = was is now is None or (was is not None and now is not None
                                          and abs(was - now) <= LEAK_TOL)  # fmt: skip
            bad += not same
    return {"n": len(idx), "changed": int(bad), "ok": bad == 0 and len(idx) > 0}


def prepare(store: RawStore, run: str) -> None:
    from adatta.db.session import get_session
    from adatta.features import regulars as rg

    with get_session() as s:
        tg = nt.targets(s, store)
        raw = so.load(s, store, nt.HOLDOUT_FROM)
        known = rg.measure(rg.load(s, store, nt.HOLDOUT_FROM)).filter(pl.col("x").is_not_null())
        s.rollback()
    same_matches(tg.filter(nt.in_window(nt.DEV)), baseline(store))
    out = with_x(tg, so.measure(raw.squads())).with_columns(
        has_regulars=pl.col("match_id").is_in(known["match_id"].unique().to_list()))  # fmt: skip
    leak = leakage(raw, out)
    _put(store, f"{PREFIX}/{run}/targets.parquet", out)
    store.put(f"{PREFIX}/{run}/leakage.json", json.dumps(leak).encode())
    dev = out.filter(nt.in_window(nt.DEV))
    print(f"dev {dev.height} matches, {dev['has_x'].sum()} with an x ({dev['both_x'].sum()} on "
          f"both sides), x sd {dev.filter('has_x')['x'].std():.3f} goals; training matches with an "
          f"x {out['has_x'].sum()} of {out.height}; leakage {leak['changed']} of {leak['n']}",
          flush=True)  # fmt: skip


def targets(store: RawStore, run: str) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/{run}/targets.parquet")))


def refit(store: RawStore, tg: pl.DataFrame, t: datetime, run: str,
          beta_sd: float = nt.BETA_SD) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    key = f"{PREFIX}/{VERSION}/refits/{run}/b{beta_sd:g}/{stamp(t)}.npz"
    post, diag = nt.cached_fit(store, tg, t, nt.FRIENDLY_WEIGHT, key=key, beta_sd=beta_sd)
    b = np.asarray(post["beta"])
    lo, hi = np.quantile(b, [0.025, 0.975])
    return post, {"as_of": t.isoformat(), **diag, "beta": [float(b.mean()), float(b.std())],
                  "beta_95": [float(lo), float(hi)]}  # fmt: skip


def run_part(store: RawStore, tg: pl.DataFrame, run: str, part: tuple[int, int],
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    rows, diags = [], []
    for t in nt.refit_times(tg, *nt.DEV)[part[0] :: part[1]]:
        mine = tg.filter((pl.col("monday") == t) & nt.in_window(nt.DEV))
        post, d = refit(store, tg, t, run)
        p, _ = nt.predict(post, mine, t, int(d["n_months"]))
        rows.append(mine.with_columns(
            refit=pl.lit(t), **{f"b_{o}": pl.Series(p[:, k]) for k, o in enumerate(OUTCOMES)}
        ))  # fmt: skip
        diags.append({**d, "targets": mine.height})
        print(f"refit {t:%Y-%m-%d}: {d['n_train']} train, {mine.height} targets; "
              f"{d['seconds']:.0f} s; rhat {d['rhat']:.3f} div {d['divergences']:.0f}"
              f"{' (rerun)' if 'first_attempt' in d else ''}; failed "
              f"{','.join(d['failed']) or 'none'}", flush=True)  # fmt: skip
    return (pl.concat(rows) if rows else pl.DataFrame()), diags


def judge(new: pl.DataFrame, base: pl.DataFrame, diags: list[dict[str, Any]],
          sens: dict[str, list[float]], leak: dict[str, Any]
          ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """D150 (a), the six checks. `sens` is beta's mean and sd by the prior's width."""
    from adatta.eval import calibration as cal
    from adatta.model import diagnostics as dg
    from adatta.model.national_regulars import shifts

    same_matches(new, base)
    if set(sens) != {f"{s:g}" for s in SENS_SD}:
        raise ValueError(f"prior widths judged: {sorted(sens)}")
    j = new.join(base.select("match_id", *[f"base_{o}" for o in OUTCOMES]), on="match_id",
                 how="inner").filter("has_x").sort("kickoff", "match_id")  # fmt: skip
    y = ct.outcome(j["hg"].to_numpy(), j["ag"].to_numpy())
    p = j.select(*[f"b_{o}" for o in OUTCOMES]).to_numpy()
    q = j.select(*[f"base_{o}" for o in OUTCOMES]).to_numpy()
    ll, llq, rp, rpq = ct.log_loss(p, y), ct.log_loss(q, y), ct.rps(p, y), ct.rps(q, y)
    scores = {"log loss": ct.paired(ll, llq), "RPS": ct.paired(rp, rpq)}
    upper = {"log loss": scores["log loss"]["hi"] / float(llq.mean()),
             "RPS": scores["RPS"]["hi"] / float(rpq.mean())}  # fmt: skip

    def part(sel: pl.Series) -> dict[str, float]:
        s = sel.fill_null(False).to_numpy()
        return ct.paired(ll[s], llq[s]) if s.sum() > 1 else {"n": int(s.sum())}

    segs = {"both sides": part(j["both_x"]), "one side": part(~j["both_x"]),
            **{k: part(j["type"] == k) for k in nt.TYPES}}  # fmt: skip
    checked = {k: v for k, v in segs.items() if v["n"] >= nt.MIN_SEGMENT}
    years = {str(k): part(j["kickoff"].dt.year() == k)
             for k in sorted(j["kickoff"].dt.year().unique().to_list())}  # fmt: skip
    comps = {str(k): part(j["league_id"] == k) for k in sorted(j["league_id"].unique().to_list())}
    overlap = {"D115's x known": part(j["has_regulars"]), "not known": part(~j["has_regulars"])}
    c85 = cal.check_1x2(p, q, y)
    moved = shifts(diags, sens)
    failing = [d for d in diags if not d["gates_ok"]]
    last = max(diags, key=lambda d: d["as_of"])
    checks = {
        "1 log loss and RPS better, each upper bound under +0.10%":
            all(v["mean"] < 0 and upper[k] < MARGIN for k, v in scores.items()),
        "2 beta's 95% interval above 0 at the last refit": last["beta_95"][0] > 0,
        f"3 no segment of {nt.MIN_SEGMENT} or more worse by > 1.0%":
            all(v["rel"] <= SEGMENT_MAX for v in checked.values()),
        "4 calibration (D85) against the served model":
            all(c.spread_ok and c.level_ok for c in c85.values()),
        "5 inference gates and prior sensitivity":
            not failing and all(v < dg.SENS_SHIFT_SD for v in moved.values()),
        "6 leakage": bool(leak["ok"]),
    }  # fmt: skip
    ok = all(checks.values())
    proven = ok and all(v["hi"] < 0 for v in scores.values())

    def show(v: dict[str, float]) -> str:
        if "mean" not in v:
            return f"n {v['n']}"
        return f"n {v['n']} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] ({v['rel']:+.2%})"

    def several(d: dict[str, dict[str, float]]) -> str:
        return "; ".join(f"{k} {show(v)}" for k, v in d.items() if v["n"])

    lines = [
        "# National squad offset on dev (D150)", "",
        f"{j.height} of {new.height} matches have an x, {len(diags)} refits. With the term minus "
        "the served model, negative is better:",
        *[f"- {k}: {show(v)}, upper bound {upper[k]:+.2%}" for k, v in scores.items()],
        f"- beta {last['beta'][0]:+.3f} [{last['beta_95'][0]:+.3f}, {last['beta_95'][1]:+.3f}] at "
        "the last refit; " + "; ".join(f"prior sd {k}: {sens[k][0]:+.3f}, shift {moved[k]:.2f} sd"
                                       for k in sorted(sens, key=float)),
        f"- by segment, log loss (checked from {nt.MIN_SEGMENT} matches): {several(segs)}",
        *[f"- calibration, {o}: {cal.line(c)}" for o, c in c85.items()],
        f"- inference: {len(failing)} of {len(diags)} refits fail"
        + (f" ({', '.join(sorted({f for d in failing for f in d['failed']}))})" if failing else "")
        + f", worst R-hat {max(d['rhat'] for d in diags):.3f}; rerun "
        f"{sum('first_attempt' in d for d in diags)}",
        f"- leakage: {leak['changed']} of {leak['n']} changed",
        f"Reported, log loss, by competition: {several(comps)}",
        f"Reported, log loss, by year: {several(years)}",
        f"Reported, log loss, overlap with O18: {several(overlap)}", "",
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**The squad offset {'PASSES' if ok else 'FAILS'} on dev"
        + (" (proven better, route 1)" if proven else " (not worse, route 2)" if ok else "")
        + ".**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", {
        "passed": ok, "proven": proven, "checks": checks, "scores": scores, "segments": segs,
        "competitions": comps, "years": years, "overlap": overlap, "shifts": moved,
        "beta": last["beta"], "beta_95": last["beta_95"], "leakage": leak}  # fmt: skip


# ----------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="adatta.model.national_squad")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("prepare", help="x for every match, checked for leakage")
    r.add_argument("--upload", required=True)
    f = sub.add_parser("refits", help="every n-th dev refit from the i-th")
    f.add_argument("--part", default="0/1")
    f.add_argument("--upload", required=True)
    s = sub.add_parser("sens", help="the last dev refit under another prior width")
    s.add_argument("--beta-sd", type=float, choices=SENS_SD, required=True)
    s.add_argument("--upload", required=True)
    v = sub.add_parser("judge")
    v.add_argument("--run", required=True)
    v.add_argument("--parts", type=int, required=True)
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    if args.cmd == "prepare":
        prepare(store, args.upload)
        return
    run = args.run if args.cmd == "judge" else args.upload
    tg, at = targets(store, run), f"{PREFIX}/{run}"
    times = nt.refit_times(tg, *nt.DEV)
    if args.cmd == "refits":
        i, n = (int(a) for a in args.part.split("/"))
        rows, diags = run_part(store, tg, run, (i, n))
        _put(store, f"{at}/{i}of{n}.parquet", rows)
        store.put(f"{at}/{i}of{n}.json", json.dumps(diags, default=str).encode())
        print(f"part {i}/{n}: {len(diags)} refits, {rows.height} matches")
        return
    if args.cmd == "sens":
        _, d = refit(store, tg, times[-1], run, args.beta_sd)
        store.put(f"{at}/sens_{args.beta_sd:g}.json", json.dumps(d["beta"]).encode())
        print(f"prior sd {args.beta_sd:g}: failed {','.join(d['failed']) or 'none'}")
        return
    frames, diags = [], []
    for i in range(args.parts):
        diags += _json(store, f"{at}/{i}of{args.parts}.json")
        frames.append(pl.read_parquet(io.BytesIO(store.get(f"{at}/{i}of{args.parts}.parquet"))))
    new = pl.concat([x for x in frames if x.height]).sort("kickoff", "match_id")
    if sorted(d["as_of"] for d in diags) != [t.isoformat() for t in times]:
        raise SystemExit(f"incomplete: {len(diags)} of {len(times)} refits")
    sens = {f"{x:g}": _json(store, f"{at}/sens_{x:g}.json") for x in SENS_SD}
    text, rep = judge(new, baseline(store), diags, sens, _json(store, f"{at}/leakage.json"))
    _put(store, f"{at}/scored.parquet", new)
    store.put(f"{at}/verdict.json", json.dumps({**rep, "diags": diags}, default=str).encode())
    print(text)


if __name__ == "__main__":
    main()
