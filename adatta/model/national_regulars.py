"""D115: missing regulars for national teams, the dev test (docs/BEYOND_LEAGUES_PLAN.md
"National teams: missing regulars"). The served national model plus one term,

    log lambda_home + beta (x_home - x_away) / 2,  log lambda_away - beta (x_home - x_away) / 2

x from past lineups (`adatta.features.regulars`), 0 for a side without one. Against the served
model's stored dev forecasts (run BASE): the same 151 weekly refits, the 2019-2023 matches where
at least one side has an x. The international holdout is never loaded.

    python -m adatta.model.national_regulars refits --part i/n --upload RUN
    python -m adatta.model.national_regulars sens --beta-sd S --upload RUN   # S 0.25 or 1
    python -m adatta.model.national_regulars judge --run RUN --parts n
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

from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.eval.harness import stamp
from adatta.features import regulars as rg
from adatta.model import continental as ct
from adatta.model import national as nt

PREFIX = f"{nt.PREFIX}/regulars"
VERSION = "v1"
BASE = "45135996978"  # the served model's dev run
SENS_SD = (0.5 * nt.BETA_SD, 2 * nt.BETA_SD)
MARGIN = 0.001  # D59 route 2: each paired 95% upper bound under +0.10%
SEGMENT_MAX = 0.010  # no checked segment worse by more than 1.0%
OUTCOMES = ("home", "draw", "away")
SAME = ("match_id", "kickoff", "type", "role", "home", "away", "conf_home", "conf_away", "hg", "ag")


def with_x(tg: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """The targets with each side's x and regulars (null without one) and the match's x: the
    home side's less the away side's, a missing one counting as 0."""
    out = tg
    for side in ("home", "away"):
        mine = x.select("match_id", pl.col("team_id").alias(side), pl.col("x").alias(f"x_{side}"),
                        pl.col("regulars").alias(f"regulars_{side}"))  # fmt: skip
        out = out.join(mine, on=["match_id", side], how="left")
    return out.with_columns(
        x=pl.col("x_home").fill_null(0.0) - pl.col("x_away").fill_null(0.0),
        has_x=pl.col("x_home").is_not_null() | pl.col("x_away").is_not_null(),
    ).sort("kickoff", "match_id")  # fmt: skip


def load(store: RawStore) -> tuple[pl.DataFrame, list[rg.TeamMatch]]:
    """The targets to the end of dev with x, and the lineups behind it."""
    from adatta.db.session import get_session

    with get_session() as s:
        tg = nt.targets(s, store)
        rows = rg.load(s, store, nt.HOLDOUT_FROM)
        s.rollback()
    return with_x(tg, rg.measure(rows)), rows


def baseline(store: RawStore) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(store.get(f"{nt.PREFIX}/reports/{BASE}/scored.parquet")))


def same_matches(dev: pl.DataFrame, base: pl.DataFrame) -> None:
    """The stored forecasts are of today's dev matches, as they stand now."""
    a = dev.select(SAME).sort("match_id")
    b = base.select(SAME).sort("match_id")
    if not a.rows() == b.rows():
        raise ValueError(f"not the baseline's matches: {a.height} now, {b.height} stored")


def _key(t: datetime, beta_sd: float) -> str:
    return f"{PREFIX}/{VERSION}/refits/b{beta_sd:g}/{stamp(t)}.npz"


def refit(store: RawStore, tg: pl.DataFrame, t: datetime, beta_sd: float = nt.BETA_SD
          ) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    post, diag = nt.cached_fit(store, tg, t, nt.FRIENDLY_WEIGHT, key=_key(t, beta_sd),
                               beta_sd=beta_sd)  # fmt: skip
    b = np.asarray(post["beta"])
    return post, {"as_of": t.isoformat(), **diag, "beta": [float(b.mean()), float(b.std())]}


def run_part(store: RawStore, tg: pl.DataFrame, part: tuple[int, int]
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    rows, diags = [], []
    for t in nt.refit_times(tg, *nt.DEV)[part[0] :: part[1]]:
        mine = tg.filter((pl.col("monday") == t) & nt.in_window(nt.DEV))
        post, d = refit(store, tg, t)
        p, _ = nt.predict(post, mine, t, int(d["n_months"]))
        rows.append(
            mine.with_columns(
                refit=pl.lit(t), **{f"b_{o}": pl.Series(p[:, k]) for k, o in enumerate(OUTCOMES)}
            )
        )
        diags.append({**d, "targets": mine.height})
        print(f"refit {t:%Y-%m-%d}: {d['n_train']} train, {mine.height} targets; "
              f"{d['seconds']:.0f} s; rhat {d['rhat']:.3f} div {d['divergences']:.0f}"
              f"{' (rerun)' if 'first_attempt' in d else ''}; failed "
              f"{','.join(d['failed']) or 'none'}; beta {d['beta'][0]:+.2f} (sd "
              f"{d['beta'][1]:.2f})", flush=True)  # fmt: skip
    return (pl.concat(rows) if rows else pl.DataFrame()), diags


def leakage(scored: pl.DataFrame, rows: list[rg.TeamMatch], diags: list[dict[str, Any]]
            ) -> dict[str, Any]:  # fmt: skip
    """Sampled targets: the refit is at the match's Monday and trained on matches final by
    then, and the match's x is the same from the lineups of earlier matches and its own alone."""
    rng = np.random.default_rng(nt.SEED)
    idx = rng.choice(scored.height, min(nt.LEAKAGE_N, scored.height), replace=False)
    end = {d["as_of"]: d["train_max_kickoff"] for d in diags}
    bad = 0
    for i in idx:
        r = scored.row(int(i), named=True)
        t, sides = r["refit"], (r["home"], r["away"])
        final = r["kickoff"] - nt.LAG
        cut = [m for m in rows if m.team_id in sides
               and (m.match_id == r["match_id"] or m.kickoff <= final)]  # fmt: skip
        again = with_x(scored[int(i)].select(*SAME), rg.measure(cut)).row(0, named=True)
        bad += not (
            t == r["monday"] <= r["kickoff"]
            and datetime.fromisoformat(end[t.isoformat()]) + nt.LAG <= t
            and (again["x_home"], again["x_away"]) == (r["x_home"], r["x_away"])
        )
    return {"n": len(idx), "changed": int(bad), "ok": bad == 0}


def shifts(diags: list[dict[str, Any]], sens: dict[str, list[float]]) -> dict[str, float]:
    """beta's move at the last refit under each other prior width, in its posterior sds."""
    mean, sd = max(diags, key=lambda d: d["as_of"])["beta"]
    return {k: abs(v[0] - mean) / max(sd, 1e-12) for k, v in sens.items()}


def judge(new: pl.DataFrame, base: pl.DataFrame, diags: list[dict[str, Any]],
          sens: dict[str, list[float]], leak: dict[str, Any]
          ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """D115 (a), the five checks. `sens` is beta's mean and sd by the prior's width."""
    from adatta.eval import calibration as cal
    from adatta.model import diagnostics as dg

    same_matches(new, base)
    if set(sens) != {f"{s:g}" for s in SENS_SD}:
        raise ValueError(f"prior widths judged: {sorted(sens)}")
    j = new.join(base.select("match_id", *[f"v0_{o}" for o in OUTCOMES]), on="match_id",
                 how="inner").filter("has_x").sort("kickoff", "match_id")  # fmt: skip
    y = ct.outcome(j["hg"].to_numpy(), j["ag"].to_numpy())
    p = j.select(*[f"b_{o}" for o in OUTCOMES]).to_numpy()
    q = j.select(*[f"v0_{o}" for o in OUTCOMES]).to_numpy()
    ll, llq, rp, rpq = ct.log_loss(p, y), ct.log_loss(q, y), ct.rps(p, y), ct.rps(q, y)
    scores = {"log loss": ct.paired(ll, llq), "RPS": ct.paired(rp, rpq)}
    upper = {"log loss": scores["log loss"]["hi"] / float(llq.mean()),
             "RPS": scores["RPS"]["hi"] / float(rpq.mean())}  # fmt: skip

    def part(sel: pl.Series) -> dict[str, float]:
        s = sel.fill_null(False).to_numpy()
        return ct.paired(ll[s], llq[s]) if s.sum() > 1 else {"n": int(s.sum())}

    within = {c: (j["conf_home"] == c) & (j["conf_away"] == c) for c in nt.CONFS}
    types = {k: j["type"] == k for k in nt.TYPES}
    segs = {k: part(s) for k, s in {**within, **types}.items()}
    checked = {k: v for k, v in segs.items() if v["n"] >= nt.MIN_SEGMENT}
    cross = {f"{c} {k}": part(s & u) for c, s in within.items() for k, u in types.items()}
    # the side with more of its 11 regulars missing, and the gap between the two sides
    n = pl.DataFrame({k: j[f"regulars_{k}"] for k in ("home", "away")})
    most = 11 - n.select(pl.min_horizontal("home", "away")).to_series()
    gap = (n["home"] - n["away"]).abs()
    missing = {"0-3 missing": part(most <= 3), "4-6": part((most >= 4) & (most <= 6)),
               "7 or more": part(most >= 7), "gap 0-1": part(gap <= 1),
               "gap 2-3": part((gap >= 2) & (gap <= 3)),
               "gap 4 or more": part(gap >= 4)}  # fmt: skip
    c85 = cal.check_1x2(p, q, y)
    moved = shifts(diags, sens)
    failing = [d for d in diags if not d["gates_ok"]]
    checks = {
        "1 log loss and RPS better, each upper bound under +0.10%":
            all(v["mean"] < 0 and upper[k] < MARGIN for k, v in scores.items()),
        f"2 no segment of {nt.MIN_SEGMENT} or more worse by > 1.0%":
            all(v["rel"] <= SEGMENT_MAX for v in checked.values()),
        "3 calibration (D85) against the served model":
            all(c.spread_ok and c.level_ok for c in c85.values()),
        "4 inference gates and prior sensitivity":
            not failing and all(v < dg.SENS_SHIFT_SD for v in moved.values()),
        "5 leakage": bool(leak["ok"]),
    }  # fmt: skip
    ok = all(checks.values())
    proven = ok and all(v["hi"] < 0 for v in scores.values())

    def show(v: dict[str, float]) -> str:
        if "mean" not in v:
            return f"n {v['n']}"
        return f"n {v['n']} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] ({v['rel']:+.2%})"

    def several(d: dict[str, dict[str, float]]) -> str:
        return "; ".join(f"{k} {show(v)}" for k, v in d.items() if v["n"])

    last = max(diags, key=lambda d: d["as_of"])
    lines = [
        "# Missing regulars for national teams on dev (D115)", "",
        f"{j.height} of {new.height} matches have an x, {len(diags)} refits. With the term minus "
        "the served model, negative is better:",
        *[f"- {k}: {show(v)}, upper bound {upper[k]:+.2%}" for k, v in scores.items()],
        f"- by segment, log loss (checked from {nt.MIN_SEGMENT} matches): {several(segs)}",
        *[f"- calibration, {o}: {cal.line(c)}" for o, c in c85.items()],
        f"- inference: {len(failing)} of {len(diags)} refits fail"
        + (f" ({', '.join(sorted({f for d in failing for f in d['failed']}))})" if failing else "")
        + f", worst R-hat {max(d['rhat'] for d in diags):.3f}; rerun "
        f"{sum('first_attempt' in d for d in diags)}",
        f"- prior sensitivity: beta {last['beta'][0]:+.3f} (sd {last['beta'][1]:.3f}) at the last "
        "refit; " + "; ".join(f"prior sd {k}: {sens[k][0]:+.3f}, shift {moved[k]:.2f} sd"
                              for k in sorted(sens, key=float)),
        f"- leakage: {leak['changed']} of {leak['n']} changed",
        f"Reported, log loss, continent by tournament: {several(cross)}",
        f"Reported, log loss, by regulars missing: {several(missing)}", "",
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**Missing regulars {'PASSES' if ok else 'FAILS'} on dev"
        + (" (proven better, route 1)" if proven else " (not worse, route 2)" if ok else "")
        + ".**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", {
        "passed": ok, "proven": proven, "checks": checks, "scores": scores, "segments": segs,
        "continent_by_tournament": cross, "missing": missing, "shifts": moved,
        "beta": last["beta"]}  # fmt: skip


# ----------------------------------------------------------------------------------- CLI


def _json(store: RawStore, key: str) -> Any:
    raw = try_get(store, key)
    if raw is None:
        raise SystemExit(f"missing {key}")
    return json.loads(raw)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="adatta.model.national_regulars")
    sub = ap.add_subparsers(dest="cmd", required=True)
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
    tg, lineups = load(store)
    dev, base = tg.filter(nt.in_window(nt.DEV)), baseline(store)
    same_matches(dev, base)
    times = nt.refit_times(tg, *nt.DEV)
    print(f"dev {dev.height} matches, {dev['has_x'].sum()} with an x; {len(times)} refits",
          flush=True)  # fmt: skip
    if args.cmd == "refits":
        i, n = (int(a) for a in args.part.split("/"))
        rows, diags = run_part(store, tg, (i, n))
        key = f"{PREFIX}/{args.upload}/{i}of{n}"
        buf = io.BytesIO()
        rows.write_parquet(buf, compression="zstd")
        store.put(key + ".parquet", buf.getvalue())
        store.put(key + ".json", json.dumps(diags, default=str).encode())
        print(f"part {i}/{n}: {len(diags)} refits, {rows.height} matches")
        return
    if args.cmd == "sens":
        _, d = refit(store, tg, times[-1], args.beta_sd)
        store.put(f"{PREFIX}/{args.upload}/sens_{args.beta_sd:g}.json",
                  json.dumps(d["beta"]).encode())  # fmt: skip
        print(f"prior sd {args.beta_sd:g}: beta {d['beta'][0]:+.3f} (sd {d['beta'][1]:.3f}); "
              f"failed {','.join(d['failed']) or 'none'}")  # fmt: skip
        return
    at = f"{PREFIX}/{args.run}"
    frames, diags = [], []
    for i in range(args.parts):
        diags += _json(store, f"{at}/{i}of{args.parts}.json")
        frames.append(pl.read_parquet(io.BytesIO(store.get(f"{at}/{i}of{args.parts}.parquet"))))
    new = pl.concat([x for x in frames if x.height]).sort("kickoff", "match_id")
    if sorted(d["as_of"] for d in diags) != [t.isoformat() for t in times]:
        raise SystemExit(f"incomplete: {len(diags)} of {len(times)} refits")
    sens = {f"{x:g}": _json(store, f"{at}/sens_{x:g}.json") for x in SENS_SD}
    text, rep = judge(new, base, diags, sens, leakage(new, lineups, diags))
    buf = io.BytesIO()
    new.write_parquet(buf, compression="zstd")
    store.put(f"{at}/scored.parquet", buf.getvalue())
    store.put(f"{at}/verdict.json", json.dumps({**rep, "diags": diags}, default=str).encode())
    print(text)


if __name__ == "__main__":
    main()
