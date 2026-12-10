"""D126: national travel, the dev test (docs/BEYOND_LEAGUES_PLAN.md "National travel"). The
served national model plus one term,

    log lambda_home + tau x,  log lambda_away - tau x,  tau ~ Normal(0, 0.03)

x being the away side's trip less the home side's, in 1,000 km (`adatta.features.national_travel`),
0 where a ground or a base is unknown. D127 corrected the host roles after the served model's dev
run, so the baseline is refitted here: arm "base" is the served model on today's roles, arm
"travel" the same with the term, on the same 151 weekly refits of 2019-2023. The verdict also
reports how far the base arm moved from the served model's stored dev forecasts (run BASE), the
roles' effect alone. The international holdout is never loaded.

    python -m adatta.model.national_travel refits --arm base|travel --part i/n --upload RUN
    python -m adatta.model.national_travel sens --tau-sd S --upload RUN   # S 0.015 or 0.06
    python -m adatta.model.national_travel judge --run RUN --parts n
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
from adatta.features import national_travel as tv
from adatta.model import continental as ct
from adatta.model import national as nt

PREFIX = f"{nt.PREFIX}/travel"
VERSION = "v1"
BASE = "45135996978"  # the served model's dev run (roles before D127)
ARMS = ("base", "travel")
SENS_SD = (0.5 * nt.TAU_SD, 2 * nt.TAU_SD)
MARGIN = 0.001  # D59 route 2: each paired 95% upper bound under +0.10%
SEGMENT_MAX = 0.010  # no checked segment worse by more than 1.0%
OUTCOMES = ("home", "draw", "away")
SAME = ("match_id", "kickoff", "type", "role", "home", "away", "conf_home", "conf_away", "hg", "ag")
TRAVEL = ("trip_home", "trip_away", "travel", "has_trip")
# trip bands on x, 1,000 km (the gain is reported by band and each band is a checked segment)
BANDS = (("x below 0", -np.inf, 0.0), ("x 0-2", 0.0, 2.0), ("x 2-5", 2.0, 5.0),
         ("x 5 or more", 5.0, np.inf))  # fmt: skip


def load(store: RawStore) -> tuple[pl.DataFrame, dict[int, tv.Point]]:
    """The targets to the end of dev, each with its trips and travel, and the placed grounds."""
    from adatta.db.session import get_session

    with get_session() as s:
        tg = nt.targets(s, store)
        where = tv.match_grounds(s, tg["match_id"].to_list())
        s.rollback()
    return tv.with_travel(tg, where), where


def arm_frame(tg: pl.DataFrame, arm: str) -> pl.DataFrame:
    """What the arm's fits see: the base arm has no travel column, so no term."""
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r}")
    return tg if arm == "travel" else tg.drop(*TRAVEL)


def _key(arm: str, t: datetime, tau_sd: float = nt.TAU_SD) -> str:
    name = "base" if arm == "base" else f"t{tau_sd:g}"
    return f"{PREFIX}/{VERSION}/refits/{name}/{stamp(t)}.npz"


def refit(store: RawStore, tg: pl.DataFrame, t: datetime, arm: str,
          tau_sd: float = nt.TAU_SD) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    more = {"tau_sd": tau_sd} if arm == "travel" else {}
    post, diag = nt.cached_fit(store, arm_frame(tg, arm), t, nt.FRIENDLY_WEIGHT,
                               key=_key(arm, t, tau_sd), **more)  # fmt: skip
    out = {"as_of": t.isoformat(), "arm": arm, **diag}
    if "tau" in post:
        tau = np.asarray(post["tau"])
        out["tau"] = [float(tau.mean()), float(tau.std())]
    return post, out


def run_part(store: RawStore, tg: pl.DataFrame, arm: str, part: tuple[int, int]
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    rows, diags = [], []
    frame = arm_frame(tg, arm)
    for t in nt.refit_times(tg, *nt.DEV)[part[0] :: part[1]]:
        mine = frame.filter((pl.col("monday") == t) & nt.in_window(nt.DEV))
        post, d = refit(store, tg, t, arm)
        p, _ = nt.predict(post, mine, t, int(d["n_months"]))
        rows.append(mine.select(*SAME).with_columns(
            refit=pl.lit(t), **{f"{arm}_{o}": pl.Series(p[:, k]) for k, o in enumerate(OUTCOMES)}
        ))  # fmt: skip
        diags.append({**d, "targets": mine.height})
        tau = f"; tau {d['tau'][0]:+.3f} (sd {d['tau'][1]:.3f})" if "tau" in d else ""
        print(f"{arm} refit {t:%Y-%m-%d}: {d['n_train']} train, {mine.height} targets; "
              f"{d['seconds']:.0f} s; rhat {d['rhat']:.3f} div {d['divergences']:.0f}"
              f"{' (rerun)' if 'first_attempt' in d else ''}; failed "
              f"{','.join(d['failed']) or 'none'}{tau}", flush=True)  # fmt: skip
    return (pl.concat(rows) if rows else pl.DataFrame()), diags


def combined(tg: pl.DataFrame, arms: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The dev targets with both arms' forecasts; each arm must have forecast every dev match
    as it stands now."""
    dev = tg.filter(nt.in_window(nt.DEV))
    out = dev
    for arm in ARMS:
        a = arms[arm]
        if not a.select(SAME).sort("match_id").rows() == dev.select(SAME).sort("match_id").rows():
            raise ValueError(f"arm {arm}: not today's dev matches ({a.height} of {dev.height})")
        out = out.join(a.select("match_id", "refit", *[f"{arm}_{o}" for o in OUTCOMES]),
                       on="match_id", how="left", suffix=f"_{arm}")  # fmt: skip
    if not (out["refit"] == out["refit_travel"]).all():
        raise ValueError("the arms' refits differ")
    return out.drop("refit_travel").sort("kickoff", "match_id")


def _probs(j: pl.DataFrame, prefix: str) -> np.ndarray:
    return j.select(*[f"{prefix}_{o}" for o in OUTCOMES]).to_numpy()


def roles_effect(scored: pl.DataFrame, stored: pl.DataFrame) -> dict[str, Any]:
    """The base arm against the served model's stored dev forecasts (roles before D127), on the
    matches both have: reported, not judged."""
    j = scored.join(stored.select("match_id", pl.col("role").alias("role_then"),
                                  *[f"v0_{o}" for o in OUTCOMES]),
                    on="match_id", how="inner")  # fmt: skip
    y = ct.outcome(j["hg"].to_numpy(), j["ag"].to_numpy())
    p, q = _probs(j, "base"), _probs(j, "v0")
    changed = (j["role"] != j["role_then"]).to_numpy()
    out: dict[str, Any] = {"n": j.height, "roles_changed": int(changed.sum()),
                           "log loss": ct.paired(ct.log_loss(p, y), ct.log_loss(q, y)),
                           "RPS": ct.paired(ct.rps(p, y), ct.rps(q, y))}  # fmt: skip
    if changed.sum() > 1:
        out["changed log loss"] = ct.paired(ct.log_loss(p[changed], y[changed]),
                                            ct.log_loss(q[changed], y[changed]))  # fmt: skip
    return out


def shifts(diags: list[dict[str, Any]], sens: dict[str, list[float]]) -> dict[str, float]:
    """tau's move at the last refit under each other prior width, in its posterior sds."""
    mean, sd = max((d for d in diags if "tau" in d), key=lambda d: d["as_of"])["tau"]
    return {k: abs(v[0] - mean) / max(sd, 1e-12) for k, v in sens.items()}


def leakage(scored: pl.DataFrame, tg: pl.DataFrame, where: dict[int, tv.Point],
            diags: list[dict[str, Any]]) -> dict[str, Any]:  # fmt: skip
    """Sampled targets: the refit is at the match's Monday and trained on matches final by
    then, and the match's trips are the same from the matches final by its Monday and its own
    ground alone."""
    rng = np.random.default_rng(nt.SEED)
    idx = rng.choice(scored.height, min(nt.LEAKAGE_N, scored.height), replace=False)
    end = {(d["arm"], d["as_of"]): d["train_max_kickoff"] for d in diags}
    bad = 0
    for i in idx:
        r = scored.row(int(i), named=True)
        t = r["refit"]
        cut = tg.filter((pl.col("kickoff") + nt.LAG <= r["monday"])
                        | (pl.col("match_id") == r["match_id"]))  # fmt: skip
        again = tv.trips(cut, where).filter(pl.col("match_id") == r["match_id"]).row(0, named=True)
        bad += not (
            t == r["monday"] <= r["kickoff"]
            and all(datetime.fromisoformat(end[(a, t.isoformat())]) + nt.LAG <= t for a in ARMS)
            and all(again[k] == r[k] for k in TRAVEL)
        )
    return {"n": len(idx), "changed": int(bad), "ok": bad == 0}


def judge(scored: pl.DataFrame, diags: list[dict[str, Any]], sens: dict[str, list[float]],
          leak: dict[str, Any], stored: pl.DataFrame | None = None
          ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """D126, the five checks, the travel arm against the base arm on every dev match. `sens` is
    tau's mean and sd by the prior's width; `stored` the served model's stored dev forecasts."""
    from adatta.eval import calibration as cal
    from adatta.model import diagnostics as dg

    if set(sens) != {f"{s:g}" for s in SENS_SD}:
        raise ValueError(f"prior widths judged: {sorted(sens)}")
    j = scored.sort("kickoff", "match_id")
    y = ct.outcome(j["hg"].to_numpy(), j["ag"].to_numpy())
    p, q = _probs(j, "travel"), _probs(j, "base")
    ll, llq, rp, rpq = ct.log_loss(p, y), ct.log_loss(q, y), ct.rps(p, y), ct.rps(q, y)
    scores = {"log loss": ct.paired(ll, llq), "RPS": ct.paired(rp, rpq)}
    upper = {"log loss": scores["log loss"]["hi"] / float(llq.mean()),
             "RPS": scores["RPS"]["hi"] / float(rpq.mean())}  # fmt: skip

    def part(sel: pl.Series) -> dict[str, float]:
        s = sel.fill_null(False).to_numpy()
        return ct.paired(ll[s], llq[s]) if s.sum() > 1 else {"n": int(s.sum())}

    within = {c: (j["conf_home"] == c) & (j["conf_away"] == c) for c in nt.CONFS}
    types = {k: j["type"] == k for k in nt.TYPES}
    x = j["travel"]
    bands = {"no trip": ~j["has_trip"],
             **{k: j["has_trip"] & (x >= lo) & (x < hi) for k, lo, hi in BANDS}}  # fmt: skip
    segs = {k: part(s) for k, s in {**within, **types, **bands}.items()}
    checked = {k: v for k, v in segs.items() if v["n"] >= nt.MIN_SEGMENT}
    roles = {r: part(j["role"] == r) for r in ("home", "swapped", "neutral", "unknown")}
    c85 = cal.check_1x2(p, q, y)
    travel = [d for d in diags if d["arm"] == "travel"]
    moved = shifts(travel, sens)
    failing = [d for d in diags if not d["gates_ok"]]
    checks = {
        "1 log loss and RPS better, each upper bound under +0.10%":
            all(v["mean"] < 0 and upper[k] < MARGIN for k, v in scores.items()),
        f"2 no segment of {nt.MIN_SEGMENT} or more worse by > 1.0%":
            all(v["rel"] <= SEGMENT_MAX for v in checked.values()),
        "3 calibration (D85) against the base arm":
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

    last = max(travel, key=lambda d: d["as_of"])
    trips = j.filter("has_trip")

    def med(c: str) -> float:
        return float(np.median(trips[c].to_numpy()))

    eff = None if stored is None else roles_effect(j, stored)
    lines = [
        "# National travel on dev (D126)", "",
        f"{j.height} matches, {trips.height} with both trips; {len(travel)} refits per arm. "
        "The travel arm minus the base arm (the served model on today's roles), negative is "
        "better:",
        *[f"- {k}: {show(v)}, upper bound {upper[k]:+.2%}" for k, v in scores.items()],
        f"- by segment, log loss (checked from {nt.MIN_SEGMENT} matches): {several(segs)}",
        *[f"- calibration, {o}: {cal.line(c)}" for o, c in c85.items()],
        f"- inference: {len(failing)} of {len(diags)} refits fail (both arms)"
        + (f" ({', '.join(sorted({f for d in failing for f in d['failed']}))})" if failing else "")
        + f", worst R-hat {max(d['rhat'] for d in diags):.3f}; rerun "
        f"{sum('first_attempt' in d for d in diags)}",
        f"- prior sensitivity: tau {last['tau'][0]:+.4f} (sd {last['tau'][1]:.4f}) per 1,000 km "
        "at the last refit; " + "; ".join(f"prior sd {k}: {sens[k][0]:+.4f}, shift "
                                          f"{moved[k]:.2f} sd" for k in sorted(sens, key=float)),
        f"- leakage: {leak['changed']} of {leak['n']} changed",
        f"Reported, log loss by host role: {several(roles)}",
        (f"Reported, trips: away side median {med('trip_away'):.0f} km, home side median "
         f"{med('trip_home'):.0f} km; x median {med('travel'):.2f}"
         if trips.height else "Reported, trips: none"),
    ]  # fmt: skip
    if eff is not None:
        lines.append(
            f"Reported, the roles' effect (D127): the base arm minus the stored served forecasts "
            f"on {eff['n']} matches, {eff['roles_changed']} with a changed role: log loss "
            f"{show(eff['log loss'])}; RPS {show(eff['RPS'])}"
            + (f"; the changed ones, log loss {show(eff['changed log loss'])}"
               if "changed log loss" in eff else ""))  # fmt: skip
    lines += [
        "", "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**National travel {'PASSES' if ok else 'FAILS'} on dev"
        + (" (proven better, route 1)" if proven else " (not worse, route 2)" if ok else "")
        + ".**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", {
        "passed": ok, "proven": proven, "checks": checks, "scores": scores, "segments": segs,
        "roles": roles, "shifts": moved, "tau": last["tau"], "roles_effect": eff}  # fmt: skip


# ----------------------------------------------------------------------------------- CLI


def _json(store: RawStore, key: str) -> Any:
    raw = try_get(store, key)
    if raw is None:
        raise SystemExit(f"missing {key}")
    return json.loads(raw)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="adatta.model.national_travel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("refits", help="one arm's every n-th dev refit from the i-th")
    f.add_argument("--arm", choices=ARMS, required=True)
    f.add_argument("--part", default="0/1")
    f.add_argument("--upload", required=True)
    s = sub.add_parser("sens", help="the last dev refit of the travel arm under another prior")
    s.add_argument("--tau-sd", type=float, choices=SENS_SD, required=True)
    s.add_argument("--upload", required=True)
    v = sub.add_parser("judge")
    v.add_argument("--run", required=True)
    v.add_argument("--parts", type=int, required=True)
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    tg, where = load(store)
    dev = tg.filter(nt.in_window(nt.DEV))
    times = nt.refit_times(tg, *nt.DEV)
    print(f"dev {dev.height} matches, {dev['has_trip'].sum()} with both trips; "
          f"{len(times)} refits", flush=True)  # fmt: skip
    if args.cmd == "refits":
        i, n = (int(a) for a in args.part.split("/"))
        rows, diags = run_part(store, tg, args.arm, (i, n))
        key = f"{PREFIX}/{args.upload}/{args.arm}_{i}of{n}"
        buf = io.BytesIO()
        rows.write_parquet(buf, compression="zstd")
        store.put(key + ".parquet", buf.getvalue())
        store.put(key + ".json", json.dumps(diags, default=str).encode())
        print(f"{args.arm} part {i}/{n}: {len(diags)} refits, {rows.height} matches")
        return
    if args.cmd == "sens":
        _, d = refit(store, tg, times[-1], "travel", args.tau_sd)
        store.put(f"{PREFIX}/{args.upload}/sens_{args.tau_sd:g}.json",
                  json.dumps(d["tau"]).encode())  # fmt: skip
        print(f"prior sd {args.tau_sd:g}: tau {d['tau'][0]:+.4f} (sd {d['tau'][1]:.4f}); "
              f"failed {','.join(d['failed']) or 'none'}")  # fmt: skip
        return
    at = f"{PREFIX}/{args.run}"
    arms, diags = {}, []
    for arm in ARMS:
        frames = []
        for i in range(args.parts):
            mine = _json(store, f"{at}/{arm}_{i}of{args.parts}.json")
            if sorted(d["as_of"] for d in mine) != [t.isoformat() for t in times[i :: args.parts]]:
                raise SystemExit(f"{arm} part {i}: incomplete")
            diags += mine
            frames.append(pl.read_parquet(io.BytesIO(
                store.get(f"{at}/{arm}_{i}of{args.parts}.parquet"))))  # fmt: skip
        arms[arm] = pl.concat([x for x in frames if x.height])
    scored = combined(tg, arms)
    sens = {f"{x:g}": _json(store, f"{at}/sens_{x:g}.json") for x in SENS_SD}
    stored = pl.read_parquet(io.BytesIO(store.get(f"{nt.PREFIX}/reports/{BASE}/scored.parquet")))
    text, rep = judge(scored, diags, sens, leakage(scored, tg, where, diags), stored)
    buf = io.BytesIO()
    scored.write_parquet(buf, compression="zstd")
    store.put(f"{at}/scored.parquet", buf.getvalue())
    store.put(f"{at}/verdict.json", json.dumps({**rep, "diags": diags}, default=str).encode())
    print(text)


if __name__ == "__main__":
    main()
