"""D78, the internationals half, item 3: Stage D v1 on the results grid against the weekly
grid on the dev window (docs/BEYOND_LEAGUES_PLAN.md, "Results-triggered refits for
internationals and C2").

The weekly grid is v1's dev plan: one refit per Monday of a week with a target, predicting
that week's matches. The results grid adds D33's triggers (`harness.refit_triggers`, lag 3 h)
on the same fixtures (every finished match between two servable sides): a match kicking off
after a trigger in its week is predicted from the trigger refit instead. Each refit is v1
unchanged (`national.cached_fit`: model, priors, sampler, seed, rerun rule); the Monday fits
are the dev run's cached ones, so only the triggers are fitted. Every match is predicted on
its own random stream from the seed (as served, `national_serve.project`), so a match not
predicted from a trigger has the same forecast on both grids.

CLI (CI, model group; one backtest-type run at a time, national.yml):
  parts   --part i/n --upload RUN   the weeks of part i: their Monday and trigger refits,
                                    both grids' forecasts -> national/grid/RUN/<i>of<n>.*
  verdict --fetch RUN --parts n     item 3's checks; metrics only to stdout, the verdict to
                                    R2 (national/grid/RUN/verdict.json)
  plan                              trigger refits and affected matches, no fitting
Logs carry metrics, never data. The international holdout is never loaded.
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
from numpy.typing import NDArray

from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.eval import harness, phase2
from adatta.model import continental as ct
from adatta.model import national as nt

Arr = NDArray[np.float64]
GRID_PREFIX = f"{nt.PREFIX}/grid"
ECE_TOLERANCE = 0.005  # D78 item 3, as D33
SAMPLER_MARGIN = 0.02  # trigger refits failing the sampler gates: Monday share + 2 points
OUTCOMES = ("home", "draw", "away")


# ------------------------------------------------------------------------------- the plan


def triggers(tg: pl.DataFrame, window: nt.Window = nt.DEV) -> list[datetime]:
    """D33's results triggers in the window, from every match's kickoff (the rule reads
    kickoff times only; the frame holds the finished matches between servable sides, as
    live reads the played and scheduled ones)."""
    lag = nt.LAG.total_seconds() / 3600
    return [t for t in harness.refit_triggers(tg.select("kickoff", "home", "away"), lag)
            if window[0] <= t < window[1]]  # fmt: skip


def assign(tg: pl.DataFrame, window: nt.Window = nt.DEV) -> pl.DataFrame:
    """The window's targets with `refit`, the refit that predicts each on the results grid:
    the latest trigger of its week at or before its kickoff, else its Monday. A trigger with
    no target is dropped (as `harness.refit_plan`)."""
    win = tg.filter(nt.in_window(window))
    ts = triggers(tg, window)
    dt = pl.Datetime("us", "UTC")
    trig = pl.DataFrame({"trigger": ts, "monday": [harness.week_start(t) for t in ts]},
                        schema={"trigger": dt, "monday": dt})  # fmt: skip
    out = win.sort("kickoff").join_asof(
        trig.sort("trigger"), left_on="kickoff", right_on="trigger", by="monday",
        strategy="backward", check_sortedness=False,  # both sorted by time just above
    )  # fmt: skip
    return out.with_columns(refit=pl.coalesce("trigger", "monday")).drop("trigger")


def weeks(plan: pl.DataFrame, part: tuple[int, int] = (0, 1)) -> list[datetime]:
    """The weeks of one part: each week's trigger fits are the work, so the busiest weeks go
    first, each to the part with the fewest fits so far (ties to the lowest part); weeks
    without a trigger (cached Monday fits only) then go round the parts."""
    hit = plan.filter(pl.col("refit") != pl.col("monday"))
    busy = (hit.group_by("monday").agg(n=pl.col("refit").n_unique())
            .sort("n", "monday", descending=[True, False]).rows())  # fmt: skip
    load, mine = [0] * part[1], []
    for monday, n in busy:
        k = load.index(min(load))
        load[k] += n
        if k == part[0]:
            mine.append(monday)
    rest = sorted(set(plan["monday"].to_list()) - {m for m, _ in busy})
    return mine + rest[part[0] :: part[1]]


# ------------------------------------------------------------------------------- the parts


def predict_each(post: dict[str, Arr], rows: pl.DataFrame, t: datetime, months: int) -> Arr:
    """(n, 3) 1X2 per match, each on its own stream from the seed (as served)."""
    out = [nt.one_x_two(nt.matrices(post, r, t, months, np.random.default_rng(nt.SEED)))
           .mean(axis=0) for r in rows.iter_rows(named=True)]  # fmt: skip
    return np.asarray(out).reshape(-1, 3)


def run_part(store: RawStore, tg: pl.DataFrame, part: tuple[int, int],
             friendly_weight: float = nt.FRIENDLY_WEIGHT,
             window: nt.Window = nt.DEV) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    plan = assign(tg, window)
    frames, diags = [], []
    for monday in weeks(plan, part):
        wk = plan.filter(pl.col("monday") == monday).sort("kickoff", "match_id")
        post, diag = nt.cached_fit(store, tg, monday, friendly_weight)
        pw = predict_each(post, wk, monday, int(diag["n_months"]))
        pr = pw.copy()
        diags.append(_diag(monday, "monday", wk.height, diag))
        for t in sorted(set(wk["refit"].to_list()) - {monday}):
            mask = (wk["refit"] == t).to_numpy()
            tpost, tdiag = nt.cached_fit(store, tg, t, friendly_weight)
            pr[mask] = predict_each(tpost, wk.filter(pl.Series(mask)), t, int(tdiag["n_months"]))
            diags.append(_diag(t, "trigger", int(mask.sum()), tdiag))
            print(f"trigger {t:%Y-%m-%d %H:%M}: {tdiag['n_train']} train, {int(mask.sum())} "
                  f"targets; {tdiag['seconds']:.0f} s; rhat {tdiag['rhat']:.3f} div "
                  f"{tdiag['divergences']:.0f}; failed {','.join(tdiag['failed']) or 'none'}",
                  flush=True)  # fmt: skip
        frames.append(wk.with_columns(
            **{f"wk_{o}": pl.Series(pw[:, j]) for j, o in enumerate(OUTCOMES)},
            **{f"rs_{o}": pl.Series(pr[:, j]) for j, o in enumerate(OUTCOMES)},
        ))  # fmt: skip
    return (pl.concat(frames) if frames else pl.DataFrame()), diags


def _diag(t: datetime, kind: str, targets: int, diag: dict[str, Any]) -> dict[str, Any]:
    return {"as_of": t.isoformat(), "kind": kind, "targets": targets,
            "sampler_failed": nt.sampler_failed(diag), "rerun": "first_attempt" in diag,
            **{k: diag.get(k) for k in ("n_train", "seconds", "rhat", "ess_bulk",
                                        "divergences", "failed")}}  # fmt: skip


# ----------------------------------------------------------------------------- the verdict


def verdict(scored: pl.DataFrame, diags: list[dict[str, Any]]) -> dict[str, Any]:
    """D78 item 3 for internationals: results grid against weekly, paired by match, all dev
    matches (competitive and friendlies). Affected = predicted from a trigger refit."""
    y = ct.outcome(scored["hg"].to_numpy(), scored["ag"].to_numpy())
    pw = scored.select([f"wk_{o}" for o in OUTCOMES]).to_numpy()
    pr = scored.select([f"rs_{o}" for o in OUTCOMES]).to_numpy()
    hit = (scored["refit"] != scored["monday"]).to_numpy()
    score = {"1X2:log_loss": (ct.log_loss(pr, y), ct.log_loss(pw, y)),
             "1X2:rps": (ct.rps(pr, y), ct.rps(pw, y))}  # fmt: skip
    out: dict[str, Any] = {"n": int(len(y)), "n_affected": int(hit.sum())}
    checks: dict[str, bool] = {}
    for seg, mask in (("affected", hit), ("all", np.ones(len(y), bool))):
        out[seg] = {m: ct.paired(r[mask], w[mask]) for m, (r, w) in score.items()}
        for m, x in out[seg].items():
            checks[f"{seg} {m} diff <= 0"] = bool(x["mean"] <= 0)
    out["ece"] = {}
    for j, o in enumerate(OUTCOMES):
        er = phase2.ece(pr[hit, j], (y[hit] == j).astype(float))
        ew = phase2.ece(pw[hit, j], (y[hit] == j).astype(float))
        out["ece"][f"p_{o}"] = {"results": er, "weekly": ew, "diff": er - ew}
        checks[f"ECE p_{o} within +{ECE_TOLERANCE}"] = bool(er - ew <= ECE_TOLERANCE)
    share = {}
    for kind in ("monday", "trigger"):
        ds = [d for d in diags if d["kind"] == kind]
        share[kind] = {
            "n": len(ds),
            "failed": sum(d["sampler_failed"] for d in ds),
            "share": (sum(d["sampler_failed"] for d in ds) / len(ds)) if ds else 0.0,
        }
    out["sampler"] = share
    checks["trigger sampler failures <= Monday share + 2 points"] = bool(
        share["trigger"]["share"] <= share["monday"]["share"] + SAMPLER_MARGIN
    )
    out["unaffected_max_diff"] = float(np.abs(pr[~hit] - pw[~hit]).max()) if (~hit).any() else 0.0
    comp = (scored["type"] != "friendly").to_numpy()
    out["by_type"] = {
        name: {m: ct.paired(r[hit & sel], w[hit & sel]) for m, (r, w) in score.items()}
        for name, sel in (("competitive", comp), ("friendly", ~comp)) if (hit & sel).sum() > 1
    }  # fmt: skip
    out["checks"] = checks
    out["passed"] = all(checks.values())
    return out


def markdown(v: dict[str, Any]) -> str:
    """Metrics only."""

    def pct(x: dict[str, float]) -> str:
        return (f"{x['rel']:+.2%} (diff {x['mean']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}], "
                f"n {x['n']})")  # fmt: skip

    s = v["sampler"]
    lines = [f"# D78 item 3, internationals: results grid vs weekly on dev: "
             f"{'PASS' if v['passed'] else 'FAIL'}", "",
             f"Dev matches {v['n']}, predicted from a trigger refit {v['n_affected']}; refits: "
             f"Monday {s['monday']['n']}, trigger {s['trigger']['n']}", ""]  # fmt: skip
    for seg in ("affected", "all"):
        for m, x in v[seg].items():
            lines.append(f"- {seg}, {m}: {pct(x)} (needs diff <= 0)")
    lines.append("- ECE on affected, results - weekly (needs <= +0.005): " + ", ".join(
        f"{c} {x['diff']:+.4f}" for c, x in v["ece"].items()))  # fmt: skip
    lines.append(f"- sampler-gate failures after the rerun rule: trigger "
                 f"{s['trigger']['failed']}/{s['trigger']['n']} ({s['trigger']['share']:.1%}), "
                 f"Monday {s['monday']['failed']}/{s['monday']['n']} "
                 f"({s['monday']['share']:.1%}) (needs trigger <= Monday + 2 points)")  # fmt: skip
    lines.append(f"- matches not predicted from a trigger, max 1X2 difference: "
                 f"{v['unaffected_max_diff']:.1e}")  # fmt: skip
    lines += ["", "Affected, by type (reported):"]
    for name, x in v["by_type"].items():
        lines.append(f"- {name}: log loss {pct(x['1X2:log_loss'])}; RPS {pct(x['1X2:rps'])}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="adatta.model.national_refits")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parts")
    p.add_argument("--part", default="0/1")
    p.add_argument("--upload", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--fetch", required=True)
    v.add_argument("--parts", type=int, required=True)
    sub.add_parser("plan")
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    tg = nt._load(store)  # dev: targets before HOLDOUT_FROM only
    plan = assign(tg)
    n_trig = plan.filter(pl.col("refit") != pl.col("monday"))
    print(f"dev targets {plan.height}; weeks {plan['monday'].n_unique()}; trigger refits with "
          f"targets {n_trig['refit'].n_unique()}; affected matches {n_trig.height}",
          flush=True)  # fmt: skip
    if args.cmd == "plan":
        return
    if args.cmd == "parts":
        i, n = (int(x) for x in args.part.split("/"))
        scored, diags = run_part(store, tg, (i, n))
        base = f"{GRID_PREFIX}/{args.upload}/{i}of{n}"
        buf = io.BytesIO()
        scored.write_parquet(buf, compression="zstd")
        store.put(base + ".parquet", buf.getvalue())
        store.put(base + ".json", json.dumps(diags, default=str).encode())
        print(f"part {i}/{n}: {len(diags)} refits, {scored.height} targets scored")
        return
    frames, diags = [], []
    for i in range(args.parts):
        base = f"{GRID_PREFIX}/{args.fetch}/{i}of{args.parts}"
        raw, rawd = try_get(store, base + ".parquet"), try_get(store, base + ".json")
        if raw is None or rawd is None:
            raise SystemExit(f"missing part {i}/{args.parts}")
        f = pl.read_parquet(io.BytesIO(raw))
        if f.height:
            frames.append(f)
        diags += json.loads(rawd)
    scored = pl.concat(frames).sort("kickoff", "match_id")
    if scored.height != plan.height or scored["match_id"].n_unique() != plan.height:
        raise SystemExit(f"incomplete: {scored.height} of {plan.height} targets")
    out = verdict(scored, diags)
    store.put(f"{GRID_PREFIX}/{args.fetch}/verdict.json",
              json.dumps({**out, "diags": diags}, default=str).encode())  # fmt: skip
    print(markdown(out))


if __name__ == "__main__":
    main()
