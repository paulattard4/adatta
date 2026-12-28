"""D123 A's dev check: the monthly goal-level walk (`adatta.model.goal_walk`) against P's
stored weekly dev run, judged once against config/goal_walk_dev.yml; D128's second attempt
(W2) against config/goal_walk_dev2.yml, after the redo on both sides.

    python -m adatta.eval.goal_walk dev --fetch RUN_ID     # CI assemble, or local after it
    python -m adatta.eval.goal_walk failing --base RUN_ID --gate G   # D128: the redo's matrix
    python -m adatta.eval.goal_walk dev --fetch RUN_ID --gate G --redo REDO_RUN_ID

D128's redo (D73's standard second attempt): every weekly refit failing the gates, in W2's run
and in P's reference run alike, is refitted once with the gate's redo settings; the redone
refit's rows (predictions and diagnostics) replace the first's before checks 1-7.

Reads W's parts (backtest/parts/RUN_ID/) and its audit reports (goal_walk/audit/RUN_ID/),
and P's parts from the reference run. Every bundle-season must be complete: W's warm targets
equal P's, one for one. Metrics only to stdout and the verdict; the paired match rows stay
local (predictions.parquet, git-ignored).
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import calibration as cal
from adatta.eval import harness
from adatta.eval.goal_level import paired
from adatta.eval.selection import DEV, HoldoutRefused

GATE_FILE = "config/goal_walk_dev.yml"
OUT = Path("reports/goal_walk/dev")
SCORES = ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "BTTS:log_loss", "total:crps")
KEY = ("match_id", "as_of")
COL = {"OU2.5": "p_over25", "BTTS": "p_btts"}  # the parts' probability of each outcome
CONV = ("rhat", "ess_bulk", "ess_tail", "divergences")  # dg.convergence's check names


def happened(market: str, hg: np.ndarray, ag: np.ndarray) -> np.ndarray:
    return np.asarray(hg + ag > 2 if market == "OU2.5" else (hg > 0) & (ag > 0))


REDO_CHUNK = 6  # redone refits per job: 6 at 4,000 draws fit well inside the 6-hour job


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["goal_walk_dev"]
    if set(gate["seasons"]) - set(DEV):
        raise HoldoutRefused(f"seasons {gate['seasons']} are not all dev seasons")
    return gate


def _parts(store: RawStore, run: str, model: str, bundle: str, season: int) -> pl.DataFrame:
    from adatta.model import backtest as bt

    got = bt.fetch_part(store, f"{run}/{model}_{bundle}_{season}.parquet")
    if not got:
        raise SystemExit(f"run {run} has no {model} part for {bundle} {season}")
    return pl.concat([pl.read_parquet(io.BytesIO(b)) for _, b in got], how="diagonal_relaxed")


def sides(gate: dict[str, Any], base: str) -> dict[str, tuple[str, str]]:
    """The two runs a redo covers: side -> (run, model)."""
    return {"w": (base, gate["model"]), "p": (gate["reference_run"], gate["reference_model"])}


def failing_dates(df: pl.DataFrame, bundle: str) -> list[str]:
    """The as-of dates (YYYY-MM-DD) of a part's refits failing the gates, in order."""
    r = refits(df, bundle).sort("as_of")
    bad = r.filter(~gates_ok(r))["as_of"]
    return [d.date().isoformat() for d in bad.to_list()]


def redo_plan(store: RawStore, gate: dict[str, Any], base: str,
              chunk: int = REDO_CHUNK) -> list[dict[str, Any]]:  # fmt: skip
    """D128: one entry per job of the redo: side (w, p), its model, bundle, season, the
    chunk's tag and its as-of dates. Deterministic from the stored runs, so the judge
    rebuilds it to find every redone piece."""
    redo = f"--draws {gate['redo_draws']} --target-accept {gate['redo_target_accept']}"
    walk = f"--goal-walk --walk-scale {gate.get('walk_scale', 1.0)}"
    flags = {"w": f"{walk} {redo}", "p": redo}  # the backtest's flags for each side's refits
    out = []
    for side, (run, model) in sides(gate, base).items():
        for b in gate["bundles"]:
            for s in gate["seasons"]:
                dates = failing_dates(_parts(store, run, model, b, s), b)
                for k in range(0, len(dates), chunk):
                    out.append({"side": side, "model": model, "bundle": b, "season": s,
                                "tag": f"redo{k // chunk}", "flags": flags[side],
                                "only": ",".join(dates[k:k + chunk])})  # fmt: skip
    return out


def merge_redo(base: pl.DataFrame, redo: pl.DataFrame, dates: set[str],
               label: str) -> pl.DataFrame:  # fmt: skip
    """The base part with the redone refits' rows in place of the first fits' rows. Every
    redone refit must bring the same targets as the one it replaces."""
    day = pl.col("as_of").dt.date().cast(pl.Utf8)
    old, new = base.filter(day.is_in(list(dates))), redo
    got = set(new.select(day.alias("d"))["d"].to_list())
    if got != dates:
        raise SystemExit(f"{label}: redo has refits {sorted(got)}, wanted {sorted(dates)}")
    if not old.select(KEY).sort(KEY).equals(new.select(KEY).sort(KEY)):
        raise SystemExit(f"{label}: the redone refits score other targets than the first fits")
    kept = base.filter(~day.is_in(list(dates))).with_columns(redone=pl.lit(False))
    return pl.concat([kept, new.with_columns(redone=pl.lit(True))], how="diagonal_relaxed")


def with_redo(store: RawStore, gate: dict[str, Any], base: str, redo: str,
              ) -> dict[tuple[str, str, int], pl.DataFrame]:  # fmt: skip
    """Every bundle-season of both sides, with the redo merged in: (side, bundle, season)."""
    from adatta.model import backtest as bt

    plan = redo_plan(store, gate, base)
    out: dict[tuple[str, str, int], pl.DataFrame] = {}
    for side, (run, model) in sides(gate, base).items():
        for b in gate["bundles"]:
            for s in gate["seasons"]:
                df = _parts(store, run, model, b, s)
                mine = [e for e in plan if (e["side"], e["bundle"], e["season"]) == (side, b, s)]
                if mine:
                    pieces = []
                    for e in mine:
                        key = f"{bt.CACHE_PREFIX}/parts/{redo}/{model}_{b}_{s}_{e['tag']}.parquet"
                        raw = try_get(store, key)
                        if raw is None:
                            raise SystemExit(f"redo run {redo} has no {key}")
                        pieces.append(pl.read_parquet(io.BytesIO(raw)))
                    dates = {d for e in mine for d in e["only"].split(",")}
                    df = merge_redo(df, pl.concat(pieces, how="diagonal_relaxed"), dates,
                                    f"{side} {b} {s}")  # fmt: skip
                else:
                    df = df.with_columns(redone=pl.lit(False))
                out[(side, b, s)] = df
    return out


def pair(w: pl.DataFrame, p: pl.DataFrame, label: str) -> pl.DataFrame:
    """W's and P's rows of one bundle-season side by side; any difference in the targets
    (a missing piece, another plan, another warm flag) stops the check."""
    if w.height != p.height or not w.select(KEY).sort(KEY).equals(p.select(KEY).sort(KEY)):
        raise SystemExit(f"{label}: W has {w.height} targets, P {p.height}, not the same rows")
    keep = [*KEY, "league_id", "season", "hg", "ag", "cold_start", "p_over25", "p_btts",
            *SCORES]  # fmt: skip
    j = w.select(keep).join(p.select(keep), on=KEY, suffix="_p")
    if not (j["cold_start"] == j["cold_start_p"]).all():
        raise SystemExit(f"{label}: W and P disagree on which targets are warm")
    return j


def refits(df: pl.DataFrame, bundle: str) -> pl.DataFrame:
    """One row per refit with its diagnostics."""
    cols = [c for c in df.columns if c.startswith("refit_")]
    return df.group_by("as_of").agg(pl.col(cols).first()).with_columns(bundle=pl.lit(bundle))


def gates_ok(r: pl.DataFrame) -> pl.Series:
    from adatta.model import diagnostics as dg

    return ((r["refit_rhat_max"] <= dg.RHAT_MAX) & (r["refit_ess_bulk_min"] >= dg.ESS_MIN)
            & (r["refit_ess_tail_min"] >= dg.ESS_MIN)
            & (r["refit_divergences"] <= dg.DIVERGENCES_MAX))  # fmt: skip


def judge(j: pl.DataFrame, gate: dict[str, Any], credible: bool = False) -> list[dict[str, Any]]:
    """Checks 1-5 on the warm paired rows. `credible` (O33's live looks, D135 as its gate
    says): a league fails check 4 only when credibly worse; dev judged the point estimate."""
    from adatta.eval import looks

    lv, hi = gate["interval"], gate["max_rel_hi"]

    def pr(m: str, sel: pl.Series | None = None) -> dict[str, float]:
        x = j if sel is None else j.filter(sel)
        return paired(x[m].to_numpy(), x[f"{m}_p"].to_numpy(), lv)

    checks: list[dict[str, Any]] = []
    for m in ("total:crps", "OU2.5:log_loss"):
        p = pr(m)
        checks.append({"check": f"1 {m}", **p, "pass": p["rel"] < 0 and p["hi"] < hi})
    for m in ("1X2:log_loss", "1X2:rps"):
        p = pr(m)
        checks.append({"check": f"2 {m}", **p, "pass": p["hi"] < hi})
    p = pr("BTTS:log_loss")
    checks.append({"check": "3 BTTS:log_loss", **p, "pass": p["rel"] <= 0})
    for lg in sorted(j["league_id"].unique().to_list()):
        for m in gate["league_metrics"]:
            p = pr(m, j["league_id"] == lg)
            if credible:
                fails = looks.segment_fails(p["rel"], p["lo"], gate["max_league_rel"])
                checks.append({"check": f"4 league {lg} {m}", **p, "pass": not fails})
                continue
            checks.append({"check": f"4 league {lg} {m}", "n": p["n"], "rel": p["rel"],
                           "pass": p["rel"] <= gate["max_league_rel"]})  # fmt: skip
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    for m in gate["calibration"]:
        col = COL[m]
        c = cal.calibration_check(j[col].to_numpy(), j[f"{col}_p"].to_numpy(),
                                  happened(m, hg, ag).astype(float))  # fmt: skip
        checks.append({"check": f"5 D85 {m}", "line": cal.line(c), "pass": c.passed})
    return checks


def inference(w_refits: pl.DataFrame, p_refits: pl.DataFrame, audits: list[dict[str, Any]],
              gate: dict[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """Check 6: the weekly refits' gates against P's, their identifiability, the audits."""
    j = w_refits.join(p_refits, on=["bundle", "as_of"], suffix="_p")
    if j.height != w_refits.height or j.height != p_refits.height:
        raise SystemExit("W's refits and P's differ")
    w_ok = float(gates_ok(w_refits).to_numpy().mean())
    p_ok = float(gates_ok(p_refits).to_numpy().mean())
    corr = w_refits["refit_ident_corr_max"].to_numpy()
    out: list[dict[str, Any]] = [
        {"check": "6 refits passing the gates", "refits": w_refits.height, "W": w_ok, "P": p_ok,
         "pass": w_ok >= p_ok - gate["gates_slack"]},
        {"check": "6 identifiability (every refit)", "max_abs_corr": float(np.abs(corr).max()),
         "refits_over": int((np.abs(corr) > gate["corr_max"]).sum()),
         "pass": bool((np.abs(corr) <= gate["corr_max"]).all())},
    ]  # fmt: skip
    want = {(b, s) for b in gate["bundles"] for s in gate["seasons"]}
    got = {(a["bundle"], a["season"]) for a in audits}
    if want != got:
        raise SystemExit(f"audits missing: {sorted(want - got)}")
    for a in sorted(audits, key=lambda a: (a["bundle"], a["season"])):
        judged = [
            c
            for c in a["checks"]  # convergence: reported only
            if c["blocking"] and c["name"] not in CONV
        ]
        failed = [c["name"] for c in judged if not c["passed"]]
        warned = [
            c["name"]
            for c in a["checks"]
            if not c["blocking"] and not c["passed"] and c["name"] not in CONV
        ]
        conv = {c["name"]: c["value"] for c in a["checks"] if c["name"] in CONV}
        sens = {c["name"]: c["value"] for c in a["checks"]
                if c["name"].startswith("prior sensitivity")}  # fmt: skip
        out.append({"check": f"6 audit {a['bundle']} {a['season']}", "as_of": a["as_of"],
                    "failed": failed, "warnings": warned, "convergence": conv,
                    "sensitivity": sens, "sigma_level": a["sigma_level"],
                    "pass": not failed})  # fmt: skip
    return out


def leakage(w_refits: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    """Check 7 on refits sampled with the gate's seed (needs the database)."""
    from adatta.model import backtest as bt
    from adatta.model import goal_walk as gw

    cfg = harness.load_config()
    rows = w_refits.sort("bundle", "as_of").select("bundle", "as_of").rows()
    rng = np.random.default_rng(gate["seed"])
    pick = sorted(rng.choice(len(rows), min(gate["leakage_refits"], len(rows)), replace=False))
    frames: dict[str, pl.DataFrame] = {}
    bad = 0
    for i in pick:
        b, as_of = rows[int(i)]
        if b not in frames:
            frames[b] = bt._load(cfg.bundles[b], xg=True)
        bad += gw.leaks(frames[b], cfg.bundles[b], as_of, cfg.lookback_days,
                        cfg.result_available_after_hours)  # fmt: skip
    return {"check": "7 leakage", "refits": len(pick), "leaks": bad, "pass": bad == 0}


def dev(run: str, store: RawStore, out: Path = OUT, db: bool = True, gate_file: str = GATE_FILE,
        redo: str | None = None) -> dict[str, Any]:  # fmt: skip
    from adatta.model import goal_walk as gw

    gate = load_gate(gate_file)
    if ("redo_draws" in gate) != (redo is not None):
        raise SystemExit(f"{gate_file} {'needs' if 'redo_draws' in gate else 'takes no'} --redo")
    merged = with_redo(store, gate, run, redo) if redo is not None else None
    pairs, w_ref, p_ref = [], [], []
    redone = {"w": 0, "p": 0}
    for b in gate["bundles"]:
        for s in gate["seasons"]:
            if merged is not None:
                w, p = merged[("w", b, s)], merged[("p", b, s)]
                for side, x in (("w", w), ("p", p)):
                    redone[side] += refits(x.filter(pl.col("redone")), b).height
            else:
                w = _parts(store, run, gate["model"], b, s)
                p = _parts(store, gate["reference_run"], gate["reference_model"], b, s)
            pairs.append(pair(w, p, f"{b} {s}"))
            w_ref.append(refits(w, b))
            p_ref.append(refits(p, b))
    j = pl.concat(pairs).filter(~pl.col("cold_start"))
    wr, pr_ = pl.concat(w_ref, how="diagonal_relaxed"), pl.concat(p_ref, how="diagonal_relaxed")
    audits = []
    for b in gate["bundles"]:
        for s in gate["seasons"]:
            raw = try_get(store, f"{gw.AUDIT_PREFIX}/{run}/{b}_{s}.json")
            if raw is not None:
                a = json.loads(raw)
                if a.get("walk_scale", 1.0) != gate.get("walk_scale", 1.0):
                    raise SystemExit(f"audit {b} {s} ran at walk scale "
                                     f"{a.get('walk_scale', 1.0)}, not the gate's")  # fmt: skip
                audits.append(a)
    checks = judge(j, gate) + inference(wr, pr_, audits, gate)
    if db:
        checks.append(leakage(wr, gate))
    by_season = {
        int(s): {m: paired(x[m].to_numpy(), x[f"{m}_p"].to_numpy(), gate["interval"])["rel"]
                 for m in ("OU2.5:log_loss", "total:crps", "1X2:log_loss", "BTTS:log_loss")}
        for s, x in ((k[0], g) for k, g in j.group_by("season"))
    }  # fmt: skip
    hg, ag = j["hg"].to_numpy(), j["ag"].to_numpy()
    rates = {
        m: {
            "W": float(j[c].to_numpy().mean()),
            "P": float(j[f"{c}_p"].to_numpy().mean()),
            "happened": float(happened(m, hg, ag).mean()),
        }
        for m, c in COL.items()
    }
    verdict = {"decision": gate["decision"], "run": run, "reference_run": gate["reference_run"],
               "gate": gate_file, "redo_run": redo, "redone": redone if redo else None,
               "n_warm": j.height, "refits": wr.height, "rates": rates,
               "by_season": dict(sorted(by_season.items())), "checks": checks,
               "leakage_checked": db, "pass": all(bool(c["pass"]) for c in checks) and db,
               "judged_at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
    path = out / run
    path.mkdir(parents=True, exist_ok=True)
    (path / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    j.write_parquet(path / "predictions.parquet")  # local only, git-ignored
    return verdict


# ------------------------------------------------------------------------- O33's looks

LIVE_GATE_FILE = "config/goal_walk_gate.yml"
LIVE_MARKER = "goal_walk/live/read"  # one marker per look (`looks.record`)


def load_live_gate(path: str = LIVE_GATE_FILE) -> dict[str, Any]:
    return dict(yaml.safe_load(Path(path).read_text())["goal_walk_gate"])


def refit_share(w_refits: pl.DataFrame, p_refits: pl.DataFrame, gate: dict[str, Any]
                ) -> list[dict[str, Any]]:  # fmt: skip
    """O33's check 6: W2's weekly live refits passing the gates (after the redo) at least the
    served refits' share minus gates_slack, and every refit's |corr| at most corr_max."""

    def ok(r: pl.DataFrame) -> float:
        # a live refit's own verdict where recorded (W2's: D135's allowance after the redo)
        col = r["refit_ok"] if "refit_ok" in r.columns else gates_ok(r)
        return float(col.cast(pl.Float64).to_numpy().mean())

    w_ok, p_ok = ok(w_refits), ok(p_refits)
    corr = np.abs(w_refits["refit_ident_corr_max"].to_numpy())
    return [
        {"check": "6 refits passing the gates", "refits": w_refits.height,
         "served_refits": p_refits.height, "W": w_ok, "P": p_ok,
         "pass": w_ok >= p_ok - gate["gates_slack"]},
        {"check": "6 identifiability (every refit)", "max_abs_corr": float(corr.max()),
         "refits_over": int((corr > gate["corr_max"]).sum()),
         "pass": bool((corr <= gate["corr_max"]).all())},
    ]  # fmt: skip


def judge_look(j: pl.DataFrame, w_refits: pl.DataFrame, p_refits: pl.DataFrame,
               gate: dict[str, Any], name: str) -> dict[str, Any]:  # fmt: skip
    """One of O33's looks on its pairs so far (W2 against what was served at each T-24h, warm,
    finished, kicking off before the look's final_by): checks 1-5 at the look's
    O'Brien-Fleming interval with D135's credible check 4, and check 6. Refused while the
    look has fewer pairs than its min_matches. Reading the pairs, the marker and the store
    are the caller's (`looks.due` before, `looks.record` after)."""
    from adatta.eval import looks

    look = next(x for x in looks.load_looks(gate) if x.name == name)
    if look.final_by is not None and j.height and (j["kickoff"] >= look.final_by).any():
        raise SystemExit(f"{name}: pairs kicking off after its final_by")
    if look.min_matches and j.height < look.min_matches:
        raise SystemExit(f"{name} has {j.height} pairs of its {look.min_matches}: "
                         "not read until it has them")  # fmt: skip
    checks = judge(j, {**gate, "interval": look.interval}, credible=True)
    checks += refit_share(w_refits, p_refits, gate)
    return {"look": name, "interval": look.interval, "last": look.last, "n": j.height,
            "checks": checks, "pass": all(bool(c["pass"]) for c in checks)}  # fmt: skip


LIVE_MARKER = "goal_walk/live/looks"  # one marker per look read (`looks.record`)
LIVE_OUT = Path("reports/goal_walk/live")
LIVE_ARMS = ("W2", "served")


def _scores(m: np.ndarray, hg: int, ag: int) -> dict[str, float]:
    from adatta.eval import metrics

    mk = metrics.markets(m)
    sc = metrics.score_markets(mk, hg, ag)
    return {"p_over25": float(mk["OU2.5"][0]), "p_btts": float(mk["BTTS"][0]),
            **{k: sc[k] for k in SCORES}}  # fmt: skip


def live_frame(session: Any, gate: dict[str, Any], now: datetime, final_by: datetime | None
               ) -> tuple[pl.DataFrame, dict[str, int]]:  # fmt: skip
    """The window's finished league matches of the five with both arms' T-24h rows, warm, one
    row per match (W2's scores, the served ones suffixed _p: `judge`'s shape); and the counts
    (finished, unpaired, cold), none imputed. Matches kicking off before `final_by` (the
    look's) and before now."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.model import backtest as bt
    from adatta.model import goal_walk_live as gwl

    cfg = harness.load_config()
    lo, hi = gwl.opens(gate), gwl.closes(gate)
    if final_by is not None:
        hi = min(hi, final_by)
    S = models.GoalWalkShadow
    rows: list[dict[str, Any]] = []
    count = {"finished": 0, "unpaired": 0, "cold": 0}
    for b in gate["bundles"]:
        df = bt._load(cfg.bundles[b])
        t = df.filter((pl.col("kickoff") >= lo) & (pl.col("kickoff") < hi)
                      & (pl.col("kickoff") < now))  # fmt: skip
        if "target" in t.columns:
            t = t.filter(pl.col("target"))
        ids = t["match_id"].to_list()
        got = {(x.match_id, x.arm): x for x in session.scalars(
            select(S).where(S.match_id.in_(ids), S.milestone == gate["milestone"]))}  # fmt: skip
        for r in t.iter_rows(named=True):
            count["finished"] += 1
            w, p = (got.get((int(r["match_id"]), a)) for a in LIVE_ARMS)
            if w is None or p is None:
                count["unpaired"] += 1
                continue
            if not (w.warm and p.warm):
                count["cold"] += 1
                continue
            hg, ag = int(r["hg"]), int(r["ag"])
            n = int(round(len(p.matrix) ** 0.5))
            sw = _scores(np.asarray(w.matrix, dtype=np.float64).reshape(n, n), hg, ag)
            sp = _scores(np.asarray(p.matrix, dtype=np.float64).reshape(n, n), hg, ag)
            rows.append({"match_id": int(r["match_id"]), "as_of": p.refit_as_of,
                         "kickoff": r["kickoff"], "league_id": int(r["league_id"]),
                         "season": int(r["season"]), "hg": hg, "ag": ag, "bundle": b,
                         **sw, **{f"{k}_p": v for k, v in sp.items()}})  # fmt: skip
    return pl.DataFrame(rows), count


def live_refits(session: Any, gate: dict[str, Any], final_by: datetime | None
                ) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """W2's live refits and the served (P's live) refits of the five, as of the window's refit
    range up to `final_by`: one row each with its diagnostics and its recorded pass."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.model import backtest as bt
    from adatta.model import goal_walk_live as gwl
    from adatta.sim import serve

    cfg = harness.load_config()
    lo, hi = gwl.refits_from(gate), gwl.closes(gate)
    if final_by is not None:
        hi = min(hi, final_by)
    MR = models.ModelRun
    keys = ("rhat_max", "ess_bulk_min", "ess_tail_min", "divergences", "ident_corr_max")

    def frame(component: str, window: str, model: str) -> pl.DataFrame:
        out = []
        for r in session.scalars(select(MR).where(
                MR.component == component, MR.window == window, MR.model_name == model,
                MR.as_of >= lo, MR.as_of < hi)):  # fmt: skip
            b = r.manifest.get("bundle")
            if b not in gate["bundles"]:
                continue
            d = r.manifest.get("diag", {})
            out.append(
                {
                    "bundle": b,
                    "as_of": r.as_of,
                    "refit_ok": r.status == "ok",
                    **{f"refit_{k}": float(d.get(k, float("nan"))) for k in keys},
                }
            )
        return pl.DataFrame(out)

    p_model = bt.production_spec(cfg).model_name
    return (frame(gwl.COMPONENT, gwl.WINDOW, gate["model"]),
            frame(serve.COMPONENT, serve.WINDOW, p_model))  # fmt: skip


def read_look(out: Path = LIVE_OUT, now: datetime | None = None) -> dict[str, Any]:
    """O33's next look, read once: the first look not yet read (`looks.due`: refused before
    its opens_after, after a pass, or once every look is read), judged on its pairs and
    refits (`judge_look`), its marker stored before the verdict is written out."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import looks

    gate = load_live_gate()
    now = now or datetime.now(UTC)
    store = make_store(get_settings())
    look = looks.due(looks.load_looks(gate), store, LIVE_MARKER, now)
    with get_session() as s:
        j, count = live_frame(s, gate, now, look.final_by)
        w_refits, p_refits = live_refits(s, gate, look.final_by)
        s.rollback()
    v = judge_look(j, w_refits, p_refits, gate, look.name)  # refuses below min_matches
    looks.record(store, LIVE_MARKER, look, bool(v["pass"]), now)
    res = {"decision": gate["decision"], "register": gate["register"], "counts": count,
           "read_at": now.isoformat(), **v}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    j.write_parquet(out / f"predictions_{look.name}.parquet")  # match level: not in git
    text = json.dumps(res, indent=1, default=str)
    (out / f"{look.name}.json").write_text(text)
    store.put(f"goal_walk/live/{look.name}.json", text.encode())
    return res


def look_lines(v: dict[str, Any]) -> list[str]:
    c = v["counts"]
    head = (f"# {v['decision']} ({v['register']}) {v['look']}, at {100 * v['interval']:.2f}%"
            f"{' (final)' if v['last'] else ''}")  # fmt: skip
    body = lines({**v, "run": "-", "reference_run": "served", "n_warm": v["n"], "refits": "-"})
    return [head, "", f"**{'PASS' if v['pass'] else 'FAIL'}**: {v['n']} warm pairs; "
            f"{c['finished']} finished, {c['unpaired']} without a pair, {c['cold']} cold.",
            *body[3:]]  # fmt: skip


def lines(v: dict[str, Any]) -> list[str]:
    redo = (f" Refits redone once by run {v['redo_run']}: W {v['redone']['w']}, "
            f"P {v['redone']['p']}." if v.get("redo_run") else "")  # fmt: skip
    out = [f"# {v['decision']} dev check, run {v['run']} against {v['reference_run']}", "",
           f"**{'PASS' if v['pass'] else 'FAIL'}**: {v['n_warm']} warm matches, "
           f"{v['refits']} refits.{redo}", "", "| check | value | pass |",
           "|---|---|---|"]  # fmt: skip
    for c in v["checks"]:
        if "rel" in c:
            val = f"{100 * c['rel']:+.3f}%" + (
                f" [{100 * c['lo']:+.3f}, {100 * c['hi']:+.3f}]" if "hi" in c else ""
            )
        elif "line" in c:
            val = c["line"]
        elif "W" in c:
            val = f"W {c['W']:.3f}, P {c['P']:.3f}"
        elif "max_abs_corr" in c:
            val = f"max {c['max_abs_corr']:.3f}, {c['refits_over']} over"
        elif "leaks" in c:
            val = f"{c['leaks']} of {c['refits']}"
        else:
            val = ", ".join(c.get("failed", [])) or "ok"
        out.append(f"| {c['check']} | {val} | {'yes' if c['pass'] else '**no**'} |")
    return out


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    ap = argparse.ArgumentParser(prog="python -m adatta.eval.goal_walk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="judge a goal_walk.yml run once")
    d.add_argument("--fetch", required=True, metavar="RUN_ID")
    d.add_argument("--no-db", action="store_true", help="skip check 7 (no database)")
    d.add_argument("--gate", default=GATE_FILE)
    d.add_argument("--redo", default=None, metavar="REDO_RUN_ID",
                   help="D128: the redo run whose refits replace the failing ones")  # fmt: skip
    sub.add_parser("look", help="O33: read the next live look, once (after its opens_after)")
    f = sub.add_parser("failing", help="D128: the redo's job matrix, as JSON on the last line")
    f.add_argument("--base", required=True, metavar="RUN_ID")
    f.add_argument("--gate", required=True)
    args = ap.parse_args()
    if args.cmd == "look":
        print("\n".join(look_lines(read_look())))
        return
    store = make_store(get_settings())
    if args.cmd == "failing":
        gate = load_gate(args.gate)
        if "redo_draws" not in gate:
            raise SystemExit(f"{args.gate} has no redo")
        plan = redo_plan(store, gate, args.base)
        for side in ("w", "p"):
            mine = [e for e in plan if e["side"] == side]
            print(f"{side}: {sum(len(e['only'].split(',')) for e in mine)} refits "
                  f"in {len(mine)} jobs")  # fmt: skip
        print(json.dumps(plan))
        return
    v = dev(args.fetch, store, db=not args.no_db, gate_file=args.gate, redo=args.redo)
    print("\n".join(lines(v)))


if __name__ == "__main__":
    main()
