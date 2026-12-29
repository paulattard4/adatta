"""D170 / C2 step 5 (d): live full-model refits of the C2 bundles whose top flight passed O3's
fresh-window read, and their serving check.

A top flight that passes a D170 look (`fresh/d170/<look>/verdict.json`, "passed") leaves the
C2 baseline path: its bundle is refitted every Monday 00:00 UTC with the production spec
(`backtest.production_spec`, the full model the read judged), exactly as the read's
walk-forward refitted it: the same training rows (`c2.observable`, second tiers only once
loaded), the same fitter and the same draw cache (`backtest.cache_key`), so a refit the read
already made is reused, not refitted. The draws and the training index go to the store in
the serving format (`serve.encode_refit`); a `model_run` row (component c2_full, window live)
records each refit and its inference gates (R-hat, ESS, divergences, and the gate's runtime
limit). `adatta.sim.c2_full_serve` projects from the latest passing refit.

The serving check runs first (C2 step 5 (d), as C2 step 3's): serving's code path must
reproduce the read's stored forecasts from the same draws to 1e-9 (1X2, over/under 2.5,
BTTS), every matrix's tail beyond the cap stay under 1e-4, and the served markets be
coherent. It needs no fit (numpy only), so it runs anywhere; its result is stored once per
bundle and serving uses a bundle only after its check passed.

    python -m adatta.model.c2_full_live check --bundle turkey     # the serving check
    python -m adatta.model.c2_full_live refit                     # every bundle, this Monday
    python -m adatta.model.c2_full_live refit --as-of 2027-01-04 --bundle turkey
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import poisson
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import c2, c2_fresh, harness
from adatta.model import backtest as bt
from adatta.model import c2_live, live
from adatta.model import team_strength as ts
from adatta.sim import serve

COMPONENT = "c2_full"  # the live refits' model_run component (the five's is phase1b)
WINDOW = "live"
DECISION = "D170"
CHECK_PREFIX = f"{c2_fresh.LEDGER}/serving"  # one serving check per bundle
OUT = c2_fresh.OUT / "serving"
TOL = 1e-9  # C2 step 3's code-path tolerance
TAIL_MAX = c2_live.TAIL_MAX  # 1e-4 beyond 20 goals a side
CHECKED = (("p_home", ("1X2", None, "home")), ("p_draw", ("1X2", None, "draw")),
           ("p_away", ("1X2", None, "away")), ("p_over25", ("OU", 2.5, "over")),
           ("p_btts", ("BTTS", None, "yes")))  # fmt: skip


# ------------------------------------------------------------------------------ who is served


def passed(store: RawStore) -> dict[int, dict[str, Any]]:
    """Top flight -> how it passed (bundle, look, run id), from every stored D170 verdict."""
    tops = c2_fresh.top_flights()
    out: dict[int, dict[str, Any]] = {}
    for lk in c2_fresh.gate_looks(c2_fresh.load_gate()):
        raw = try_get(store, f"{c2_fresh.LEDGER}/{lk.name}/verdict.json")
        if raw is None:
            continue
        v = json.loads(raw)
        for lg in v.get("passed", []):
            out.setdefault(int(lg), {"bundle": tops[int(lg)], "look": lk.name,
                                     "run_id": str(v["run_id"]),
                                     "final_by": str(v["final_by"])})  # fmt: skip
    return out


def bundles(store: RawStore) -> dict[str, int]:
    """Bundle -> its passed top flight."""
    return {p["bundle"]: lg for lg, p in passed(store).items()}


def check_key(bundle: str) -> str:
    return f"{CHECK_PREFIX}/{bundle}.json"


def check_passed(store: RawStore, bundle: str) -> bool:
    raw = try_get(store, check_key(bundle))
    return raw is not None and bool(json.loads(raw).get("passed"))


# ----------------------------------------------------------------------------------- the fit


def setup() -> tuple[harness.EvalConfig, bt.RunSpec]:
    """evaluation.yml and the production spec, as the read ran them."""
    cfg = harness.load_config()
    return cfg, bt.production_spec(cfg)


def fit_hash(spec: bt.RunSpec, bundle: str) -> str:
    """The read's draw-cache hash for the bundle (`backtest.run`'s `bundle_hash(fit_hash)`)."""
    return bt.bundle_hash(bt.fit_hash(spec), bundle)


def fit_data(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, spec: bt.RunSpec,
             as_of: datetime) -> ts.FitData:  # fmt: skip
    """One refit's training data, as `backtest.run` prepares it for a C2 bundle."""
    return ts.prepare(c2.observable(df, as_of), leagues, as_of, cfg.lookback_days,
                      cfg.result_available_after_hours, spec.groups)  # fmt: skip


def gate_failures(diag: dict[str, float], runtime_max_s: float) -> list[str]:
    """The inference gates (the five's) and the gate file's runtime limit."""
    out = live.gate_failures(diag)
    if float(diag.get("fit_s", 0.0)) > runtime_max_s:
        out.append(f"fit {diag['fit_s']:.0f} s > {runtime_max_s:.0f} s")
    return out


def recorded(session: Session, model_name: str, bundle: str) -> set[datetime]:
    MR = models.ModelRun
    rows = session.execute(
        select(MR.as_of, MR.manifest).where(MR.component == COMPONENT, MR.window == WINDOW,
                                            MR.model_name == model_name)
    ).all()  # fmt: skip
    return {serve._utc(a) for a, man in rows if a is not None and man.get("bundle") == bundle}


def due(session: Session, store: RawStore, model_name: str, now: datetime
        ) -> list[tuple[str, datetime]]:  # fmt: skip
    """(bundle, this Monday) for each served bundle whose check passed and that has no row yet.
    Mondays only: the read refitted weekly (the production grid)."""
    monday = harness.week_start(now)
    return [
        (b, monday)
        for b in sorted(bundles(store))
        if check_passed(store, b) and monday not in recorded(session, model_name, b)
    ]


def refit(session: Session, store: RawStore, cfg: harness.EvalConfig, bundle: str,
          as_of: datetime, df: pl.DataFrame, fitter: bt.Fitter | None = None,
          git_commit: str = "unknown") -> models.ModelRun:  # fmt: skip
    """Fit one bundle as of `as_of` (or reuse the read's stored draws) and record it. An
    existing passing row for the same refit is returned unchanged."""
    spec = bt.production_spec(cfg)
    h = fit_hash(spec, bundle)
    MR = models.ModelRun
    for row in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.config_hash == h,
                         MR.as_of == as_of, MR.status == "ok")
    ):  # fmt: skip
        if row.manifest.get("bundle") == bundle:
            return row
    conf = c2.load_config()
    leagues = c2.leagues_of(bundle, cfg.bundles)
    lag = cfg.result_available_after_hours
    n_pending = c2_live.pending_results(session, leagues[0], as_of, lag, conf)
    if n_pending:
        raise live.NotReady(f"{bundle}: {n_pending} matches before {as_of:%Y-%m-%d} have no "
                            "result yet")  # fmt: skip
    session.commit()  # no idle transaction across the fit (Neon drops it)
    fd = fit_data(df, leagues, cfg, spec, as_of)
    cache = bt.cache_key(h, bundle, as_of)
    got = try_get(store, cache)
    reused = got is not None
    if got is not None:  # fitted by the read (or an earlier attempt)
        draws, diag = bt.decode(got)
    else:
        draws, diag = (fitter or bt.nuts_fitter(spec))(fd, spec.seed)
        store.put(cache, bt.encode(draws, diag))
    key = serve.refit_key(h, bundle, as_of)
    meta = {"bundle": bundle, "as_of": as_of.isoformat(), "model": spec.model_name,
            "config_hash": h, "diag": diag}  # fmt: skip
    store.put(key, serve.encode_refit(draws, fd, meta))
    runtime = float(c2_fresh.load_gate()["runtime_max_s"])
    failures = gate_failures(diag, runtime)
    row = MR(
        model_name=spec.model_name, component=COMPONENT,
        status="failed" if failures else "ok", created_at=datetime.now(UTC), as_of=as_of,
        window=WINDOW, git_commit=git_commit, config_hash=h,
        lockfile_hash=bt._file_hash("uv.lock"), data_snapshot_hash=live.training_hash(fd),
        seed=spec.seed, trace_path=key,
        manifest={"bundle": bundle, "leagues": leagues, "decision": DECISION,
                  "spec": asdict(spec), "n_train": int(fd.hg.size),
                  "n_teams": len(fd.team_ids), "diag": diag, "gate_failures": failures,
                  "reused_read_fit": reused,
                  "draws_stored": int(np.asarray(draws["rho"]).shape[-1])},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


# ------------------------------------------------------------------------------- the check


def tails(lam: Any, mu_: Any, max_goals: int) -> float:
    """Mean over draws of the Dixon-Coles mass beyond `max_goals` a side (the tau factors keep
    the total mass, so it is that of the two Poisson margins)."""
    return float(np.mean(1.0 - poisson.cdf(max_goals, lam) * poisson.cdf(max_goals, mu_)))


def fixtures_of(targets: pl.DataFrame) -> list[serve.Fixture]:
    return [serve.Fixture(int(r["match_id"]), serve._utc(r["kickoff"]), int(r["league_id"]),
                          int(r["home"]), int(r["away"]), int(r["season"]))
            for r in targets.iter_rows(named=True)]  # fmt: skip


def compare(draws: Any, fd: ts.FitData, targets: pl.DataFrame, stored: pl.DataFrame,
            max_goals: int, walk: Any = None) -> dict[str, float]:  # fmt: skip
    """Serving's markets for the read's targets of one refit against the read's stored
    forecasts: the largest absolute difference, the largest tail and coherence."""
    from adatta.sim import c2_full_serve as fs

    fx = fixtures_of(targets)
    scored = serve.fixture_scored(draws, fd, fx, max_goals, walk)
    want = {int(r["match_id"]): r for r in stored.iter_rows(named=True)}
    diff = tail = incoherent = 0.0
    for f, (m, lam, mu_) in zip(fx, scored, strict=True):
        got = fs.markets(m, None)
        r = want[f.match_id]
        diff = max(diff, *(abs(got[k][0] - float(r[c])) for c, k in CHECKED))
        tail = max(tail, tails(lam, mu_, max_goals))
        incoherent = max(incoherent, abs(fs.sums_to_one(got)))
    return {"max_abs_diff": diff, "tail_max": tail, "coherence_max": incoherent}


PARTS = [(0, 2), (1, 2)]  # the read's workflow default parts (c2_fresh.yml)


def read_predictions(store: RawStore, bundle: str, how: dict[str, Any]) -> pl.DataFrame:
    """The read's stored full-model forecasts of the bundle. A bundle with redone refits is
    refused: their draws sit under the redo's own cache hash, which serving never uses."""
    raw = try_get(store, f"{c2_fresh.LEDGER}/{how['look']}/verdict.json")
    assert raw is not None
    lv = json.loads(raw)["leagues"][str(bundles(store)[bundle])]
    if int(lv.get("redone", 0)):
        raise SystemExit(f"{bundle}: {lv['redone']} redone refits; not served from the cache")
    _, spec = setup()
    return c2_fresh.bundle_parts(store, how["look"], how["run_id"], spec.model_name, bundle,
                                 PARTS)  # fmt: skip


def check(store: RawStore, bundle: str, now: datetime | None = None,
          git_commit: str = "unknown", dry: bool = False) -> dict[str, Any]:  # fmt: skip
    """C2 step 5 (d)'s serving check for one passed bundle, stored once (`dry`: not stored)."""
    if try_get(store, check_key(bundle)) is not None:
        raise SystemExit(f"{bundle}: the serving check is already stored")
    how = next((p for p in passed(store).values() if p["bundle"] == bundle), None)
    if how is None:
        raise SystemExit(f"{bundle}: its top flight has not passed a D170 look")
    cfg, spec = setup()
    leagues = c2.leagues_of(bundle, cfg.bundles)
    goals = bt.scoring_config(cfg, bundle).max_goals
    pred = read_predictions(store, bundle, how)
    df = bt._load(leagues, spec.xg, spec.manager)
    h = fit_hash(spec, bundle)
    per: list[dict[str, Any]] = []
    for (as_of,), rows in sorted(pred.group_by(["as_of"]), key=lambda x: x[0][0]):
        a = serve._utc(as_of)
        raw = try_get(store, bt.cache_key(h, bundle, a))
        if raw is None:
            raise SystemExit(f"{bundle} {a:%Y-%m-%d}: the read's draws are not stored")
        draws, _ = bt.decode(raw)
        fd = fit_data(df, leagues, cfg, spec, a)
        if int(fd.hg.size) != int(rows["n_train"][0]):
            raise SystemExit(f"{bundle} {a:%Y-%m-%d}: training rows {fd.hg.size} differ from "
                             f"the read's {rows['n_train'][0]}")  # fmt: skip
        tg = df.filter(pl.col("match_id").is_in(rows["match_id"].to_list()))
        got = compare(draws, fd, tg, rows, goals)
        per.append({"as_of": a.isoformat(), "targets": rows.height, **got})
    out = {
        "decision": DECISION, "bundle": bundle, "league": leagues[0], "look": how["look"],
        "read_run_id": how["run_id"], "refits": len(per), "targets": pred.height,
        "max_abs_diff": max(p["max_abs_diff"] for p in per),
        "tail_max": max(p["tail_max"] for p in per),
        "coherence_max": max(p["coherence_max"] for p in per),
        "tolerance": TOL, "tail_limit": TAIL_MAX, "max_goals": goals,
        "checked_at": (now or datetime.now(UTC)).isoformat(), "git_commit": git_commit,
        "per_refit": per,
    }  # fmt: skip
    out["passed"] = bool(out["max_abs_diff"] <= TOL and out["tail_max"] < TAIL_MAX
                         and out["coherence_max"] <= TOL)  # fmt: skip
    if dry:
        return out
    body = json.dumps(out, indent=2, sort_keys=True)
    store.put(check_key(bundle), body.encode())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{bundle}.json").write_text(body + "\n")
    return out


# ---------------------------------------------------------------------------------------- CLI


def _parse_as_of(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError:
        raise SystemExit(f"--as-of {text!r}: a Monday, YYYY-MM-DD (UTC)") from None


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="the serving check of one passed bundle (stored once)")
    c.add_argument("--bundle", required=True)
    c.add_argument("--dry", action="store_true", help="compute only, store nothing")
    r = sub.add_parser("refit", help="this Monday's refit of every passed, checked bundle")
    r.add_argument("--as-of", default=None, help="one Monday (YYYY-MM-DD)")
    r.add_argument("--bundle", default=None)
    args = ap.parse_args()

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    store = make_store(get_settings())
    if args.cmd == "check":
        got = check(store, args.bundle, git_commit=_git_sha(), dry=args.dry)
        print(f"{args.bundle}: serving check {'passed' if got['passed'] else 'FAILED'}; "
              f"{got['refits']} refits, {got['targets']} forecasts; max |diff| "
              f"{got['max_abs_diff']:.1e} (limit {TOL:.0e}), tail {got['tail_max']:.1e} "
              f"(limit {TAIL_MAX:.0e}), coherence {got['coherence_max']:.1e}")  # fmt: skip
        if not got["passed"]:
            raise SystemExit("serving check failed: the bundle stays on Phase 1a")
        return
    cfg, spec = setup()
    now = datetime.now(UTC)
    with get_session() as s:
        if args.as_of:
            as_of = _parse_as_of(args.as_of)
            if as_of != harness.week_start(as_of):
                raise SystemExit(f"{args.as_of} is not a Monday (the weekly grid)")
            bs = [args.bundle] if args.bundle else sorted(bundles(store))
            todo = [(b, as_of) for b in bs if check_passed(store, b)]
            strict = True
        else:
            todo = [(b, t) for b, t in due(s, store, spec.model_name, now)
                    if args.bundle in (None, b)]  # fmt: skip
            strict = False
        s.rollback()
        if not todo:
            print("c2 full model: nothing due")
            return
        failed = []
        for bundle, as_of in todo:
            df = bt._load(c2.leagues_of(bundle, cfg.bundles), spec.xg, spec.manager)
            try:
                row = refit(s, store, cfg, bundle, as_of, df, git_commit=_git_sha())
            except live.NotReady as exc:
                if strict:
                    raise SystemExit(f"not ready: {exc}") from None
                print(f"not ready: {exc}")  # the next dispatch or schedule retries
                continue
            s.commit()
            d = row.manifest["diag"]
            print(
                f"{bundle} as of {as_of:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
                f"R-hat {d.get('rhat_max', float('nan')):.3f}, "
                f"ESS {d.get('ess_bulk_min', 0):.0f}, div {d.get('divergences', 0):.0f}, "
                f"fit {d.get('fit_s', 0):.0f} s"
                + (" (the read's fit)" if row.manifest.get("reused_read_fit") else "")
            )
            if row.status != "ok":
                failed.append(f"{bundle} {as_of:%Y-%m-%d}: {row.manifest['gate_failures']}")
        if failed:
            raise SystemExit(f"inference gates failed: {failed}")


if __name__ == "__main__":
    main()
