"""D78, the C2 half: results-triggered refits of the eight C2 bundles (Phase 1a, D54).

The five bundles refit on Mondays and after any midweek match day whose teams play again
before the next Monday (D33, `harness.refit_triggers`). C2 refitted on Mondays only. This
module plans and runs C2's refits on the same rule, applied to each bundle's top-flight
fixtures (second-tier results are not observable until their summer load, so they never
trigger a refit). Each refit is `c2_live.refit` unchanged: the same fit, config hash and
storage key scheme, so the Monday refits and their stored fits are untouched (D78 item 2).
`c2_serve` already serves the latest passing refit with as_of <= now and re-projects after
a newer one (D41).

Trigger refits run only when the repository variable RESULTS_REFITS_C2 is "on", set once
the dev comparison (`dev`, D78 item 3) passes; until then only the Monday refit is due.

    python -m adatta.model.c2_refits refit                        # everything due this week
    python -m adatta.model.c2_refits refit --as-of 2026-12-03T23:00 --bundle denmark
    python -m adatta.model.c2_refits dev --out reports/c2/results_grid   # D78 item 3

Kept apart from `adatta/model/c2_live.py` and `adatta/eval/c2.py`, whose code is part of
the C2 fit hash.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.api_football_capture import NO_MATCH
from adatta.adapters.normalize import SOURCE_ID
from adatta.db import models
from adatta.eval import c2, harness, phase2
from adatta.model import c2_live

FIXTURE_WINDOW = timedelta(days=8)  # as `live`: the rule restarts each Monday
ECE_TOLERANCE = 0.005  # D78 item 3, as D33
SEGMENT_OUTCOMES = (("p_home", 0), ("p_draw", 1), ("p_away", 2))


def triggers_enabled() -> bool:
    """C2 trigger refits are live once D78 item 3 passes: RESULTS_REFITS_C2=on (serve.yml
    and capture.yml)."""
    return os.environ.get("RESULTS_REFITS_C2", "").strip().lower() == "on"


def top_fixtures(session: Session, league: int, conf: c2.C2Config, lo: datetime, hi: datetime
                 ) -> pl.DataFrame:  # fmt: skip
    """A top flight's matches kicking off in [lo, hi], played or scheduled, whose round is
    classed regular or phase, without the cancelled and postponed ones: the trigger rule's
    input. (The backtest also drops phase matches outside a league-season's regular-season
    sides, which `c2.scope` can only tell from a whole season; those are play-off ties.)"""
    M, S, C = models.Match, models.Season, models.Competition
    rows = session.execute(
        select(M.kickoff_time, M.home_team_id, M.away_team_id, M.status, M.round)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref == str(league),
               M.kickoff_time >= lo, M.kickoff_time <= hi)
    ).all()  # fmt: skip
    fams = conf.rounds.get(league, {})
    keep = [
        (k if k.tzinfo else k.replace(tzinfo=UTC), h, a) for k, h, a, status, rnd in rows
        if status not in NO_MATCH and fams.get(c2.family(rnd or "")) in ("regular", "phase")
    ]  # fmt: skip
    return pl.DataFrame(keep, schema={"kickoff": pl.Datetime("us", "UTC"), "home": pl.Int64,
                                      "away": pl.Int64}, orient="row")  # fmt: skip


def refit_times(session: Session, cfg: harness.EvalConfig, conf: c2.C2Config, bundle: str,
                now: datetime, triggers: bool = True) -> list[datetime]:  # fmt: skip
    """This week's C2 refit times up to `now`: Monday 00:00 and every results trigger since."""
    monday = harness.week_start(now)
    if not triggers:
        return [monday]
    fx = top_fixtures(session, conf.bundles[bundle][0], conf, monday - FIXTURE_WINDOW,
                      monday + 2 * FIXTURE_WINDOW)  # fmt: skip
    trig = harness.refit_triggers(fx, cfg.result_available_after_hours)
    return [monday, *(t for t in trig if monday < t <= now)]


def recorded(session: Session, cfg: harness.EvalConfig, bundle: str) -> set[datetime]:
    """as_of of every live C2 refit row of the bundle under the current config, passing or
    not (a failed refit is not retried: serving keeps the last passing one)."""
    MR = models.ModelRun
    rows = session.execute(
        select(MR.as_of, MR.manifest)
        .where(MR.component == c2_live.COMPONENT, MR.window == c2_live.WINDOW,
               MR.model_name == c2_live.MODEL, MR.config_hash == c2_live.config_hash(cfg))
    ).all()  # fmt: skip
    return {a if a.tzinfo else a.replace(tzinfo=UTC) for a, man in rows
            if a is not None and man.get("bundle") == bundle}  # fmt: skip


def due(session: Session, cfg: harness.EvalConfig, conf: c2.C2Config, now: datetime,
        triggers: bool = True) -> list[tuple[str, datetime]]:  # fmt: skip
    """(bundle, as_of) of this week's C2 refits that have no model_run row yet."""
    out = []
    for bundle in conf.bundles:
        done = recorded(session, cfg, bundle)
        out += [(bundle, t) for t in refit_times(session, cfg, conf, bundle, now, triggers)
                if t not in done]  # fmt: skip
    return out


def parse_as_of(text: str) -> datetime:
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            pass
    raise SystemExit(f"--as-of {text!r}: use YYYY-MM-DD or YYYY-MM-DDTHH:MM (UTC)")


def on_grid(session: Session, cfg: harness.EvalConfig, conf: c2.C2Config, bundle: str,
            as_of: datetime) -> bool:  # fmt: skip
    """A Monday 00:00, or one of the bundle's results triggers in its week."""
    if as_of == harness.week_start(as_of):
        return True
    return as_of in refit_times(session, cfg, conf, bundle, harness.week_start(as_of)
                                + timedelta(days=7) - timedelta(seconds=1))  # fmt: skip


# --------------------------------------------------------------------------- dev, item 3


def grid_predictions(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig,
                     seasons: list[int], grid: str) -> pl.DataFrame:  # fmt: skip
    """Phase 1a on one C2 bundle's weekly or results plan, top-flight targets (as
    `c2_serve.baseline_predictions`, Phase 1a only)."""
    sel = cfg.phase1a_selected
    c = cfg.model_copy(update={"refit_every_days": 7})
    return harness.walk_forward(df, leagues, c, sel.half_life_days, seasons, ("dixon_coles",),
                                sel.team_prior_sd, grid=grid)  # fmt: skip


def _paired(a: pl.DataFrame, b: pl.DataFrame, metric: str) -> dict[str, float]:
    j = a.select("match_id", x=metric).join(b.select("match_id", y=metric), on="match_id")
    d = (j["x"] - j["y"]).to_numpy()
    n = len(d)
    m = float(d.mean()) if n else float("nan")
    half = float(1.959963984540054 * d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    base = float(j["y"].to_numpy().mean()) if n else float("nan")
    return {"n": n, "diff": m, "lo": m - half, "hi": m + half,
            "rel": m / base if n and base else float("nan")}  # fmt: skip


def _ece(rows: pl.DataFrame) -> dict[str, float]:
    k = np.where(rows["hg"] > rows["ag"], 0, np.where(rows["hg"] == rows["ag"], 1, 2))
    return {col: phase2.ece(rows[col].to_numpy(), (k == i).astype(float))
            for col, i in SEGMENT_OUTCOMES}  # fmt: skip


def verdict(weekly: pl.DataFrame, results: pl.DataFrame) -> dict[str, Any]:
    """D78 item 3 for C2: warm top-flight matches, results grid against weekly, paired by
    match. Affected = predicted from a trigger refit (as_of not a Monday 00:00)."""
    w = weekly.filter(~pl.col("cold_start"))
    r = results.filter(~pl.col("cold_start"))
    monday = (pl.col("as_of").dt.weekday() == 1) & (pl.col("as_of").dt.time() == pl.time(0))
    hit = r.filter(~monday).select("match_id")
    out: dict[str, Any] = {"n_warm": r.height, "n_affected": hit.height}
    checks = []
    for seg, rr in (("affected", r.join(hit, on="match_id")), ("all", r)):
        ww = w.join(rr.select("match_id"), on="match_id")
        out[seg] = {m: _paired(rr, ww, m) for m in ("1X2:log_loss", "1X2:rps")}
        checks += [out[seg][m]["diff"] <= 0 for m in out[seg]]
        if seg == "affected":
            ea, eb = _ece(rr), _ece(ww)
            out["ece"] = {c: {"results": ea[c], "weekly": eb[c], "diff": ea[c] - eb[c]}
                          for c in ea}  # fmt: skip
            checks += [x["diff"] <= ECE_TOLERANCE for x in out["ece"].values()]
    # sameness off the triggers: matches not predicted from a trigger keep their forecast
    same = r.filter(monday).join(w, on="match_id", suffix="_w")
    d = (same["p_home"] - same["p_home_w"]).abs().to_numpy()
    out["unaffected_max_diff"] = float(d.max()) if len(d) else 0.0
    out["passed"] = all(checks)
    return out


def dev(out_dir: Path, bundles: list[str] | None = None) -> dict[str, Any]:
    """Both plans for every C2 bundle over the dev seasons, then the verdict (pooled, and per
    bundle reported). Writes metrics only."""
    from adatta.model import backtest as bt

    cfg, conf = c2_live.scoring_config(), c2.load_config()
    weekly, results, n_trig = [], [], {}
    for bundle in bundles or list(conf.bundles):
        leagues = conf.bundles[bundle]
        df = bt._load(leagues)
        w = grid_predictions(df, leagues, cfg, cfg.dev_seasons, "weekly")
        r = grid_predictions(df, leagues, cfg, cfg.dev_seasons, "results")
        n_trig[bundle] = r.select("as_of").unique().height - w.select("as_of").unique().height
        weekly.append(w.with_columns(bundle=pl.lit(bundle)))
        results.append(r.with_columns(bundle=pl.lit(bundle)))
        print(f"{bundle}: {w.height} weekly rows, {r.height} results rows, "
              f"{n_trig[bundle]} trigger refits with targets", flush=True)  # fmt: skip
    W, R = pl.concat(weekly, how="diagonal"), pl.concat(results, how="diagonal")
    v = verdict(W, R)
    v["trigger_refits"] = n_trig
    v["per_bundle"] = {b: verdict(W.filter(pl.col("bundle") == b), R.filter(pl.col("bundle") == b))
                       for b in n_trig}  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2, default=str))
    (out_dir / "verdict.md").write_text(markdown(v))
    return v


def markdown(v: dict[str, Any]) -> str:
    """Metrics only."""

    def pct(x: dict[str, float]) -> str:
        return (f"{x['rel']:+.2%} (diff {x['diff']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}], "
                f"n {x['n']})")  # fmt: skip

    lines = [f"# D78 item 3, C2: results grid vs weekly on dev: "
             f"{'PASS' if v['passed'] else 'FAIL'}", "",
             f"Warm top-flight matches {v['n_warm']}, predicted from a trigger refit "
             f"{v['n_affected']}; trigger refits with targets: "
             + ", ".join(f"{b} {n}" for b, n in v["trigger_refits"].items()), ""]  # fmt: skip
    for seg in ("affected", "all"):
        for m, x in v[seg].items():
            lines.append(f"- {seg}, {m}: {pct(x)} (needs diff <= 0)")
    lines.append("- ECE on affected, results - weekly (needs <= +0.005): " + ", ".join(
        f"{c} {x['diff']:+.4f}" for c, x in v["ece"].items()))  # fmt: skip
    lines.append(f"- matches not predicted from a trigger, max |p_home| difference: "
                 f"{v['unaffected_max_diff']:.1e}")  # fmt: skip
    lines += ["", "Per bundle (reported):"]
    for b, x in v["per_bundle"].items():
        lines.append(f"- {b}: affected {x['n_affected']}, log loss "
                     f"{x['affected']['1X2:log_loss']['rel']:+.2%}, RPS "
                     f"{x['affected']['1X2:rps']['rel']:+.2%}")  # fmt: skip
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="the C2 refits due this week (Monday, and triggers if on)")
    r.add_argument("--bundle", action="append", default=None)
    r.add_argument("--as-of", default=None,
                   help="one refit time: a Monday YYYY-MM-DD or a trigger YYYY-MM-DDTHH:MM; "
                        "default: everything due this week")  # fmt: skip
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    d = sub.add_parser("dev", help="D78 item 3: results grid vs weekly on dev, metrics only")
    d.add_argument("--bundle", action="append", default=None)
    d.add_argument("--out", default="reports/c2/results_grid")
    args = ap.parse_args()

    if args.cmd == "dev":
        v = dev(Path(args.out), args.bundle)
        print(markdown(v))
        return

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    cfg, conf = c2_live.scoring_config(), c2.load_config()
    now = datetime.now(UTC)
    store = bt._store(args.cache)
    bundles = args.bundle or list(conf.bundles)
    failed, not_ready = [], []
    with get_session() as s:
        if args.as_of:
            as_of = parse_as_of(args.as_of)
            if as_of > now:
                raise SystemExit(f"--as-of {as_of:%Y-%m-%dT%H:%M} is in the future")
            todo = [(b, as_of) for b in bundles if on_grid(s, cfg, conf, b, as_of)]
            skipped = sorted(set(bundles) - {b for b, _ in todo})
            if skipped:  # a dispatch names one time for every bundle (serve.yml input)
                print(f"not a refit time of {', '.join(skipped)}: skipped")
        else:
            todo = [(b, t) for b, t in due(s, cfg, conf, now, triggers_enabled()) if b in bundles]
        s.rollback()
        if not todo:
            print("C2: nothing due")
            return
        frames: dict[str, pl.DataFrame] = {}
        for bundle, as_of in todo:
            if bundle in not_ready:
                continue  # a later refit of a bundle waits for its earlier one
            df = frames.setdefault(bundle, bt._load(conf.bundles[bundle]))
            try:
                row = c2_live.refit(s, store, cfg, bundle, as_of, df, conf, git_commit=_git_sha())
            except c2_live.NotReady as exc:
                print(f"not ready: {exc}")  # the next dispatch or schedule retries
                not_ready.append(bundle)
                s.rollback()
                continue
            s.commit()
            print(f"{bundle} as of {as_of:%Y-%m-%d %H:%M}: model_run {row.model_run_id} "
                  f"{row.status}; {row.manifest['n_train']} training matches, "
                  f"{row.manifest['n_teams']} teams")  # fmt: skip
            if row.status != "ok":
                failed.append(f"{bundle} {as_of:%Y-%m-%d %H:%M}: {row.manifest['gate_failures']}")
    if failed:
        raise SystemExit(f"C2 Phase 1a refits failed: {failed}")
    if not_ready and args.as_of:
        raise SystemExit(f"not ready: {not_ready}")


if __name__ == "__main__":
    main()
