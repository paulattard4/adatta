"""Second divisions (D152): live Phase 1a refits of the divisions that passed their holdout.

Wave C's route (`adatta.model.p6c_live`) on `config/tier2.yml`: each division is fitted with its
country's top flight, every result training data from kickoff + the result lag, as the holdout
was (`adatta.eval.tier2.load_matches`: renamed divisions under their new id, regional groups
apart in the fit). The families' modules and configs are read, never edited, so the served
top-flight fits, their keys and their forecasts do not change.

Refits are `phase1a_tier2` rows (component tier2, window live). Only divisions recorded as
champion at the holdout (`phase1a_tier2_<id>`, `python -m adatta.eval.tier2 record`) are refitted
and projected (`adatta.sim.tier2_serve`), every regional group of a division with it. The
divisions that failed are not refitted: their retest is one look after 2028-07-01 (D152 (3)(a)).

    python -m adatta.model.tier2_live refit                      # every champion, this Monday
    python -m adatta.model.tier2_live refit --as-of 2027-01-04 --bundle netherlands_2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness, p6c, tier2
from adatta.model import c2_live, p6b_live

MODEL = tier2.MODEL_NAME  # the live refits' model_name; champions are MODEL_<division id>
COMPONENT = tier2.PREFIX
WINDOW = "live"
PREFIX = "serving/tier2_phase1a"
SEED = c2_live.SEED
TAIL_MAX = c2_live.TAIL_MAX
CODE = ("adatta/model/tier2_live.py", *p6b_live.CODE)
NotReady = c2_live.NotReady


class Tier2Config(p6c.P6cConfig):
    """The divisions as a family config: a bundle per division (`<bundle>_2`, the women's
    `<bundle>_women_2`) holding the fit's leagues, top flight first; its targets are the
    division's leagues; every league is training data from kickoff + the lag."""

    division_of: dict[str, tier2.Division] = {}

    model_config = {"arbitrary_types_allowed": True}


def name_of(d: tier2.Division) -> str:
    return f"{d.bundle}_women_2" if d.family == "wclub" else f"{d.bundle}_2"


@cache
def load_config() -> Tier2Config:
    """Built from `config/tier2.yml` and the families' configs (rounds and no-home lists)."""
    bundles: dict[str, list[int]] = {}
    targets: dict[str, list[int]] = {}
    rounds: dict[int, dict[str, Any]] = {}
    no_home: set[int] = set()
    of: dict[str, tier2.Division] = {}
    for d in tier2.divisions():
        fam = tier2.family_config(d.family)
        name = name_of(d)
        bundles[name], targets[name], of[name] = list(d.leagues), list(d.second), d
        no_home |= set(d.no_home)
        for stored, merged in zip(d.stored, d.merged, strict=True):
            got = fam.rounds.get(stored, {})
            rounds[merged] = {**got, **rounds.get(merged, {})}
            rounds.setdefault(stored, got)
    every = sorted({lg for ls in bundles.values() for lg in ls})
    return Tier2Config(second_tier_available="07-01", bundles=bundles, targets=targets,
                       rounds=rounds, no_home=sorted(no_home), live_history=every,
                       max_goals_by_bundle={b: tier2.gate()["max_goals"] for b in bundles},
                       division_of=of)  # fmt: skip


VERDICT = "reports/tier2/holdout.json"  # the holdout verdict the champions are recorded from


@cache
def passed_leagues(path: str = VERDICT) -> dict[int, str]:
    """League (every group of a division that passed its holdout) -> its bundle, from the
    stored verdict; no database read (the API's league map and the Coverage page)."""
    conf = load_config()
    ids = {int(x) for x in json.loads(Path(path).read_text())["passed"]}
    return {lg: b for b, d in conf.division_of.items() if d.id in ids for lg in d.second}


def scoring_config() -> harness.EvalConfig:
    """The holdout's: Phase 1a's selected settings, weekly refits, matrices to 30 goals."""
    return tier2.config(tier2.gate())


def config_hash(cfg: harness.EvalConfig) -> str:
    """Changes with the Phase 1a settings, the cap, the window, D152's scope (its config, gate,
    code and the families' configs) and this code (with the fit code it reuses)."""
    sel = cfg.phase1a_selected
    h = hashlib.sha256(json.dumps({
        "model": MODEL, "half_life_days": sel.half_life_days, "prior_sd": sel.team_prior_sd,
        "max_goals": cfg.max_goals, "lookback_days": cfg.lookback_days,
        "lag_hours": cfg.result_available_after_hours, "tier2": tier2.digest(),
    }, sort_keys=True).encode())  # fmt: skip
    for f in CODE:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h}/{bundle}/{harness.stamp(as_of)}.npz"


def load(session: Session, bundle: str, cfg: harness.EvalConfig,
         conf: Tier2Config | None = None) -> pl.DataFrame:  # fmt: skip
    """The division's fit rows, as the holdout loaded them."""
    d = (conf or load_config()).division_of[bundle]
    return tier2.load_matches(session, d, cfg.result_available_after_hours)


def fit_as_of(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
              bundle: str, conf: Tier2Config | None = None) -> c2_live.Fit:  # fmt: skip
    """Phase 1a as of `as_of`: wave B's `fit_as_of` (D109's fitter for a no-home league)."""
    return p6b_live.fit_as_of(df, leagues, cfg, as_of, bundle, conf or load_config())


def champions(session: Session) -> dict[int, models.ModelRun]:
    """League -> its division's `phase1a_tier2_<id>` champion row, for every group of the
    division (Bosnia: 316, 317); only these are served."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT,
                         MR.model_name.like(f"{MODEL}\\_%", escape="\\"),
                         MR.status == "champion").order_by(MR.model_run_id)
    ).all()  # fmt: skip
    groups = {d.id: d.second for d in load_config().division_of.values()}
    out: dict[int, models.ModelRun] = {}
    for r in rows:
        lg = int(r.manifest["league_id"])
        for g in groups.get(lg, (lg,)):
            out[int(g)] = r
    return out


def refit(session: Session, store: RawStore, bundle: str, as_of: datetime, df: pl.DataFrame,
          conf: Tier2Config, git_commit: str = "unknown") -> models.ModelRun:  # fmt: skip
    """Fit one division as of `as_of` (or reuse its stored fit) and record it, as
    `p6c_live.refit`. An existing passing row for the same refit is returned unchanged."""
    from adatta.model.backtest import _file_hash

    cfg = scoring_config()
    h = config_hash(cfg)
    MR = models.ModelRun
    for row in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.model_name == MODEL,
                         MR.config_hash == h, MR.as_of == as_of, MR.status == "ok")
    ):  # fmt: skip
        if row.manifest.get("bundle") == bundle:
            return row
    leagues = conf.bundles[bundle]
    lag = cfg.result_available_after_hours
    n = sum(c2_live.pending_results(session, lg, as_of, lag, conf)
            for lg in conf.targets_of(bundle))  # fmt: skip
    if n:
        raise NotReady(f"{bundle}: {n} matches before {as_of:%Y-%m-%d} have no result yet")
    session.commit()  # end the read transaction before the fit (Neon idle limit)
    k = key(h, bundle, as_of)
    cached = try_get(store, k)
    if cached is not None:
        fit, _ = c2_live.decode(cached)
    else:
        fit = fit_as_of(df, leagues, cfg, as_of, bundle, conf)
        store.put(k, c2_live.encode(fit, {"model": MODEL, "config_hash": h}))
    failures = c2_live.gate_failures(fit)
    row = MR(
        model_name=MODEL, component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=h, lockfile_hash=_file_hash("uv.lock"),
        data_snapshot_hash=fit.training_hash, seed=SEED, trace_path=k,
        manifest={"bundle": bundle, "leagues": leagues, "n_train": fit.n_train,
                  "n_teams": len(fit.team_ids), "gate_failures": failures,
                  "max_goals": cfg.max_goals, "rho": fit.params.rho,
                  "no_home": [lg for lg in leagues if lg in conf.no_home]},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def served_bundles(session: Session, conf: Tier2Config | None = None) -> list[str]:
    """Divisions with a champion row, in the config's order."""
    conf = conf or load_config()
    champs = champions(session)
    return [b for b in conf.bundles if any(lg in champs for lg in conf.targets_of(b))]


CHECKED = ("netherlands_2", "bosnia_2", "finland_2", "japan_2", "england_women_2")


def reproduce(store: RawStore, run: str, bundles: tuple[str, ...] = CHECKED, weeks: int = 3,
              ) -> dict[str, Any]:  # fmt: skip
    """The serving check: the live refit (`fit_as_of` on `load`) against the holdout's scored
    1X2 forecasts, read from its stored predictions (match level, the store only), on `weeks`
    of each division's holdout Mondays: a July-to-May division (Netherlands), regional groups
    (Bosnia), a renamed one (Finland), a calendar-year one (Japan) and the women's (England).
    Metrics only."""
    import io

    import numpy as np

    from adatta.db.session import get_session

    conf, cfg = load_config(), scoring_config()
    scored = pl.read_parquet(io.BytesIO(store.get(f"{tier2.PREFIX}/{run}/holdout.parquet")))
    out: dict[str, Any] = {"run": run, "divisions": {}}
    for b in bundles:
        d = conf.division_of[b]
        with get_session() as s:
            df = load(s, b, cfg, conf)
            s.rollback()
        # the scored rows carry the division's first id (judged together): each match's own
        # group is the fit's league
        own = df.select("match_id", group="league_id")
        mine = (scored.filter((pl.col("model") == "dixon_coles")
                              & pl.col("league_id").is_in(list(d.second)))
                .join(own, on="match_id", how="left"))  # fmt: skip
        hw = sorted(mine["as_of"].unique().to_list())
        worst, n = 0.0, 0
        for week in [hw[i] for i in np.linspace(0, len(hw) - 1, weeks).astype(int)]:
            fit = fit_as_of(df, conf.bundles[b], cfg, week, b, conf)
            for r in mine.filter(pl.col("as_of") == week).iter_rows(named=True):
                m, _ = fit.matrix(r["home"], r["away"], r["group"], cfg.max_goals)
                a, c = np.indices(m.shape)
                got = np.array((m[a > c].sum(), np.trace(m), m[a < c].sum()))
                worst = max(worst, float(np.abs(got - (r["p_home"], r["p_draw"],
                                                       r["p_away"])).max()))  # fmt: skip
                n += 1
        out["divisions"][b] = {"weeks": weeks, "matches": n, "max_abs_1x2": worst}
        print(f"{b}: {n} matches, max |1X2 difference| {worst:.1e}", flush=True)
    out["max_abs_1x2"] = max(x["max_abs_1x2"] for x in out["divisions"].values())
    out["ok"] = out["max_abs_1x2"] < 1e-3  # the holdout's weekly fits are warm-started
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.tier2_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="this Monday's Phase 1a refit of every champion division")
    r.add_argument("--bundle", action="append", default=None)
    r.add_argument("--as-of", default=None, help="a Monday YYYY-MM-DD (default: this week's)")
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    c = sub.add_parser("check", help="the serving check: reproduce the holdout's forecasts")
    c.add_argument("--run", default="holdout-20261223T085210Z")
    c.add_argument("--out", default="reports/tier2/serving_check.json")
    args = ap.parse_args()

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    if args.cmd == "check":
        from adatta.adapters.storage import make_store
        from adatta.config import get_settings

        res = reproduce(make_store(get_settings()), args.run)
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
        print(f"reproduces to {res['max_abs_1x2']:.1e}: {'ok' if res['ok'] else 'FAIL'}")
        return
    conf, cfg = load_config(), scoring_config()
    # a results trigger (YYYY-MM-DDTHH:MM) is no Monday either
    if args.as_of and (len(args.as_of) != 10
                       or datetime.strptime(args.as_of, "%Y-%m-%d").weekday() != 0):  # fmt: skip
        print(f"--as-of {args.as_of} is not a Monday: the divisions refit on Mondays only; skipped")
        return
    as_of = (c2_live._parse_as_of(args.as_of) if args.as_of
             else harness.week_start(datetime.now(UTC)))  # fmt: skip
    store = bt._store(args.cache)
    failed, not_ready = [], []
    with get_session() as s:
        for bundle in args.bundle or served_bundles(s, conf):
            df = load(s, bundle, cfg, conf)
            s.rollback()
            try:
                row = refit(s, store, bundle, as_of, df, conf, git_commit=_git_sha())
            except NotReady as exc:
                print(f"not ready: {exc}")
                not_ready.append(bundle)
                s.rollback()
                continue
            s.commit()
            print(f"{bundle} as of {as_of:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
                  f"{row.manifest['n_train']} training matches")  # fmt: skip
            if row.status != "ok":
                failed.append(f"{bundle}: {row.manifest['gate_failures']}")
    if failed:
        raise SystemExit(f"second-division Phase 1a refits failed: {failed}")
    if not_ready and args.as_of:
        raise SystemExit(f"not ready: {not_ready}")


if __name__ == "__main__":
    main()
