"""D111: the trial European forecasts' model fit (docs/BEYOND_LEAGUES_PLAN.md "Trial European
forecasts on the dashboard").

C1 v3 (`adatta.model.continental_v3`; C1 v2 plus each club's European offset, D112), not
promoted, fitted as O4's test fits it: on D62's 28-day
grid from the first 2026/27 target's Monday, trained on every finished match between two
bundles' clubs by then, 2026/27's included. That is fitting, not scoring: no forecast of a
2026/27 match is compared with its result here, or anywhere before O4 is read.

Training needs each side's strength as of its match's Monday. They are kept as one table in
R2 (`SIDES_KEY`, posterior means, which is all the fit reads): first from the stored dev and
holdout strengths, then each fit adds the matches since, from the live refit of that Monday
where there is one, else the production refit fitted as the backtest would. A side whose refit
fails its gates after D62's one redo is left out.

The fit's draws go to R2 under serving/, with a model_run row (component uefa_trial). A fit
failing its gates after the redo is recorded and never shown. `adatta.sim.uefa_trial` projects
from the stored draws with numpy alone.

    python -m adatta.model.continental_live sides --bundle B --part i/n --upload RUN   # once
    python -m adatta.model.continental_live fit [--fetch RUN --parts n]
    python -m adatta.model.continental_live check      # acceptance 1: the same model
The repo is public: logs carry metrics, never data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.model import continental as ct
from adatta.model import continental_v3 as v3

COMPONENT, WINDOW, MODEL = "uefa_trial", "live", "c1_continental_v3"
PREFIX = "serving/uefa_trial"
SIDES_KEY = f"{PREFIX}/sides.parquet"
FIRST_SEASON = 2026  # the first live season (O4's first look)
OPENED = "45949448002"  # the run that opened the UEFA holdout (D58); its strengths are stored
# stored strengths: run -> the target seasons taken from it (v2's dev run has the redone
# refits; the holdout run the two seasons after)
STORED = {"45975097719": range(2016, 2024), OPENED: range(2024, 2026)}
PARTS = 4  # of each stored run, per bundle
DONE = {"FT", "AET", "PEN"}
NO_MATCH = {"PST", "CANC", "ABD", "AWD", "WO"}
LOOKBACK = timedelta(days=14)  # unfinished matches this far back hold a fit
CHECK_N, CHECK_SEED = 50, 20261208

SIDE_SCHEMA = pl.Schema({
    "match_id": pl.Int64, "side": pl.Utf8, "att_mean": pl.Float64, "def_mean": pl.Float64,
    "rho_mean": pl.Float64, "gates_ok": pl.Boolean, "redone": pl.Boolean,
})  # fmt: skip


class NotReady(RuntimeError):
    """The results a fit needs are not in yet (rerun later)."""


def config_hash() -> str:
    """Everything that defines a fit besides its data."""
    cfg = {"model": MODEL, "seed": ct.SEED, "draws": ct.DRAWS, "chains": ct.CHAINS,
           "grid_days": ct.REFIT_DAYS, "rho_prior_sd": ct.RHO_PRIOR_SD, "phases": ct.PHASES,
           "bundles": ct.BUNDLE_ORDER, "kept": ct.SIDE_DRAWS, "max_goals": ct.MAX_GOALS,
           "redo": [ct.REDO_TARGET_ACCEPT, ct.REDO_DRAWS],
           "euro": [v3.SIGMA_PRIOR, *v3.phi_prior()], "again": v3.AGAIN_TARGET_ACCEPT}  # fmt: skip
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def fit_key(as_of: datetime) -> str:
    return f"{PREFIX}/{config_hash()[:12]}/{as_of:%Y%m%d}.npz"


# ------------------------------------------------------------------------------ training


def live_seasons(now: datetime) -> tuple[int, ...]:
    """FIRST_SEASON to the season `now` is in (they start in July)."""
    return tuple(range(FIRST_SEASON, (now.year if now.month >= 7 else now.year - 1) + 1))


def opened_key(store: RawStore) -> Any:
    """The spent UEFA holdout's key (its opening is checked)."""
    from adatta.eval import holdout as ho

    return ho.unlock(store, OPENED, ct.MODEL_NAME, ct.OPENING)


def training_targets(session: Session, store: RawStore, now: datetime) -> pl.DataFrame:
    """Every finished match between two bundles' clubs with a classed round: warm-up, dev,
    the opened holdout (its key is checked) and the live seasons."""
    tg = ct.targets(session, ct.bundles(), opened_key(store), also=live_seasons(now))
    return tg.filter(pl.col("cross") & pl.col("phase").is_not_null())


def grid_time(tg: pl.DataFrame, now: datetime) -> datetime:
    """The last time of O4's grid by `now`: every 28 days from the Monday of the first target
    of the live seasons, as `continental.run_fit` builds it."""
    from adatta.eval import harness

    live = tg.filter(pl.col("season") >= FIRST_SEASON)
    if live.is_empty():
        raise NotReady("no finished match between two bundles' clubs in the live seasons yet")
    return harness.as_of_times(live["monday"].min(), now, ct.REFIT_DAYS)[-1]  # type: ignore[arg-type]


def slim(rows: pl.DataFrame) -> pl.DataFrame:
    """The side columns the fit reads, from `continental.strengths` rows (with draws)."""
    if rows.is_empty():
        return pl.DataFrame(schema=SIDE_SCHEMA)
    if "redone" not in rows.columns:
        rows = rows.with_columns(redone=pl.lit(False))
    return rows.select(
        "match_id", "side", "att_mean", "def_mean", rho_mean=pl.col("rho").list.mean(),
        gates_ok="gates_ok", redone=pl.col("redone").fill_null(False),
    ).cast(SIDE_SCHEMA)  # fmt: skip


def merge(old: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
    """Both tables, a newer row replacing the older one of the same match and side."""
    both = pl.concat([old, new], how="vertical_relaxed")
    return both.unique(["match_id", "side"], keep="last", maintain_order=True)


def stored_sides(store: RawStore, tg: pl.DataFrame) -> pl.DataFrame:
    """The first table: the dev and holdout strengths already in R2."""
    season = dict(zip(tg["match_id"].to_list(), tg["season"].to_list(), strict=True))
    parts = []
    for run, years in STORED.items():
        keep = [m for m, y in season.items() if y in years]
        for b in ct.BUNDLE_ORDER:
            for i in range(PARTS):
                raw = store.get(f"{ct.PREFIX}/strengths/{run}/{b}_{i}of{PARTS}.parquet")
                rows = pl.read_parquet(io.BytesIO(raw))
                if rows.height:
                    parts.append(slim(rows.filter(pl.col("match_id").is_in(keep))))
    return pl.concat(parts)


def wanted(tg: pl.DataFrame, sides: pl.DataFrame) -> pl.DataFrame:
    """The sides still to rate, one row each (match_id, monday, team, league, side, bundle):
    from the holdout seasons on, those with no row, or a row from a refit that failed its
    gates and was never redone. (Dev's were settled by C1 v2's own run.)"""
    late = tg.filter(pl.col("season") > ct.DEV[-1])
    long = pl.concat([
        late.select("match_id", "monday", team=s, league=f"league_{s}", side=pl.lit(s),
                    bundle=f"bundle_{s}") for s in ("home", "away")
    ])  # fmt: skip
    settled = sides.filter(pl.col("gates_ok") | pl.col("redone")).select("match_id", "side")
    return long.join(settled, on=["match_id", "side"], how="anti").sort("monday", "match_id")


def live_refits(session: Session) -> dict[tuple[str, datetime], models.ModelRun]:
    """(bundle, as-of) -> the passing live production refit."""
    from adatta.eval import harness
    from adatta.model.backtest import production_spec
    from adatta.sim import serve

    MR = models.ModelRun
    rows = session.scalars(select(MR).where(
        MR.component == serve.COMPONENT, MR.window == serve.WINDOW, MR.status == "ok",
        MR.model_name == production_spec(harness.load_config()).model_name,
        MR.as_of.is_not(None))).all()  # fmt: skip
    return {(r.manifest["bundle"], ct._utc(r.as_of)): r for r in rows if r.as_of is not None}


def rated(session: Session, store: RawStore, todo: pl.DataFrame,
          log: Any = print) -> pl.DataFrame:  # fmt: skip
    """The sides of `todo` with their draws: a C2 side from Phase 1a as of its Monday; one of the
    five's from the live refit of that Monday if there is one, else the production refit
    (cached or fitted, with D62's redo)."""
    from adatta.eval import c2, harness
    from adatta.model import backtest as bt
    from adatta.sim import serve

    live = live_refits(session)
    session.commit()  # Neon drops a connection idle in a transaction during a fit
    spec = bt.production_spec(harness.load_config())
    every, out = ct.bundles(), []
    for (bundle,), mine in todo.group_by("bundle", maintain_order=True):
        b = str(bundle)
        mondays = sorted(set(mine["monday"].to_list()))
        if c2.is_c2(b):
            out.append(ct.c2_strengths(bt._load(every[b]), every[b], b, mine, mondays, log))
            continue
        fit_at = []
        for mon in mondays:
            run = live.get((b, ct._utc(mon)))
            if run is None:
                fit_at.append(mon)
                continue
            rf = serve.load_refit(store, run)
            at = mine.filter(pl.col("monday") == mon)
            rows = [{"match_id": r["match_id"], "side": r["side"], "gates_ok": True,
                     **five_side(rf, int(r["team"]), int(r["league"]))}
                    for r in at.iter_rows(named=True)]  # fmt: skip
            out.append(pl.DataFrame(rows))
        if fit_at:
            df = bt._load(every[b], spec.xg, spec.manager)
            out.append(ct.five_strengths(store, df, every[b], b, mine, fit_at, True, log))
    return pl.concat(out, how="diagonal_relaxed") if out else pl.DataFrame()


def rate(session: Session, store: RawStore, todo: pl.DataFrame,
         log: Any = print) -> pl.DataFrame:  # fmt: skip
    """The table's rows for `todo` (`rated`, means only)."""
    return slim(rated(session, store, todo, log))


def five_side(refit: Any, team: int, league: int) -> dict[str, Any]:
    """A side of one of the five's bundles from a serving refit (`continental.side_strength`
    on SIDE_DRAWS of its draws)."""
    n = np.asarray(refit.draws["attack_last"]).shape[1]
    idx = np.linspace(0, n - 1, ct.SIDE_DRAWS).astype(np.int64)
    return ct.side_strength(refit.draws, refit.fd, team, league, idx)


def training(tg: pl.DataFrame, sides: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    """The fit's rows: targets final by `as_of` whose two sides come from passing refits."""
    out = tg.filter(pl.col("kickoff") + ct.LAG <= as_of)
    ok = sides.filter(pl.col("gates_ok"))
    for s in ("home", "away"):
        mine = ok.filter(pl.col("side") == s).select(
            "match_id", pl.col("att_mean").alias(f"att_{s}"),
            pl.col("def_mean").alias(f"def_{s}"),
            pl.concat_list("rho_mean").alias(f"rho_{s}"))  # fmt: skip
        out = out.join(mine, on="match_id", how="inner")
    return out.sort("kickoff", "match_id")


def training_hash(train: pl.DataFrame) -> str:
    cols = train.select("match_id", "hg", "ag", "neutral", "att_home", "def_home", "att_away",
                        "def_away").sort("match_id")  # fmt: skip
    return hashlib.sha256(cols.write_csv().encode()).hexdigest()


# ----------------------------------------------------------------------------------- fit


def recorded(session: Session, as_of: datetime) -> models.ModelRun | None:
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.as_of == as_of,
                         MR.config_hash == config_hash()).order_by(MR.model_run_id.desc())
    ).first()  # fmt: skip


def latest(session: Session, now: datetime) -> tuple[models.ModelRun | None, list[str]]:
    """The newest passing fit with as_of <= now, and a problem if the newest failed."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.as_of <= now)
        .order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    problems = []
    if rows and rows[-1].status != "ok" and rows[-1].as_of is not None:
        problems.append(f"uefa trial: fit as of {ct._utc(rows[-1].as_of):%Y-%m-%d} failed")
    passing = [r for r in rows if r.status == "ok"]
    return (passing[-1] if passing else None), problems


def pending(session: Session, as_of: datetime) -> int:
    """UEFA matches that should be final by `as_of` but are not."""
    M, S, C = models.Match, models.Season, models.Competition
    return len(session.execute(
        select(M.match_id).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_(list(ct.COMPS)), C.is_national.is_(False),
               M.kickoff_time >= as_of - LOOKBACK, M.kickoff_time <= as_of - ct.LAG,
               M.status.not_in(DONE | NO_MATCH))
    ).all())  # fmt: skip


def encode(post: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    arrays: dict[str, Any] = {k: np.asarray(post[k]) for k in ("c", "h", "Q", "rho_u")}
    if "u" in post:  # C1 v3
        arrays |= {k: np.asarray(post[k]) for k in ("sigma_u", "phi_u", "u_clubs", "u_first")}
        arrays["u"] = np.asarray(post["u"], dtype=np.float32)
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def load(store: RawStore, run: models.ModelRun) -> dict[str, Any]:
    if run.trace_path is None:
        raise ValueError(f"model_run {run.model_run_id} has no stored draws")
    with np.load(io.BytesIO(store.get(run.trace_path))) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def load_sides(store: RawStore, tg: pl.DataFrame, parts: Iterable[str] = ()) -> pl.DataFrame:
    """The sides table (built from the stored runs the first time), with any uploaded parts."""
    raw = try_get(store, SIDES_KEY)
    sides = pl.read_parquet(io.BytesIO(raw)) if raw is not None else stored_sides(store, tg)
    for key in parts:
        sides = merge(sides, pl.read_parquet(io.BytesIO(store.get(key))).cast(SIDE_SCHEMA))
    return sides


def _put(store: RawStore, key: str, df: pl.DataFrame) -> None:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    store.put(key, buf.getvalue())


def fit(session: Session, store: RawStore, now: datetime, git_commit: str, lockfile_hash: str,
        parts: Iterable[str] = (), fitter: Any = v3.fit
        ) -> models.ModelRun | None:  # fmt: skip
    """The grid's latest fit, recorded in model_run; None if it already is."""
    tg = training_targets(session, store, now)
    as_of = grid_time(tg, now)
    if recorded(session, as_of) is not None:
        return None
    n = pending(session, as_of)
    if n:
        raise NotReady(f"{n} UEFA matches before {as_of:%Y-%m-%d} have no result yet")
    tg = tg.filter(pl.col("kickoff") + ct.LAG <= as_of)
    sides = load_sides(store, tg, parts)
    todo = wanted(tg, sides)
    if todo.height:
        print(f"rating {todo.height} sides", flush=True)
        sides = merge(sides, rate(session, store, todo))
    _put(store, SIDES_KEY, sides)
    train = training(tg, sides, as_of)
    session.commit()
    t0 = time.time()
    post, diag = fitter(train, True, rho_u=True)
    secs = time.time() - t0
    key = fit_key(as_of)
    store.put(key, encode(post))
    q = np.asarray(post["Q"])
    row = models.ModelRun(
        model_name=MODEL, component=COMPONENT, status="ok" if diag["gates_ok"] else "failed",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=config_hash(), lockfile_hash=lockfile_hash,
        data_snapshot_hash=training_hash(train), seed=ct.SEED, trace_path=key,
        manifest={"decision": "D112", "promoted": False, "n_train": train.height,
                  "left_out": tg.height - train.height,
                  "train_max_kickoff": str(train["kickoff"].max()), "seconds": secs,
                  "rhat": diag.get("rhat"), "divergences": diag.get("divergences"),
                  "redone": bool(diag.get("redone")), "again": bool(diag.get("again")),
                  **{k: [float(post[k].mean()), float(post[k].std())]
                     for k in ("sigma_u", "phi_u")}, "rho_u": diag.get("rho_u"),
                  "q": dict(zip(ct.BUNDLE_ORDER, q.mean(axis=0).tolist(), strict=True)),
                  "ppc_total": [diag.get("ppc_total_pred"), diag.get("ppc_total_obs")]},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


# --------------------------------------------------------------------------------- check


def check(session: Session, store: RawStore, now: datetime) -> dict[str, Any]:
    """Acceptance 1: the serving code's 1X2 against `continental.predict` on CHECK_N matches of
    2024/25-2025/26, from their stored strengths and the latest fit. No result is read."""
    from adatta.sim import serve
    from adatta.sim import uefa_trial as ut

    run, _ = latest(session, now)
    if run is None:
        raise NotReady("no passing fit yet")
    post = load(store, run)
    tg = training_targets(session, store, now).drop("hg", "ag")
    tg = tg.filter(pl.col("season").is_in(list(STORED[OPENED])))
    parts = [pl.read_parquet(io.BytesIO(store.get(
        f"{ct.PREFIX}/strengths/{OPENED}/{b}_{i}of{PARTS}.parquet")))
        for b in ct.BUNDLE_ORDER for i in range(PARTS)]  # fmt: skip
    joined = ct.join_sides(tg, pl.concat([p for p in parts if p.height], how="diagonal_relaxed"))
    joined = joined.sample(min(CHECK_N, joined.height), seed=CHECK_SEED)
    want = ct.predict(post, v3.shifted(post, joined) if "u" in post else joined)
    worst = 0.0
    for r, p in zip(joined.iter_rows(named=True), want, strict=True):
        h, a = ({"att": r[f"att_draws_{s}"], "def": r[f"def_draws_{s}"],
                 "kappa": r[f"kappa_{s}"]} for s in ("home", "away"))  # fmt: skip
        m = ut.matrices(post, r["bundle_home"], r["bundle_away"], r["neutral"], r["phase"], h, a,
                        ut.gap(post, r["home"], r["away"], r["season"]))  # fmt: skip
        got = serve.market_draws(m)
        mine = [float(got[("1X2", None, s)].mean()) for s in serve.RESULTS]
        worst = max(worst, float(np.abs(np.asarray(mine) - p).max()))
    return {"matches": joined.height, "max_abs_diff": worst,
            "ok": joined.height == CHECK_N and worst <= 1e-9}  # fmt: skip


# ----------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _file_hash, _git_sha

    ap = argparse.ArgumentParser(prog="adatta.model.continental_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sides", help="rate one bundle's missing sides, in parts (bootstrap)")
    a.add_argument("--bundle", required=True, choices=ct.BUNDLE_ORDER)
    a.add_argument("--part", default="0/1")
    a.add_argument("--upload", required=True, metavar="RUN_ID")
    f = sub.add_parser("fit", help="the grid's latest fit, if it is not recorded")
    f.add_argument("--fetch", default="", metavar="RUN_ID", help="the bootstrap's parts")
    f.add_argument("--bundles", default="", help="the bundles that run rated, comma-separated")
    f.add_argument("--parts", type=int, default=1)
    sub.add_parser("check", help="acceptance 1 (D111)")
    args = ap.parse_args(argv)
    store, now = make_store(get_settings()), datetime.now(UTC)
    with get_session() as s:
        if args.cmd == "check":
            out = check(s, store, now)
            s.rollback()
            print(json.dumps(out))
            if not out["ok"]:
                raise SystemExit("acceptance 1: FAIL")
            return
        if args.cmd == "sides":
            i, n = (int(x) for x in args.part.split("/"))
            tg = training_targets(s, store, now)
            tg = tg.filter(pl.col("kickoff") + ct.LAG <= grid_time(tg, now))
            todo = wanted(tg, load_sides(store, tg)).filter(pl.col("bundle") == args.bundle)
            mondays = sorted(set(todo["monday"].to_list()))[i::n]
            rows = rate(s, store, todo.filter(pl.col("monday").is_in(mondays)))
            _put(store, f"{PREFIX}/parts/{args.upload}/{args.bundle}_{i}of{n}.parquet", rows)
            bad = rows.filter(~pl.col("gates_ok")).height
            print(f"{args.bundle} {i}/{n}: {len(mondays)} Mondays, {rows.height} sides, "
                  f"{bad} from failing refits")  # fmt: skip
            return
        keys = [f"{PREFIX}/parts/{args.fetch}/{b}_{i}of{args.parts}.parquet"
                for b in args.bundles.split(",") if b for i in range(args.parts)
                ] if args.fetch else []  # fmt: skip
        try:
            row = fit(s, store, now, _git_sha(), _file_hash("uv.lock"), keys)
        except NotReady as exc:
            print(f"not ready: {exc}")
            return
        s.commit()
        if row is None:
            print(f"no trial fit due ({now:%Y-%m-%d}): the grid's latest is recorded")
            return
        m = row.manifest
        print(f"trial fit as of {row.as_of:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
              f"{m['n_train']} train ({m['left_out']} left out), {m['seconds']:.0f} s; rhat "
              f"{m['rhat']:.3f}, divergences {m['divergences']:.0f}"
              + (" (redone)" if m["redone"] else ""))  # fmt: skip


if __name__ == "__main__":
    main()
