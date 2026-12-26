"""D159's live refits: D118's v2 (adatta.model.national_women, unchanged in form, priors,
sampler, seed and rerun rule) refitted each Monday 00:00 UTC on every finished women's
international, only in weeks with a women's fixture within the projection horizon. The draws go
to R2 under serving/women/, with the refit's base matrices B_c and each side's experience
beside them (`women_blend`), and a model_run row (component women, window live) records it. A
refit failing a sampler gate after the rerun is recorded and never served.

Training reads past the women's dev window only once D159 has opened the women's holdout (its
claim, `adatta.eval.women_blend claim`): serving never trains on holdout-period rows before
the test that judges them has opened them. `adatta.sim.women_serve` projects with numpy alone.

    python -m adatta.model.women_live refit                  # this week's, if due
    python -m adatta.model.women_live refit --as-of 2027-02-22
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.config import load_competitions
from adatta.db import models
from adatta.eval.harness import HoldoutLocked, week_start
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_live as nl
from adatta.model import national_women as nw
from adatta.model import women_blend as wb

COMPONENT = "women"
WINDOW = "live"
SERVE_PREFIX = "serving/women"
HORIZON = nl.HORIZON


class NotReady(RuntimeError):
    """The results a refit needs are not in yet (rerun later)."""


def config_hash() -> str:
    cfg = {"version": nw.VERSION, "form": nw.FORM, "friendly_weight": nt.FRIENDLY_WEIGHT,
           "draws": nt.DRAWS, "tune": nt.TUNE, "chains": nt.CHAINS,
           "target_accept": nt.TARGET_ACCEPT, "rerun_draws": nt.RERUN_DRAWS, "keep": nt.KEEP,
           "window_days": nt.WINDOW.days, "lag_hours": nt.LAG.total_seconds() / 3600,
           "seed": nt.SEED, "max_goals": nt.MAX_GOALS, "blend": wb.gate()}  # fmt: skip
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def refit_key(as_of: datetime) -> str:
    return f"{SERVE_PREFIX}/{config_hash()[:12]}/{as_of:%Y%m%dT%H%M}.npz"


def base_key(trace: str) -> str:
    return trace.removesuffix(".npz") + ".base.npz"


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def comps() -> set[str]:
    return {str(c.league_id) for c in load_competitions(nw.COMPS_FILE)}


def frame(session: Session, store: RawStore, keep: Any) -> pl.DataFrame:
    """Women's internationals between two servable sides that `keep` accepts, as D117's
    targets are shaped (each team as its side, a listed-twice match once)."""
    conf, side = nw.sides(session, store)
    return nw.tidy(nt.national_frame(session, store, keep, side=conf), side, comps())


def opened(store: RawStore) -> bool:
    """D159 has claimed the women's holdout (so live training may read its period)."""
    from adatta.eval import holdout as ho

    raw = try_get(store, ho.MARKERS[str(wb.gate()["holdout"]["opening"])])
    return raw is not None and json.loads(raw).get("model") == wb.MODEL


def live_targets(session: Session, store: RawStore, upto: datetime) -> pl.DataFrame:
    """Every finished women's international before `upto`, from 2015-06 (D117's warm-up)."""
    if upto > nw.DEV[1] and not opened(store):
        raise HoldoutLocked("live women's training reads past dev only once D159 has opened the "
                            "women's holdout")  # fmt: skip

    def keep(m: Any, g: tuple[int | None, int | None]) -> bool:
        return (m.status in nt.FINISHED and nw.WARM_FROM <= ct._utc(m.kickoff_time) < upto
                and g[0] is not None and g[1] is not None)  # fmt: skip

    return frame(session, store, keep)


def upcoming(session: Session, store: RawStore, now: datetime,
             horizon: timedelta = HORIZON) -> pl.DataFrame:  # fmt: skip
    """Women's fixtures between two servable sides, not played or called off, kicking off in
    (now, now + horizon]. Cheap when there are none (the capture tick calls it)."""
    M, S, C = models.Match, models.Season, models.Competition
    any_ = session.scalars(
        select(M.match_id).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.is_national, C.source_ref.in_(sorted(comps())), M.kickoff_time > now,
               M.kickoff_time <= now + horizon).limit(1)
    ).first()  # fmt: skip
    if any_ is None:
        return pl.DataFrame(schema=nt.TARGET_SCHEMA)

    def keep(m: Any, _: tuple[int | None, int | None]) -> bool:
        k = ct._utc(m.kickoff_time)
        return now < k <= now + horizon and m.status not in nl.NO_MATCH | set(nt.FINISHED)

    return frame(session, store, keep)


def recorded(session: Session, as_of: datetime) -> models.ModelRun | None:
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW,
                         MR.config_hash == config_hash(), MR.as_of == as_of,
                         MR.status.in_(("ok", "failed")))
        .order_by(MR.model_run_id.desc())
    ).first()  # fmt: skip


def due(session: Session, store: RawStore, now: datetime) -> datetime | None:
    """This week's Monday refit, if a women's fixture kicks off within the horizon, the
    weights are recorded, D159 has opened the holdout, and the refit is not recorded yet."""
    monday = week_start(now)
    if recorded(session, monday) is not None or wb.provisional(session) is None:
        return None
    if not opened(store):  # live training reads past dev only after D159's claim
        return None
    return monday if upcoming(session, store, now).height else None


def pending(session: Session, store: RawStore, as_of: datetime) -> int:
    """Women's internationals final by as_of (kickoff + LAG) in the last 14 days, unfinished."""

    def keep(m: Any, _: tuple[int | None, int | None]) -> bool:
        k = ct._utc(m.kickoff_time)
        return (as_of - nl.RESULT_LOOKBACK <= k <= as_of - nt.LAG
                and m.status not in nt.FINISHED and m.status not in nl.NO_MATCH)  # fmt: skip

    return frame(session, store, keep).height


def training_hash(train: pl.DataFrame) -> str:
    return nl.training_hash(train)


def refit(
    session: Session,
    store: RawStore,
    as_of: datetime,
    git_commit: str = "unknown",
    lockfile_hash: str = "unknown",
    now: datetime | None = None,
) -> models.ModelRun:
    """The live refit as of `as_of` (stored draws reused), its B_c and experience stored
    beside the draws, recorded in model_run. An existing row is returned unchanged."""
    if as_of > (now or datetime.now(UTC)):
        raise ValueError(f"a refit as of {as_of:%Y-%m-%d %H:%M} is in the future")
    have = recorded(session, as_of)
    if have is not None:
        return have
    n = pending(session, store, as_of)
    if n:
        raise NotReady(f"{n} women's internationals before {as_of:%Y-%m-%d} have no result yet")
    tg = live_targets(session, store, as_of)
    train = nt.training(tg, as_of)
    session.commit()  # Neon drops a connection idle in a transaction
    key = refit_key(as_of)
    post, diag = nt.cached_fit(store, tg, as_of, nt.FRIENDLY_WEIGHT, key=key, **nw.FORM)
    seen = wb.side_counts(train)
    buf = io.BytesIO()
    np.savez_compressed(buf, base=wb.stack(wb.base(train)),
                        sides=np.array(sorted(seen), dtype=np.int64),
                        counts=np.array([seen[s] for s in sorted(seen)],
                                        dtype=np.int64))  # fmt: skip
    store.put(base_key(key), buf.getvalue())
    failures = [c for c in nt.SAMPLER_CHECKS if c in diag["failed"]]
    row = models.ModelRun(
        model_name=nw.model_name(), component=COMPONENT,
        status="failed" if failures else "ok", created_at=datetime.now(UTC), as_of=as_of,
        window=WINDOW, git_commit=git_commit, config_hash=config_hash(),
        lockfile_hash=lockfile_hash, data_snapshot_hash=training_hash(train), seed=nt.SEED,
        trace_path=key,
        manifest={"decision": "D159", "n_train": diag["n_train"], "n_teams": diag["n_teams"],
                  "n_months": diag["n_months"], "train_max_kickoff": diag["train_max_kickoff"],
                  "seconds": diag["seconds"], "draws": diag.get("draws"),
                  "rerun": "first_attempt" in diag, "gate_failures": failures,
                  "reported": [f for f in diag["failed"] if f not in failures],
                  "rhat": diag.get("rhat"), "divergences": diag.get("divergences"),
                  "base_path": base_key(key)},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def load(store: RawStore, run: models.ModelRun) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the refit's draws, {"base": class -> B_c, "seen": side -> matches})."""
    if run.trace_path is None:
        raise ValueError(f"model_run {run.model_run_id} has no stored draws")
    z = np.load(io.BytesIO(store.get(run.trace_path)))
    post = {k: np.asarray(z[k]) for k in z.files}
    b = np.load(io.BytesIO(store.get(base_key(run.trace_path))))
    seen = dict(zip(b["sides"].tolist(), b["counts"].tolist(), strict=True))
    return post, {"base": wb.unstack(np.asarray(b["base"])), "seen": seen}


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _file_hash, _git_sha

    ap = argparse.ArgumentParser(prog="adatta.model.women_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit")
    r.add_argument(
        "--as-of", default="", help="a Monday (YYYY-MM-DD); default: this week's, if due"
    )
    args = ap.parse_args()
    store = make_store(get_settings())
    now = datetime.now(UTC)
    with get_session() as s:
        if args.as_of:
            todo: datetime | None = week_start(nl._parse(args.as_of))
        else:
            todo = due(s, store, now)
        s.rollback()
        if todo is None:
            print(f"no women's refit due ({now:%Y-%m-%d %H:%M}): no women's fixture within "
                  f"{HORIZON.days} days, no recorded weights, or this week's is "
                  "recorded")  # fmt: skip
            return
        try:
            row = refit(s, store, todo, _git_sha(), _file_hash("uv.lock"))
        except NotReady as exc:
            print(f"not ready: {exc}")
            return
        s.commit()
        m = row.manifest
        print(f"women's refit {todo:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
              f"{m['n_train']} train, {m['n_teams']} sides; {m['seconds']:.0f} s; rhat "
              f"{m['rhat']:.3f}; gate failures "
              f"{', '.join(m['gate_failures']) or 'none'}")  # fmt: skip


if __name__ == "__main__":
    main()
