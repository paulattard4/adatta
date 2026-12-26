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
    python -m adatta.model.women_live --line youth refit     # D160: men's youth internationals

D160's line (`wb.YOUTH`) is the same refit on adatta.model.national_youth's targets: component
youth_int, draws under serving/youth_int/, its own holdout opening. The women's line is unchanged
(its config hash included).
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


DECISION = {"women": "D159", "youth": "D160"}
YOUTH_LEVELS = ("u15", "u16", "u17", "u18", "u19", "u20", "u21", "u22", "u23")


def config_hash(line: wb.Line = wb.WOMEN) -> str:
    mod = line.mod()
    cfg = {"version": mod.VERSION, "form": mod.FORM, "friendly_weight": nt.FRIENDLY_WEIGHT,
           "draws": nt.DRAWS, "tune": nt.TUNE, "chains": nt.CHAINS,
           "target_accept": nt.TARGET_ACCEPT, "rerun_draws": nt.RERUN_DRAWS, "keep": nt.KEEP,
           "window_days": nt.WINDOW.days, "lag_hours": nt.LAG.total_seconds() / 3600,
           "seed": nt.SEED, "max_goals": nt.MAX_GOALS,
           "blend": wb.gate(line=line)}  # fmt: skip
    if line is not wb.WOMEN:  # the women's hash as D159 built it
        cfg["line"] = line.name
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def refit_key(as_of: datetime, line: wb.Line = wb.WOMEN) -> str:
    return f"{line.serve_prefix}/{config_hash(line)[:12]}/{as_of:%Y%m%dT%H%M}.npz"


def base_key(trace: str) -> str:
    return trace.removesuffix(".npz") + ".base.npz"


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def comps(line: wb.Line = wb.WOMEN) -> set[str]:
    if line is wb.WOMEN:
        return {str(c.league_id) for c in load_competitions(nw.COMPS_FILE)}
    out: set[str] = line.mod().comps()
    return out


def frame(session: Session, store: RawStore, keep: Any, line: wb.Line = wb.WOMEN
          ) -> pl.DataFrame:  # fmt: skip
    """The line's internationals between two servable sides that `keep` accepts, as its
    targets are shaped (each team as its side, a listed-twice match once)."""
    if line is not wb.WOMEN:
        out: pl.DataFrame = line.mod().frame(session, store, keep)
        return out
    conf, side = nw.sides(session, store)
    return nw.tidy(nt.national_frame(session, store, keep, side=conf), side, comps())


def opened(store: RawStore, line: wb.Line = wb.WOMEN) -> bool:
    """The line's test has claimed its holdout (so live training may read its period)."""
    from adatta.eval import holdout as ho

    raw = try_get(store, ho.MARKERS[str(wb.gate(line=line)["holdout"]["opening"])])
    return raw is not None and json.loads(raw).get("model") == line.component


def live_targets(session: Session, store: RawStore, upto: datetime, line: wb.Line = wb.WOMEN
                 ) -> pl.DataFrame:  # fmt: skip
    """Every finished international of the line before `upto`, from its warm-up."""
    mod = line.mod()
    if upto > mod.DEV[1] and not opened(store, line):
        raise HoldoutLocked(f"live {line.label} training reads past dev only once "
                            f"{DECISION[line.name]} has opened its holdout")  # fmt: skip

    def keep(m: Any, g: tuple[int | None, int | None]) -> bool:
        return (m.status in nt.FINISHED and mod.WARM_FROM <= ct._utc(m.kickoff_time) < upto
                and g[0] is not None and g[1] is not None)  # fmt: skip

    return frame(session, store, keep, line)


def upcoming(session: Session, store: RawStore, now: datetime,
             horizon: timedelta = HORIZON, line: wb.Line = wb.WOMEN) -> pl.DataFrame:  # fmt: skip
    """The line's fixtures between two servable sides, not played or called off, kicking off
    in (now, now + horizon]. Cheap when there are none (the capture tick calls it)."""
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    q = (select(M.match_id).join(S, S.season_id == M.season_id)
         .join(C, C.competition_id == S.competition_id)
         .where(C.is_national, C.source_ref.in_(sorted(comps(line))), M.kickoff_time > now,
                M.kickoff_time <= now + horizon))  # fmt: skip
    if line is not wb.WOMEN:  # youth: a youth side at home (league 10 is senior friendlies too)
        youth = select(T.team_id).where(T.is_national, T.gender == "men",
                                        T.team_level.in_(YOUTH_LEVELS))  # fmt: skip
        q = q.where(M.home_team_id.in_(youth))
    if session.scalars(q.limit(1)).first() is None:
        return pl.DataFrame(schema=nt.TARGET_SCHEMA)

    def keep(m: Any, _: tuple[int | None, int | None]) -> bool:
        k = ct._utc(m.kickoff_time)
        return now < k <= now + horizon and m.status not in nl.NO_MATCH | set(nt.FINISHED)

    return frame(session, store, keep, line)


def recorded(session: Session, as_of: datetime, line: wb.Line = wb.WOMEN
             ) -> models.ModelRun | None:  # fmt: skip
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == line.live_component, MR.window == WINDOW,
                         MR.config_hash == config_hash(line), MR.as_of == as_of,
                         MR.status.in_(("ok", "failed")))
        .order_by(MR.model_run_id.desc())
    ).first()  # fmt: skip


def due(session: Session, store: RawStore, now: datetime, line: wb.Line = wb.WOMEN
        ) -> datetime | None:  # fmt: skip
    """This week's Monday refit, if a fixture of the line kicks off within the horizon, the
    weights are recorded, its test has opened the holdout, and the refit is not recorded."""
    monday = week_start(now)
    if recorded(session, monday, line) is not None or wb.provisional(session, line) is None:
        return None
    if not opened(store, line):  # live training reads past dev only after the claim
        return None
    return monday if upcoming(session, store, now, line=line).height else None


def pending(session: Session, store: RawStore, as_of: datetime, line: wb.Line = wb.WOMEN
            ) -> int:  # fmt: skip
    """The line's matches final by as_of (kickoff + LAG) in the last 14 days, unfinished."""

    def keep(m: Any, _: tuple[int | None, int | None]) -> bool:
        k = ct._utc(m.kickoff_time)
        return (as_of - nl.RESULT_LOOKBACK <= k <= as_of - nt.LAG
                and m.status not in nt.FINISHED and m.status not in nl.NO_MATCH)  # fmt: skip

    return frame(session, store, keep, line).height


def training_hash(train: pl.DataFrame) -> str:
    return nl.training_hash(train)


def refit(
    session: Session,
    store: RawStore,
    as_of: datetime,
    git_commit: str = "unknown",
    lockfile_hash: str = "unknown",
    now: datetime | None = None,
    line: wb.Line = wb.WOMEN,
) -> models.ModelRun:
    """The live refit as of `as_of` (stored draws reused), its B_c and experience stored
    beside the draws, recorded in model_run. An existing row is returned unchanged."""
    if as_of > (now or datetime.now(UTC)):
        raise ValueError(f"a refit as of {as_of:%Y-%m-%d %H:%M} is in the future")
    have = recorded(session, as_of, line)
    if have is not None:
        return have
    n = pending(session, store, as_of, line)
    if n:
        what = "women's internationals" if line is wb.WOMEN else "youth internationals"
        raise NotReady(f"{n} {what} before {as_of:%Y-%m-%d} have no result yet")
    mod = line.mod()
    tg = live_targets(session, store, as_of, line)
    train = nt.training(tg, as_of)
    session.commit()  # Neon drops a connection idle in a transaction
    key = refit_key(as_of, line)
    post, diag = nt.cached_fit(store, tg, as_of, nt.FRIENDLY_WEIGHT, key=key, **mod.FORM)
    seen = wb.side_counts(train)
    buf = io.BytesIO()
    np.savez_compressed(buf, base=wb.stack(wb.base(train, line=line), line),
                        sides=np.array(sorted(seen), dtype=np.int64),
                        counts=np.array([seen[s] for s in sorted(seen)],
                                        dtype=np.int64))  # fmt: skip
    store.put(base_key(key), buf.getvalue())
    failures = [c for c in nt.SAMPLER_CHECKS if c in diag["failed"]]
    row = models.ModelRun(
        model_name=mod.model_name(), component=line.live_component,
        status="failed" if failures else "ok", created_at=datetime.now(UTC), as_of=as_of,
        window=WINDOW, git_commit=git_commit, config_hash=config_hash(line),
        lockfile_hash=lockfile_hash, data_snapshot_hash=training_hash(train), seed=nt.SEED,
        trace_path=key,
        manifest={"decision": DECISION[line.name], "n_train": diag["n_train"],
                  "n_teams": diag["n_teams"],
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


def load(store: RawStore, run: models.ModelRun, line: wb.Line = wb.WOMEN
         ) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    """(the refit's draws, {"base": class -> B_c, "seen": side -> matches})."""
    if run.trace_path is None:
        raise ValueError(f"model_run {run.model_run_id} has no stored draws")
    z = np.load(io.BytesIO(store.get(run.trace_path)))
    post = {k: np.asarray(z[k]) for k in z.files}
    b = np.load(io.BytesIO(store.get(base_key(run.trace_path))))
    seen = dict(zip(b["sides"].tolist(), b["counts"].tolist(), strict=True))
    return post, {"base": wb.unstack(np.asarray(b["base"]), line), "seen": seen}


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _file_hash, _git_sha

    ap = argparse.ArgumentParser(prog="adatta.model.women_live")
    ap.add_argument("--line", choices=[x.name for x in wb.LINES], default="women")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit")
    r.add_argument(
        "--as-of", default="", help="a Monday (YYYY-MM-DD); default: this week's, if due"
    )
    args = ap.parse_args()
    line = next(x for x in wb.LINES if x.name == args.line)
    store = make_store(get_settings())
    now = datetime.now(UTC)
    with get_session() as s:
        if args.as_of:
            todo: datetime | None = week_start(nl._parse(args.as_of))
        else:
            todo = due(s, store, now, line)
        s.rollback()
        if todo is None:
            print(f"no {line.label} refit due ({now:%Y-%m-%d %H:%M}): no fixture within "
                  f"{HORIZON.days} days, no recorded weights, or this week's is "
                  "recorded")  # fmt: skip
            return
        try:
            row = refit(s, store, todo, _git_sha(), _file_hash("uv.lock"), line=line)
        except NotReady as exc:
            print(f"not ready: {exc}")
            return
        s.commit()
        m = row.manifest
        print(f"{line.label} refit {todo:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
              f"{m['n_train']} train, {m['n_teams']} sides; {m['seconds']:.0f} s; rhat "
              f"{m['rhat']:.3f}; gate failures "
              f"{', '.join(m['gate_failures']) or 'none'}")  # fmt: skip


if __name__ == "__main__":
    main()
