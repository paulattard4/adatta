"""D115 live: the regulars arm's refits beside the served national model's (register O18,
config/national_regulars_gate.yml).

For every live refit of the served model (`adatta.model.national_live`, component national,
window live) that passed, from the week before the gate's `opens`, the same model with the
missing-regulars term is fitted at the same as-of time on the same training matches, each with
its x from the stored lineups (as on dev). The draws go to R2 under serving/national_regulars/;
a model_run row (component national_regulars, window shadow) records the refit and its gates.
A refit failing a sampler gate (after the national rerun rule), or whose training data differ
from the served refit's, is recorded as failed and never paired.
`adatta.sim.national_regulars_shadow` writes the lineups-known pairs from these rows; nothing
here is served.

`appearances` rebuilds the national competitions' appearances that changed recently from the
stored payloads (no API requests), daily (projected_lineups.yml): the club rebuild covers the
current club season only, and national seasons are labelled by later years too.

    python -m adatta.model.national_regulars_live refit                 # everything due
    python -m adatta.model.national_regulars_live refit --as-of 2027-03-01
    python -m adatta.model.national_regulars_live appearances [--days 35]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.features import regulars as rg
from adatta.model import national as nt
from adatta.model import national_live as nl

GATE = Path("config/national_regulars_gate.yml")
COMPONENT = "national_regulars"
WINDOW = "shadow"
SERVE_PREFIX = "serving/national_regulars"
LEAD = timedelta(days=7)  # a refit serves its own week or the next: the week before `opens`
RECENT = timedelta(days=35)  # appearances rebuilt for competition-seasons played this recently


def model_name() -> str:
    return f"{nt.model_name()}_regulars"


@lru_cache(maxsize=1)
def gate() -> dict[str, Any]:
    return dict(yaml.safe_load(GATE.read_text())["national_regulars_gate"])


def opens() -> datetime:
    return datetime.fromisoformat(gate()["opens"]).replace(tzinfo=UTC)


def config_hash() -> str:
    """The served refit's definition plus the term's."""
    cfg = {"served": nl.config_hash(), "beta_sd": nt.BETA_SD, "history": rg.HISTORY,
           "min_history": rg.MIN_HISTORY, "window_days": rg.WINDOW.days}  # fmt: skip
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def refit_key(as_of: datetime) -> str:
    return f"{SERVE_PREFIX}/{config_hash()[:12]}/{as_of:%Y%m%dT%H%M}.npz"


def recorded(session: Session, as_of: datetime) -> models.ModelRun | None:
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW,
                         MR.config_hash == config_hash(), MR.as_of == as_of,
                         MR.status.in_(("ok", "failed")))
        .order_by(MR.model_run_id.desc())
    ).first()  # fmt: skip


def due(session: Session, now: datetime) -> list[datetime]:
    """As-of times of the served model's passing live refits, from the week before `opens`
    up to now, with no regulars refit recorded yet, oldest first."""
    MR = models.ModelRun
    times = session.scalars(
        select(MR.as_of).where(MR.component == nt.COMPONENT, MR.window == nl.WINDOW,
                               MR.config_hash == nl.config_hash(), MR.status == "ok",
                               MR.as_of >= opens() - LEAD, MR.as_of <= now)
        .order_by(MR.as_of)
    ).all()  # fmt: skip
    return [t for t in dict.fromkeys(nl._utc(t) for t in times if t is not None)
            if recorded(session, t) is None]  # fmt: skip


def targets(session: Session, store: RawStore, as_of: datetime) -> Any:
    """The served refit's training targets with each match's x from the stored lineups."""
    from adatta.model import national_regulars as nr

    tg = nt.live_targets(session, store, as_of, nl.champion(session))
    return nr.with_x(tg, rg.measure(rg.load(session, store, as_of)))


def refit(session: Session, store: RawStore, as_of: datetime, git_commit: str = "unknown",
          lockfile_hash: str = "unknown",
          now: datetime | None = None) -> models.ModelRun:  # fmt: skip
    """The regulars refit as of `as_of` beside the served one (which must be recorded and
    passing), recorded in model_run. An existing row for the same refit is returned."""
    if as_of > (now or datetime.now(UTC)):
        raise ValueError(f"a refit as of {as_of:%Y-%m-%d %H:%M} is in the future")
    have = recorded(session, as_of)
    if have is not None:
        return have
    served = nl.recorded(session, as_of)
    if served is None or served.status != "ok":
        raise SystemExit(f"no passing served refit as of {as_of:%Y-%m-%d %H:%M}: nothing to pair")
    tg = targets(session, store, as_of)
    train = nt.training(tg, as_of)
    data_hash = nl.training_hash(train)
    session.commit()  # end the read transaction before the fit (Neon drops idle ones)
    key = refit_key(as_of)
    post, diag = nt.cached_fit(store, tg, as_of, nt.FRIENDLY_WEIGHT, key=key, beta_sd=nt.BETA_SD)
    failures = [c for c in nt.SAMPLER_CHECKS if c in diag["failed"]]
    if data_hash != served.data_snapshot_hash:
        failures.append("data differ from the served refit")
    beta = np.asarray(post["beta"])
    row = models.ModelRun(
        model_name=model_name(), component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=config_hash(), lockfile_hash=lockfile_hash, data_snapshot_hash=data_hash,
        seed=nt.SEED, trace_path=key,
        manifest={"served_run": served.model_run_id, "n_train": diag["n_train"],
                  "n_x": int(train["has_x"].sum()), "n_teams": diag["n_teams"],
                  "n_months": diag["n_months"], "train_max_kickoff": diag["train_max_kickoff"],
                  "seconds": diag["seconds"], "draws": diag.get("draws"),
                  "rerun": "first_attempt" in diag, "gate_failures": failures,
                  "reported": [f for f in diag["failed"] if f not in failures],
                  "warnings": diag.get("warnings", []), "rhat": diag.get("rhat"),
                  "ess_bulk": diag.get("ess_bulk"), "ess_tail": diag.get("ess_tail"),
                  "divergences": diag.get("divergences"),
                  "beta": [float(beta.mean()), float(beta.std())]},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def recent_groups(session: Session, now: datetime, since: timedelta = RECENT
                  ) -> list[tuple[str, int]]:  # fmt: skip
    """(league, season) of the national training competitions with a finished match in the
    last `since`."""
    from adatta.features import appearances as ap

    M, S, C = models.Match, models.Season, models.Competition
    rows = session.execute(
        select(C.source_ref, S.year, func.count()).select_from(M)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.is_national, C.source_ref.in_(nt.training_comps()),
               M.status.in_(ap.FINISHED), M.kickoff_time >= now - since, M.kickoff_time <= now)
        .group_by(C.source_ref, S.year)
    ).all()  # fmt: skip
    return sorted((str(lg), int(yr)) for lg, yr, _ in rows)


def refresh_appearances(session: Session, store: RawStore, now: datetime,
                        since: timedelta = RECENT) -> dict[str, Any]:  # fmt: skip
    from adatta.features import appearances as ap

    totals: dict[str, Any] = {"groups": 0}
    for lg, yr in recent_groups(session, now, since):
        got = ap.build(session, store, lg, yr, rebuild=True, now=now)
        totals["groups"] += 1
        for k, v in got.items():
            if isinstance(v, int):
                totals[k] = totals.get(k, 0) + v
    return totals


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _file_hash, _git_sha

    ap_ = argparse.ArgumentParser(prog="adatta.model.national_regulars_live")
    sub = ap_.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit")
    r.add_argument("--as-of", default="", help="a served refit's as-of (UTC); default: all due")
    a = sub.add_parser("appearances")
    a.add_argument("--days", type=int, default=RECENT.days)
    args = ap_.parse_args()
    store = make_store(get_settings())
    now = datetime.now(UTC)
    with get_session() as s:
        if args.cmd == "appearances":
            out = refresh_appearances(s, store, now, timedelta(days=args.days))
            s.commit()
            print("national appearances: " + ", ".join(f"{k} {v}" for k, v in out.items()))
            return
        todo = [nl._parse(args.as_of)] if args.as_of else due(s, now)
        s.rollback()
        if not todo:
            print(f"no regulars refit due ({now:%Y-%m-%d %H:%M})")
            return
        for as_of in todo:
            row = refit(s, store, as_of, _git_sha(), _file_hash("uv.lock"))
            s.commit()
            m = row.manifest
            print(f"regulars refit {as_of:%Y-%m-%d %H:%M}: model_run {row.model_run_id} "
                  f"{row.status} (served {m['served_run']}); {m['n_train']} train, "
                  f"{m['n_x']} with an x; {m['seconds']:.0f} s; rhat {m['rhat']:.3f}, "
                  f"divergences {m['divergences']:.0f}; beta {m['beta'][0]:+.3f} (sd "
                  f"{m['beta'][1]:.3f}); gate failures "
                  f"{', '.join(m['gate_failures']) or 'none'}")  # fmt: skip


if __name__ == "__main__":
    main()
