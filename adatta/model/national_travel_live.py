"""D126 live: the travel arm's refits beside the served national model's (register O29,
config/national_travel_gate.yml).

For every live refit of the served model (`adatta.model.national_live`, component national,
window live) that passed, from the week before the gate's `opens`, the same model with the
travel term is fitted at the same as-of time on the same training matches. The draws go to R2
under serving/national_travel/; a model_run row (component national_travel, window shadow)
records the refit and its gates. A refit failing a sampler gate (after the national rerun
rule), or whose training data differ from the served refit's, is recorded as failed and never
paired. `adatta.sim.national_travel_shadow` writes the T-24h pairs from these rows; nothing
here is served.

    python -m adatta.model.national_travel_live refit                 # everything due
    python -m adatta.model.national_travel_live refit --as-of 2027-01-04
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
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.features import national_grounds as ng
from adatta.features import national_travel as tv
from adatta.model import national as nt
from adatta.model import national_live as nl

GATE = Path("config/national_travel_gate.yml")
COMPONENT = "national_travel"
WINDOW = "shadow"
SERVE_PREFIX = "serving/national_travel"
LEAD = timedelta(days=7)  # a refit serves its own week or the next: the week before `opens`


def model_name() -> str:
    return f"{nt.model_name()}_travel"


@lru_cache(maxsize=1)
def gate() -> dict[str, Any]:
    return dict(yaml.safe_load(GATE.read_text())["national_travel_gate"])


def opens() -> datetime:
    return datetime.fromisoformat(gate()["opens"]).replace(tzinfo=UTC)


def config_hash() -> str:
    """The served refit's definition plus the term's."""
    cfg = {"served": nl.config_hash(), "tau_sd": nt.TAU_SD, "placed": list(tv.PLACED),
           "unit_km": tv.UNIT_KM, "lag_hours": tv.LAG.total_seconds() / 3600}  # fmt: skip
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
    up to now, with no travel refit recorded yet, oldest first."""
    MR = models.ModelRun
    times = session.scalars(
        select(MR.as_of).where(MR.component == nt.COMPONENT, MR.window == nl.WINDOW,
                               MR.config_hash == nl.config_hash(), MR.status == "ok",
                               MR.as_of >= opens() - LEAD, MR.as_of <= now)
        .order_by(MR.as_of)
    ).all()  # fmt: skip
    out = []
    for t in dict.fromkeys(nl._utc(t) for t in times if t is not None):
        if recorded(session, t) is None:
            out.append(t)
    return out


def refit(session: Session, store: RawStore, as_of: datetime, git_commit: str = "unknown",
          lockfile_hash: str = "unknown",
          now: datetime | None = None) -> models.ModelRun:  # fmt: skip
    """The travel refit as of `as_of` beside the served one (which must be recorded and
    passing), recorded in model_run. An existing row for the same refit is returned."""
    # as UTC: a time read back from the database carries the session's zone (GMT), which
    # Polars won't compare with the UTC kickoffs
    as_of = nl._utc(as_of).astimezone(UTC)
    if as_of > (now or datetime.now(UTC)):
        raise ValueError(f"a refit as of {as_of:%Y-%m-%d %H:%M} is in the future")
    have = recorded(session, as_of)
    if have is not None:
        return have
    served = nl.recorded(session, as_of)
    if served is None or served.status != "ok":
        raise SystemExit(f"no passing served refit as of {as_of:%Y-%m-%d %H:%M}: nothing to pair")
    champ = nl.champion(session)
    tg = nt.live_targets(session, store, as_of, champ)
    where = tv.match_grounds(session, tg["match_id"].to_list())
    tg = tv.with_travel(tg, where)
    train = nt.training(tg, as_of)
    data_hash = nl.training_hash(train)
    session.commit()  # end the read transaction before the fit (Neon drops idle ones)
    key = refit_key(as_of)
    post, diag = nt.cached_fit(store, tg, as_of, nt.FRIENDLY_WEIGHT, key=key, tau_sd=nt.TAU_SD)
    failures = [c for c in nt.SAMPLER_CHECKS if c in diag["failed"]]
    if data_hash != served.data_snapshot_hash:
        failures.append("data differ from the served refit")
    tau = np.asarray(post["tau"])
    row = models.ModelRun(
        model_name=model_name(), component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=config_hash(), lockfile_hash=lockfile_hash, data_snapshot_hash=data_hash,
        seed=nt.SEED, trace_path=key,
        manifest={"served_run": served.model_run_id, "n_train": diag["n_train"],
                  "n_trips": int(train["has_trip"].sum()), "n_teams": diag["n_teams"],
                  "n_months": diag["n_months"], "train_max_kickoff": diag["train_max_kickoff"],
                  "seconds": diag["seconds"], "draws": diag.get("draws"),
                  "rerun": "first_attempt" in diag, "gate_failures": failures,
                  "reported": [f for f in diag["failed"] if f not in failures],
                  "warnings": diag.get("warnings", []), "rhat": diag.get("rhat"),
                  "ess_bulk": diag.get("ess_bulk"), "ess_tail": diag.get("ess_tail"),
                  "divergences": diag.get("divergences"),
                  "tau": [float(tau.mean()), float(tau.std())],
                  "grounds_hash": hashlib.sha256(ng.FILE.read_bytes()).hexdigest()},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _file_hash, _git_sha

    ap = argparse.ArgumentParser(prog="adatta.model.national_travel_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit")
    r.add_argument("--as-of", default="", help="a served refit's as-of (UTC); default: all due")
    args = ap.parse_args()
    store = make_store(get_settings())
    now = datetime.now(UTC)
    with get_session() as s:
        todo = [nl._parse(args.as_of)] if args.as_of else due(s, now)
        s.rollback()
        if not todo:
            print(f"no travel refit due ({now:%Y-%m-%d %H:%M})")
            return
        for as_of in todo:
            row = refit(s, store, as_of, _git_sha(), _file_hash("uv.lock"))
            s.commit()
            m = row.manifest
            print(f"travel refit {as_of:%Y-%m-%d %H:%M}: model_run {row.model_run_id} "
                  f"{row.status} (served {m['served_run']}); {m['n_train']} train, "
                  f"{m['n_trips']} with trips; {m['seconds']:.0f} s; rhat {m['rhat']:.3f}, "
                  f"divergences {m['divergences']:.0f}; tau {m['tau'][0]:+.4f} (sd "
                  f"{m['tau'][1]:.4f}); gate failures "
                  f"{', '.join(m['gate_failures']) or 'none'}")  # fmt: skip


if __name__ == "__main__":
    main()
