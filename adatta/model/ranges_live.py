"""D157 served (owner, 2026-12-25: "Show the ranges"): the drift ranges beside the home, draw and
away numbers of the leagues D157's dev check showed (docs/PHASE1B_TASKS.md section 11, "Ranges,
a second form"), labelled "checked on past seasons, live check July 2027".

Each week, after the families' refits, `refit` stores for every served refit of those leagues
what its ranges need and serving cannot rebuild cheaply: the curvature draws (the sandwich at the
refit's own training rows, `ranges_drift.noise`) and each side's lag. Serving then adds the drift
walk (its own seeded stream, the same as the dev check's) and writes the 5% to 95% range beside
each 1X2 number. Every probability stays exactly the served one; a number outside its range
widens it. Other markets stay single numbers; Bets and Edge read the numbers alone.

No range where the check had none: a league D157 did not show, a group that failed, a blended
league (D158 part 2), a side below the warm-up count, or a refit whose training rows cannot be
rebuilt (the same sides, match count and matches per side). The live read (O52) refits on its
own, so nothing served here feeds it. Odds are never read (principle 1).
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.model import c2_live, laplace, ranges
from adatta.model import dixon_coles as dc
from adatta.model import ranges_drift as rd

Arr = NDArray[np.float64]
PREFIX = "ranges_drift/live"
DEV = "ranges_drift/dev.json"
LABEL = "checked on past seasons, live check July 2027"
KIND = "drift"  # market_projection.interval_kind of these ranges
KEY = "ranges"  # projection_run.component_versions[bundle][KEY]


def key(model_run_id: int) -> str:
    return f"{PREFIX}/{model_run_id}.npz"


def verdict(store: RawStore) -> dict[str, Any] | None:
    """D157's stored dev verdict, if it passed; None otherwise (nothing is shown)."""
    raw = try_get(store, DEV)
    if raw is None:
        return None
    v: dict[str, Any] = json.loads(raw)
    return v if v.get("pass") else None


@dataclass(frozen=True)
class Stored:
    """One refit's stored draws: `xs` (draws, parameters), `lag` per side (fit.team_ids order)."""

    xs: Arr
    lag: Arr
    tau: float
    warmup: int
    leagues: tuple[int, ...]  # the bundle's leagues D157 showed: only these get a range
    # each of the refit's sides -> its index among the sides it was trained on; empty when the
    # two are the same. Youth refits add renamed sides as copies (`youth_live.with_aliases`):
    # the draws and drift walk are on the trained sides, as the dev check's, and a copy takes
    # its side's.
    src: tuple[int, ...] = ()

    def encode(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, xs=self.xs, lag=self.lag,
                            meta=np.array([self.tau, float(self.warmup)]),
                            leagues=np.array(self.leagues, dtype=np.int64),
                            src=np.array(self.src, dtype=np.int64))  # fmt: skip
        return buf.getvalue()

    @staticmethod
    def decode(raw: bytes) -> Stored:
        z = np.load(io.BytesIO(raw))
        meta = z["meta"]
        src = tuple(int(x) for x in z["src"]) if "src" in z.files else ()
        return Stored(z["xs"], z["lag"], float(meta[0]), int(meta[1]),
                      tuple(int(x) for x in z["leagues"]), src)  # fmt: skip

    def spread(self, fit: c2_live.Fit) -> rd.DriftSpread:
        """The draws with their drift walk, seeded as the dev check's (`ranges_drift.rng_for`)."""
        path = rd.walk(self.lag, self.tau, self.xs.shape[0], rd.rng_for(fit.bundle, fit.as_of))
        if not self.src:
            return rd.DriftSpread(ranges.Spread(fit, self.xs), path)
        ix = np.asarray(self.src, dtype=np.int64)
        lay = dc._layout(len(self.lag), len(fit.leagues))
        att, dfn = lay["attack"], lay["defence"]
        xs = np.concatenate([self.xs[:, : att.start], self.xs[:, att][:, ix],
                             self.xs[:, dfn][:, ix], self.xs[:, dfn.stop :]], axis=1)  # fmt: skip
        return rd.DriftSpread(ranges.Spread(fit, xs), path[..., ix])


def own_sides(fit: c2_live.Fit, n: int) -> tuple[c2_live.Fit, tuple[int, ...]] | None:
    """`fit` on the `n` sides it was trained on, and each of its sides' index among them
    (empty when it has no others): the sides past `n` must be exact copies of one of them, as
    `youth_live.with_aliases` adds. None when a side past `n` matches none, or several."""
    k = len(fit.team_ids)
    if k == n:
        return fit, ()
    if k < n:
        return None
    p, src = fit.params, list(range(n))
    for i in range(n, k):
        hit = np.flatnonzero((p.attack[:n] == p.attack[i]) & (p.defence[:n] == p.defence[i])
                             & (fit.counts[:n] == fit.counts[i]))  # fmt: skip
        if len(hit) != 1:
            return None
        src.append(int(hit[0]))
    own = replace(fit, team_ids=fit.team_ids[:n], counts=fit.counts[:n],
                  params=replace(p, attack=p.attack[:n], defence=p.defence[:n]))  # fmt: skip
    return own, tuple(src)


def shown_leagues(session: Session, v: dict[str, Any]) -> dict[int, tuple[str, str, str]]:
    """League -> (family, group, bundle) for the leagues D157 showed, its failed groups left out."""
    from adatta.eval import ranges_drift as rdv

    gate = rdv.load_gate()
    shown, failed = set(v["shown"]), set(v.get("failed_groups", []))
    return {it.league: (it.family, it.group, it.bundle) for it in rdv.leagues(session, gate)
            if it.league in shown and it.group not in failed}  # fmt: skip


def same_rows(fit: c2_live.Fit, d: Any) -> bool:
    """Whether `laplace.training`'s rows are the refit's own: the same sides, match count and
    matches per side. Order-free: the families' loaders and the dev check's give the rows in
    different orders, so `fit.training_hash` cannot be compared."""
    if d.n_teams != len(fit.team_ids) or len(d.home) != fit.n_train:
        return False
    counts = np.bincount(np.concatenate([d.home, d.away]), minlength=d.n_teams)
    return bool(np.array_equal(counts, fit.counts))


@dataclass
class Report:
    stored: int = 0
    already: int = 0
    skipped: dict[str, str] = field(default_factory=dict)  # bundle -> why no range


def build(session: Session, store: RawStore, now: datetime) -> Report:
    """Store the draws of every served refit of D157's shown leagues that has none yet."""
    from adatta.eval import ranges_drift as rdv
    from adatta.sim import c2_serve

    report = Report()
    v = verdict(store)
    if v is None:
        report.skipped["*"] = "D157 has no passing dev verdict"
        return report
    gate, taus = rdv.load_gate(), {k: float(x) for k, x in v["taus"].items()}
    groups: dict[tuple[str, str], set[str]] = {}
    members: dict[tuple[str, str], list[int]] = {}
    for lg, (fam_name, group, bundle) in sorted(shown_leagues(session, v).items()):
        groups.setdefault((fam_name, bundle), set()).add(rdv.sex(group, gate))
        members.setdefault((fam_name, bundle), []).append(lg)
    fams = {f.name: f for f in c2_serve.families()}
    latest = {name: c2_serve.latest(session, now, f)[0] for name, f in fams.items()}
    # the reads are done: end the transaction before the fits (each load opens its own), or
    # the idle connection is closed mid-run (serve run of 2026-12-28 failed so at 01:27)
    for runs in latest.values():
        for r in runs.values():
            if r in session:
                session.expunge(r)
    session.rollback()
    for (fam_name, bundle), sexes in sorted(groups.items()):
        run = latest[fam_name].get(bundle)
        if run is None:
            report.skipped[bundle] = "no passing refit"
            continue
        if try_get(store, key(run.model_run_id)) is not None:
            report.already += 1
            continue
        if len(sexes) != 1:
            report.skipped[bundle] = "men's and women's leagues in one bundle"
            continue
        fit = c2_live.load(store, run)
        sc = rdv.scope(fam_name, bundle)
        d = laplace.training(sc.load(), sc.leagues, sc.cfg, fit.as_of)
        own = own_sides(fit, d.n_teams)
        if own is None or not same_rows(own[0], d):
            report.skipped[bundle] = "training rows differ from the refit's"
            continue
        fit, src = own
        held = [i for i, lg in enumerate(sc.leagues) if lg in getattr(sc.conf, "no_home", ())]
        xs = rd.noise(laplace.pack(fit.params), d, laplace.rng_for(bundle, fit.as_of),
                      int(gate["draws"]), held)  # fmt: skip
        if xs is None:
            report.skipped[bundle] = "Hessian not positive definite"
            continue
        stored = Stored(
            xs,
            rd.lags(d, rdv.half_life(sc.cfg)),
            taus[next(iter(sexes))],
            int(sc.cfg.min_warmup_matches),
            tuple(members[(fam_name, bundle)]),
            src,
        )
        store.put(key(run.model_run_id), stored.encode())
        report.stored += 1
    return report


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def interval(stored: Stored, spread: rd.DriftSpread, fit: c2_live.Fit, home: int, away: int,
             league: int, kickoff: datetime, point: Sequence[float],
             max_goals: int) -> tuple[Arr, Arr] | None:  # fmt: skip
    """(lo, hi) of home, draw and away for one fixture, or None for a side below the warm-up."""
    if min(fit.n_prior(home), fit.n_prior(away)) < stored.warmup:
        return None
    week = rd.week_of(_utc(fit.as_of), _utc(kickoff))
    return spread.interval(home, away, league, week, np.asarray(point, dtype=np.float64),
                           max_goals)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.ranges_live")
    ap.add_argument("cmd", choices=("refit",))
    ap.add_argument("--as-of", help="UTC date or time; default now")
    args = ap.parse_args(argv)

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    now = (datetime.fromisoformat(args.as_of).replace(tzinfo=UTC) if args.as_of
           else datetime.now(UTC))  # fmt: skip
    store = make_store(get_settings())
    with get_session() as s:
        r = build(s, store, now)
        s.rollback()  # reads only; the draws go to the store
    print(f"D157 ranges: {r.stored} refits stored, {r.already} already")
    for b, why in sorted(r.skipped.items()):
        print(f"  no range: {b}: {why}")


if __name__ == "__main__":
    main()
