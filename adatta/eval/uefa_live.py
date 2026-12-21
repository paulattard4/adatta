"""O4's judge: C1 v3 on live UEFA matches between two bundles' clubs, by look
(`config/uefa_live_gate.yml`: D62, amended by D111, D112, D134 and D135).

The walk-forward the UEFA holdout used, on the live seasons: 28-day refits from the Monday of the
first live match (the trial's grid, `continental_live.grid_time`), each trained on every match
between two bundles' clubs final by then, with the sides' strengths as of each match's Monday.
C1 v3 against B_own and B_elo, checks 1-4 at the look's interval.

Every command that touches a live result refuses before the look opens, once the window has
passed, and once every look has been read (`eval.looks`). `plan` reads no result.

    python -m adatta.eval.uefa_live plan                              # counts; any time
    python -m adatta.eval.uefa_live sides --bundle B --run RUN
    python -m adatta.eval.uefa_live fit --part i/n --run RUN          # needs the model group
    python -m adatta.eval.uefa_live judge --parts n --run RUN         # reads the look, once
The repo is public: logs carry metrics, never data; match rows go to R2.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import calibration as cal
from adatta.eval import harness
from adatta.eval import looks as lk
from adatta.model import continental as ct
from adatta.model import continental_live as cl
from adatta.model import continental_v3 as v3

Arr = NDArray[np.float64]
PREFIX = "continental/live"
MARKER = f"{PREFIX}/read"
OUTCOMES = ("home", "draw", "away")
MODELS = ("c1", "own", "elo")
FIVE = set(ct.BUNDLE_ORDER[:5])


@dataclass(frozen=True)
class Window:
    look: lk.Look
    seasons: tuple[int, ...]
    gate: dict[str, Any]

    @property
    def cutoff(self) -> datetime:
        return self.look.final_by or datetime(self.seasons[-1] + 1, 7, 1, tzinfo=UTC)


def windows() -> list[Window]:
    g = ct.load_live_gate()
    return [Window(x, tuple(raw["seasons"]), g)
            for x, raw in zip(lk.load_looks(g), g["looks"], strict=True)]  # fmt: skip


def due(store: RawStore, now: datetime) -> Window:
    """The window of the look to read now; refuses otherwise."""
    ws = windows()
    look = lk.due([w.look for w in ws], store, MARKER, now)
    return next(w for w in ws if w.look.name == look.name)


# ---------------------------------------------------------------------------- the matches


def unfinished(session: Session, w: Window) -> int:
    """UEFA matches of the window that should be final but have no result."""
    M, S, C = models.Match, models.Season, models.Competition
    return len(session.execute(
        select(M.match_id).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_(list(ct.COMPS)), C.is_national.is_(False),
               S.year.in_(w.seasons), M.kickoff_time < w.cutoff,
               M.status.not_in(cl.DONE | cl.NO_MATCH))
    ).all())  # fmt: skip


def live(tg: pl.DataFrame, w: Window) -> pl.DataFrame:
    """The look's matches: the window's seasons, kicking off by its `final_by`."""
    return tg.filter(pl.col("season").is_in(list(w.seasons)) & (pl.col("kickoff") < w.cutoff))


def sides_of(tg: pl.DataFrame, bundle: str) -> pl.DataFrame:
    """One bundle's sides of the matches, a row each, as `continental_live.rated` reads them."""
    long = pl.concat([
        tg.select("match_id", "monday", team=s, league=f"league_{s}", side=pl.lit(s),
                  bundle=f"bundle_{s}") for s in ("home", "away")
    ])  # fmt: skip
    return long.filter(pl.col("bundle") == bundle).sort("monday", "match_id")


def with_sides(tg: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Matches whose two sides both come from passing refits, with their draws (D62)."""
    return ct.join_sides(tg, rows).filter(pl.col("refit_ok_home") & pl.col("refit_ok_away"))


# ------------------------------------------------------------------------------ the refits


def grid(tg: pl.DataFrame, targets: pl.DataFrame) -> list[tuple[datetime, pl.DataFrame]]:
    """(refit time, its targets): every 28 days from the Monday of the first live match."""
    first = tg.filter(pl.col("season") >= cl.FIRST_SEASON)["monday"].min()
    times = harness.as_of_times(first, targets["monday"].max(), ct.REFIT_DAYS)  # type: ignore[arg-type]
    out = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else datetime.max.replace(tzinfo=UTC)
        mine = targets.filter((pl.col("monday") >= t) & (pl.col("monday") < nxt))
        if mine.height:
            out.append((t, mine))
    return out


def run_refits(tg: pl.DataFrame, table: pl.DataFrame, refits: list[tuple[datetime, pl.DataFrame]],
               elo: dict[int, float]) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """C1 v3, B_own and B_elo at each refit, as `continental.run_fit` has them. `table` holds
    the training sides' means."""
    rows, diags = [], []
    for t, mine in refits:
        train = cl.training(tg, table, t)
        assert (train["kickoff"] + ct.LAG <= t).all() and (mine["kickoff"] >= t).all()
        post, d = v3.fit(train, True, rho_u=True)
        post_0, d0 = ct.fit_redo(train, False)
        there = v3.shifted(post, mine)
        x = np.array([elo[m] for m in train["match_id"]]) / 100
        y = ct.outcome(train["hg"].to_numpy(), train["ag"].to_numpy())
        p = {"c1": ct.predict(post, there), "own": ct.predict(post_0, mine),
             "elo": ct.logit_probs(np.array([elo[m] for m in mine["match_id"]]) / 100,
                                   *ct.ordered_logit(x, y))}  # fmt: skip
        rows.append(mine.select("match_id", "comp", "season", "kickoff", "hg", "ag", "neutral",
                                "swapped", "bundle_home", "bundle_away", "phase").with_columns(
            refit=pl.lit(t), c1_tail=pl.Series(ct.tails(post, there)),
            **{f"{m}_{o}": pl.Series(v[:, k]) for m, v in p.items()
               for k, o in enumerate(OUTCOMES)}))  # fmt: skip
        diags.append({"as_of": t.isoformat(), "targets": mine.height, "c1": d, "own": d0})
        print(f"refit {t:%Y-%m-%d}: {train.height} train, {mine.height} targets; gates "
              f"{'pass' if d['gates_ok'] and d0['gates_ok'] else 'FAIL'}", flush=True)  # fmt: skip
    return (pl.concat(rows) if rows else pl.DataFrame()), diags


# ----------------------------------------------------------------------------- the verdict


def compared(a: Arr, b: Arr, z: float) -> dict[str, float]:
    """a minus b by match, relative to b's mean, with the interval at critical value `z`."""
    d, base = a - b, float(b.mean())
    half = z * float(d.std(ddof=1)) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    m = float(d.mean())
    return {"n": len(d), "rel": m / base, "lo": (m - half) / base, "hi": (m + half) / base}


def verdict(s: pl.DataFrame, gate: dict[str, Any], z: float) -> dict[str, Any]:
    """Checks 1-4 of `config/uefa_live_gate.yml` on the look's matches, and what it reports."""
    y = ct.outcome(s["hg"].to_numpy(), s["ag"].to_numpy())
    p = {m: s.select(*[f"{m}_{o}" for o in OUTCOMES]).to_numpy() for m in MODELS}
    ll = {m: ct.log_loss(v, y) for m, v in p.items()}
    rp = {m: ct.rps(v, y) for m, v in p.items()}
    head = {b: {"log_loss": compared(ll["c1"], ll[b], z), "rps": compared(rp["c1"], rp[b], z)}
            for b in ("own", "elo")}  # fmt: skip

    def part(sel: Any) -> dict[str, Any]:
        i = np.asarray(sel)
        return {b: compared(ll["c1"][i], ll[b][i], lk.Z95) for b in ("own", "elo")}

    comps = {c: part(s["comp"] == c) for c in sorted(set(s["comp"].to_list()))}
    worse = [f"{c} vs {b}" for c, v in comps.items() for b, x in v.items()
             if lk.segment_fails(x["rel"], x["lo"], gate["max_competition_rel_worse"])]  # fmt: skip
    c85 = cal.check_1x2(p["c1"], p["elo"], y)  # D85 as registered (D135, before D144's scope)
    five = s["bundle_home"].is_in(FIVE) & s["bundle_away"].is_in(FIVE)
    split = {k: part(v) for k, v in (("five only", five), ("a C2 side", ~five)) if v.any()}
    checks = {
        "1 beats B_own": all(x["hi"] < 0 for x in head["own"].values()),
        "2 beats B_elo": all(x["hi"] < 0 for x in head["elo"].values()),
        "3 no competition credibly worse": not worse,
        "4 calibration (D85)": all(c.passed for c in c85.values()),
    }
    if [int(k[0]) for k in checks] != gate["checks"]:
        raise ValueError(f"the gate asks for checks {gate['checks']}")
    return {"n": len(y), "interval": lk.interval_of(z), "checks": checks,
            "passed": all(checks.values()), "headline": head, "competitions": comps,
            "worse": worse, "calibration": {k: cal.line(c) for k, c in c85.items()},
            "ece (reported)": ct.calibration(p["c1"], y, gate["ece_sims"]), "split": split,
            "max_tail": float(s["c1_tail"].max()),  # type: ignore[arg-type]
            "neutral": int(s["neutral"].sum()), "swapped": int(s["swapped"].sum())}  # fmt: skip


def inference(diags: Sequence[dict[str, Any]]) -> list[str]:
    """Reported: refits failing their gates after the redos, and D135's divergence allowance."""
    out = []
    for d in diags:
        for name in ("c1", "own"):
            x = d[name]
            if not x["gates_ok"]:
                ok = lk.divergences_ok(x["div_per_chain"], x["transitions"])
                out.append(f"{d['as_of'][:10]} {name}: R-hat {x['rhat']:.3f}, divergences "
                           f"{sum(x['div_per_chain'])} ({'within' if ok else 'over'} D135's "
                           "allowance)")  # fmt: skip
    return out


def lines(v: dict[str, Any], look: str, diags: Sequence[dict[str, Any]]) -> list[str]:
    def one(x: dict[str, float]) -> str:
        return f"{x['rel']:+.2%} [{x['lo']:+.2%}, {x['hi']:+.2%}]"

    out = [f"# O4, C1 v3 on UEFA matches, {look}: {'PASS' if v['passed'] else 'FAIL'}", "",
           f"{v['n']} matches, {len(diags)} refits, intervals at {v['interval']:.2%}."]  # fmt: skip
    out += [f"- {'pass' if ok else 'FAIL'}: {k}" for k, ok in v["checks"].items()]
    for b, x in v["headline"].items():
        out.append(f"- vs {b}: log loss {one(x['log_loss'])}, RPS {one(x['rps'])}")
    for name, group in (("competition", v["competitions"]), ("split, reported", v["split"])):
        out += [f"- {name} {k} (n {x['own']['n']}): vs own {one(x['own'])}, vs elo {one(x['elo'])}"
                for k, x in group.items()]  # fmt: skip
    out += [f"- calibration {k}: {x}" for k, x in v["calibration"].items()]
    out.append(f"- reported: largest tail {v['max_tail']:.1e}; {v['neutral']} neutral, "
               f"{v['swapped']} swapped venues")  # fmt: skip
    rho = [d["c1"]["rho_u"] for d in diags]
    out.append("- rho_U, first to last refit: " + "; ".join(
        f"{ph} {rho[0][ph]:+.3f} to {rho[-1][ph]:+.3f}" for ph in ct.PHASES))  # fmt: skip
    return out + [
        f"- inference (reported): {x}" for x in inference(diags) or ["every refit passes"]
    ]


# ------------------------------------------------------------------------------------- CLI


def _put(store: RawStore, key: str, df: pl.DataFrame) -> None:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    store.put(key, buf.getvalue())


def _get(store: RawStore, key: str) -> pl.DataFrame:
    raw = try_get(store, key)
    if raw is None:
        raise SystemExit(f"missing part {key}; nothing read")
    return pl.read_parquet(io.BytesIO(raw))


def _new_sides(store: RawStore, run: str) -> pl.DataFrame:
    parts = [_get(store, f"{PREFIX}/{run}/sides/{b}.parquet") for b in ct.BUNDLE_ORDER]
    return pl.concat([p for p in parts if p.height], how="diagonal_relaxed")


def plan(session: Session, store: RawStore, now: datetime) -> None:
    """Counts for every look so far, from fixtures and stored sides. No score is compared."""
    tg = cl.training_targets(session, store, now).drop("hg", "ag")
    table = cl.load_sides(store, tg)
    ok = table.filter(pl.col("gates_ok"))
    for w in windows():
        t = live(tg, w)
        both = t.filter(
            pl.all_horizontal(
                pl.col("match_id").is_in(ok.filter(pl.col("side") == s)["match_id"].implode())
                for s in ("home", "away")
            )
        )
        n = len(grid(tg, t)) if t.height else 0
        by = dict(sorted(t.group_by("comp").len().iter_rows()))
        print(f"{w.look.name}: opens after {w.look.opens_after:%Y-%m-%d}, {t.height} matches "
              f"so far {by}, {both.height} with both sides already rated, {n} refits, "
              f"{unfinished(session, w)} without a result yet")  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    ap = argparse.ArgumentParser(prog="python -m adatta.eval.uefa_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="counts by look; reads no result")
    a = sub.add_parser("sides", help="one bundle's sides of the look's matches, with draws")
    a.add_argument("--bundle", required=True, choices=ct.BUNDLE_ORDER)
    f = sub.add_parser("fit", help="every n-th refit from the i-th")
    f.add_argument("--part", required=True, metavar="i/n")
    j = sub.add_parser("judge", help="the look's verdict, read once")
    j.add_argument("--parts", type=int, required=True)
    for p in (a, f, j):
        p.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    store, now = make_store(get_settings()), datetime.now(UTC)
    with get_session() as s:
        if args.cmd == "plan":
            plan(s, store, now)
            s.rollback()
            return
        w = due(store, now)  # before any live result is read
        n = unfinished(s, w)
        if n:
            raise SystemExit(f"{n} matches of {w.look.name} have no result yet; nothing read")
        every = cl.training_targets(s, store, now)
        tg = every.filter(pl.col("kickoff") < w.cutoff)
        root = f"{PREFIX}/{args.run}"
        if args.cmd == "sides":
            todo = sides_of(live(tg, w), args.bundle)
            rows = cl.rated(s, store, todo) if todo.height else pl.DataFrame()
            s.rollback()
            _put(store, f"{root}/sides/{args.bundle}.parquet", rows)
            print(f"{args.bundle}: {rows.height} of {todo.height} sides")
            return
        fresh = _new_sides(store, args.run)
        targets = with_sides(live(tg, w), fresh)
        # a side the live fits already rated keeps its row: the refits train as the trial's did
        table = cl.merge(cl.slim(fresh), cl.load_sides(store, tg))
        refits = grid(tg, targets)
        hist = ct.elo_history(s, ct.bundles(), cl.opened_key(store), also=w.seasons)
        s.rollback()
    neutral = set(tg.filter(pl.col("neutral"))["match_id"].to_list())
    elo = ct.elo_at(hist, [(r["match_id"], r["monday"], r["home"], r["away"])
                           for r in tg.iter_rows(named=True)], neutral)  # fmt: skip
    if args.cmd == "fit":
        i, n = (int(x) for x in args.part.split("/"))
        rows, diags = run_refits(tg, table, refits[i::n], elo)
        _put(store, f"{root}/{i}of{n}.parquet", rows)
        store.put(f"{root}/{i}of{n}.json", json.dumps(diags, default=float).encode())
        return
    parts, diags = [], []
    for i in range(args.parts):
        parts.append(_get(store, f"{root}/{i}of{args.parts}.parquet"))
        diags += json.loads(store.get(f"{root}/{i}of{args.parts}.json"))
    scored = pl.concat([p for p in parts if p.height]).sort("kickoff", "match_id")
    diags.sort(key=lambda d: d["as_of"])
    if sorted(scored["match_id"].to_list()) != sorted(targets["match_id"].to_list()):
        raise SystemExit("the parts do not cover the look's matches; nothing read")
    leak = ct.leakage(tg, hist, elo, neutral, w.seasons)
    if not leak["ok"]:
        raise SystemExit(f"leakage: {leak['changed']} of {leak['n']} changed; nothing read")
    v = verdict(scored, w.gate, w.look.z)
    left = live(tg, w).height - targets.height
    out = {**v, "look": w.look.name, "run": args.run, "left_out": left, "leakage": leak,
           "code": _git_sha(), "seed": ct.SEED, "diags": diags}  # fmt: skip
    store.put(f"{root}/verdict.json", json.dumps(out, default=str).encode())
    lk.record(store, MARKER, w.look, v["passed"], now)
    print("\n".join(lines(v, w.look.name, diags)))
    print(ct.draw_lines(scored) + f"- {left} matches left out (a side's refit failed its gates); "
          f"leakage 0 of {leak['n']}")  # fmt: skip


if __name__ == "__main__":
    main()
