"""O5's judge: P(advance) on live domestic cup ties, by look (`config/cups_live_gate.yml`:
D63, amended by D135).

B3 unstretched, by the walk-forward path the cup holdout used: each tie's 90' forecast from the
production refit of its Monday (`cup_backtest.score_season`), the competition's rule, extra time
at kappa 1 and a coin-flip shoot-out (`knockout.b3`), against "90' model, level = coin flip".
Two-legged ties are judged before leg 2; before leg 1 is reported.

Every command that touches a live result refuses before the look opens, once the window has
passed, and once every look has been read (`eval.looks`). `plan` compares nothing.

    python -m adatta.eval.cups_live plan                       # counts; any time
    python -m adatta.eval.cups_live score --bundle B --run RUN # needs the model group
    python -m adatta.eval.cups_live judge --run RUN            # reads the look, once
The repo is public: logs carry metrics, never data; match rows go to R2.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import calibration as cal
from adatta.eval import cup_terms, harness
from adatta.eval import knockout as ek
from adatta.eval import looks as lk
from adatta.features import cup_ties, knockout
from adatta.model import cup_backtest as cb

Arr = NDArray[np.float64]
GATE_FILE = "config/cups_live_gate.yml"
PREFIX = "cups/live"
MARKER = f"{PREFIX}/read"
DEV_RUN = "43903439721"  # A1's dev run; its ties start the stretch walk (reported only)
DONE = {"FT", "AET", "PEN"}
NO_MATCH = {"PST", "CANC", "ABD", "AWD", "WO"}


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    """The registered gate; refused unless it describes this code."""
    g: dict[str, Any] = yaml.safe_load(Path(path).read_text())["cups_live_gate"]
    want = {"model": "b3_unstretched", "stretch": False, "checks": [1, 2, 3], "calibration": "d85",
            "segment_rule": "credible", "cups": list(ek.CUPS)}  # fmt: skip
    if {k: g[k] for k in want} != want or len(g["seasons"]) != 1:
        raise ValueError(f"{path} does not match this judge")
    return g


def cutoff(look: lk.Look, gate: dict[str, Any]) -> datetime:
    return look.final_by or datetime(gate["seasons"][0] + 1, 7, 1, tzinfo=UTC)


def unfinished(session: Session, season: int, before: datetime) -> int:
    """Cup matches of the window that should be final but have no result."""
    M, S, C = models.Match, models.Season, models.Competition
    return len(session.execute(
        select(M.match_id).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_([str(c) for c in ek.CUPS]), S.year == season,
               M.kickoff_time < before, M.status.not_in(DONE | NO_MATCH))
    ).all())  # fmt: skip


def decided(d: ek.Data, before: datetime) -> ek.Data:
    """The ties whose last match kicked off before the look's cutoff."""
    return ek.Data([t for t in d.ties if t.last_kickoff < before], d.later, d.roles, d.irregular)


# ---------------------------------------------------------------------------- the forecasts


def second_legs_early(targets: pl.DataFrame) -> pl.DataFrame:
    """Each second leg as a target of its first leg's week: the forecast before leg 1."""
    base = pl.col("round").map_elements(cup_ties.base_round, return_dtype=pl.Utf8)
    pair = [pl.min_horizontal("home", "away").alias("x"),
            pl.max_horizontal("home", "away").alias("y"), base.alias("r")]  # fmt: skip
    on = ["cup_id", "season", "r", "x", "y"]
    first = targets.filter(pl.col("kind") == cup_ties.LEG1).with_columns(pair)
    second = targets.filter(pl.col("kind") == cup_ties.LEG2).with_columns(pair)
    both = second.join(first.select(*on, leg1="kickoff"), on=on, how="inner")
    return both.with_columns(kickoff="leg1").select(targets.columns)


def score(targets: pl.DataFrame, df: pl.DataFrame, leagues: list[int], bundle: str, season: int,
          spec: Any, store: RawStore, fitter: Any = None) -> pl.DataFrame:  # fmt: skip
    """A1's rows for the live ties, and (`early`) for second legs before their first."""
    # `score_season` takes dev seasons only; the live season is let in here, after `looks.due`
    cfg = harness.load_config().model_copy(update={"dev_seasons": [season]})
    out = []
    for early, tg in ((False, targets), (True, second_legs_early(targets))):
        if tg.height:
            rows = cb.score_season(df, leagues, bundle, cfg, season, spec, store, tg, fitter)
            out.append(rows.with_columns(early=pl.lit(early)))
    return pl.concat(out, how="diagonal_relaxed") if out else pl.DataFrame()


def before_leg1(rows: pl.DataFrame, d: ek.Data, rules: dict[int, list[knockout.Entry]]
                ) -> pl.DataFrame:  # fmt: skip
    """P(advance) of two-legged ties before leg 1 (reported): both legs from leg 1's refit."""
    from adatta.sim import ties as st

    if rows.is_empty():
        return pl.DataFrame()
    now = {int(r["match_id"]): r for r in rows.filter(~pl.col("early")).iter_rows(named=True)}
    ahead = {int(r["match_id"]): r for r in rows.filter(pl.col("early")).iter_rows(named=True)}

    def leg(r: dict[str, Any], home: int) -> tuple[Arr, Arr, Arr]:
        lam, mu = np.asarray(r["draws_lam"]), np.asarray(r["draws_mu"])
        if int(r["home"]) != home:  # A1 swapped the sides of a swapped venue
            lam, mu = mu, lam
        m = cup_terms.matrices(lam, mu, np.asarray(r["draws_rho"]), np.asarray(r["draws_kappa"]),
                               ek.MAX_GOALS)  # fmt: skip
        return m, lam, mu

    out = []
    for t in d.ties:
        rule = knockout.rule_for(rules, t.cup, t.season, t.round)
        l1, l2 = t.first(cup_ties.LEG1), t.first(cup_ties.LEG2)
        if (rule is None or rule.legs != 2 or rule.away_goals != knockout.NONE or l1 is None
                or l2 is None or l1.match_id not in now or l2.match_id not in ahead
                or knockout.check(t, rule) is not None):  # fmt: skip
            continue
        adv, _ = knockout.advanced(t, d.later_teams(t))
        if adv is None:
            continue
        m1 = leg(now[l1.match_id], t.a)[0]
        m2, lam2, mu2 = leg(ahead[l2.match_id], t.b)
        p = st.before_leg1(m1, m2, lam2, mu2, rule.extra_time)
        out.append({"cup": t.cup, "p": float(p.a.mean()), "base": float(p.base.mean()),
                    "y": float(adv == t.a)})  # fmt: skip
    return pl.DataFrame(out)


# ----------------------------------------------------------------------------- the verdict


def compared(df: pl.DataFrame, z: float) -> dict[str, float]:
    """B3's log loss minus the baseline's, relative to it, with the interval at `z`."""
    y, p, b = (df[c].to_numpy() for c in ("y", "p", "base"))
    d, base = ek._ll(p, y) - ek._ll(b, y), float(ek._ll(b, y).mean())
    half = z * float(d.std(ddof=1)) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    m = float(d.mean())
    return {"n": len(d), "rel": m / base, "lo": (m - half) / base, "hi": (m + half) / base}


def verdict(df: pl.DataFrame, gate: dict[str, Any], look: lk.Look) -> dict[str, Any]:
    """Checks 1-3 of `config/cups_live_gate.yml` on the look's ties. An interim look needs its
    upper bound below 0; the last look, the registered point estimate."""
    head = compared(df, look.z)
    y, p, base = (df[c].to_numpy() for c in ("y", "p", "base"))
    c85 = cal.calibration_check(p, base, y)  # D85 as registered (D135, before D144's scope)
    cups = {int(k): compared(g, lk.Z95) for (k,), g in df.group_by("cup")}
    worse = [ek.CUP_NAME[c] for c, x in cups.items()
             if lk.segment_fails(x["rel"], x["lo"], gate["max_cup_rel_worse"])]  # fmt: skip
    checks = {
        "1 log loss against the coin-flip baseline":
            head["rel"] <= 0 if look.last else head["hi"] < 0,
        "2 calibration (D85)": c85.passed,
        "3 no cup credibly worse": not worse,
    }  # fmt: skip
    by = {col: {str(k): compared(g, lk.Z95) for (k,), g in df.group_by(col)}
          for col in ("pairing", "round", "kind")}  # fmt: skip
    bins = np.clip((p * gate["ece_bins"]).astype(int), 0, gate["ece_bins"] - 1)
    table = [(k / gate["ece_bins"], int((bins == k).sum()), float(p[bins == k].mean()),
              float(y[bins == k].mean())) for k in sorted(set(bins.tolist()))]  # fmt: skip
    return {"n": df.height, "interval": look.interval, "last": look.last, "checks": checks,
            "passed": all(checks.values()), "headline": head, "calibration": cal.line(c85),
            "cups": cups, "worse": worse, "by": by, "bins": table,
            "ece": ek.ece(p, y, gate["ece_bins"]),
            "ece_limit": ek.ece_null(p, gate["ece_sims"])}  # fmt: skip


def lines(v: dict[str, Any], look: str) -> list[str]:
    def one(x: dict[str, float]) -> str:
        return f"n {x['n']} {x['rel']:+.2%} [{x['lo']:+.2%}, {x['hi']:+.2%}]"

    need = "point estimate at or below 0" if v["last"] else "upper bound below 0"
    result = "PASS" if v["passed"] else "FAIL"
    out = [f"# O5, P(advance) on domestic cup ties, {look}: {result}", "",
           f"Log loss against the baseline, {v['interval']:.2%} interval ({need}): "
           f"{one(v['headline'])}."]  # fmt: skip
    out += [f"- {'pass' if ok else 'FAIL'}: {k}" for k, ok in v["checks"].items()]
    out.append(f"- calibration: {v['calibration']}")
    out += [f"- {ek.CUP_NAME[c]}: {one(x)}" for c, x in sorted(v["cups"].items())]
    out += [f"- reported, {col} {k}: {one(x)}" for col, g in v["by"].items()
            for k, x in sorted(g.items())]  # fmt: skip
    out.append(f"- reported: ECE {v['ece']:.4f} (noise floor {v['ece_limit']:.4f})")
    return out + [f"- reported, p from {lo:.1f}: {n} ties, mean {mp:.3f}, observed {ob:.3f}"
                  for lo, n, mp, ob in v["bins"]]  # fmt: skip


def stretched(session: Session, store: RawStore, live: pl.DataFrame,
              rules: dict[int, list[knockout.Entry]]) -> str:  # fmt: skip
    """B3' beside it, for information: the stretch walked from the dev ties on, as at the
    (opened) cup holdout, then through the live ties."""
    from adatta.eval import holdout as ho

    marker = json.loads(store.get(ho.MARKERS["cups"]))
    ho.unlock(store, marker["run_id"], marker["model"], "cups")
    past = pl.concat([pl.read_parquet(io.BytesIO(store.get(
        f"cups/reports/{r}/predictions.parquet"))) for r in (DEV_RUN, marker["run_id"])],
        how="diagonal_relaxed")  # fmt: skip
    d = ek.load(session, (*ek.SEASONS, *ek.HOLDOUT))
    old, _ = ek.b3(past, d, rules, [], False, [], False, targets=(*ek.DEV, *ek.HOLDOUT))
    out, _ = ek.recalibrate(pl.concat([old, live], how="diagonal_relaxed"))
    x = compared(out.filter(pl.col("season").is_in(live["season"].unique().implode())), lk.Z95)
    return f"- reported, the stretched B3': n {x['n']} {x['rel']:+.2%}"


# ------------------------------------------------------------------------------------- CLI


def plan(session: Session, gate: dict[str, Any]) -> None:
    """Counts for each look so far: ties between a bundle's clubs, and any whose path does
    not fit its rule. No forecast is made or compared."""
    from adatta.model import backtest as bt

    season, cfg, rules = gate["seasons"][0], harness.load_config(), knockout.load_rules()
    spec, ids = bt.production_spec(cfg), set()
    for b, leagues in cfg.bundles.items():
        tg = cb.bundle_targets(session, b, bt._load(leagues, spec.xg, spec.manager), leagues)
        ids |= set(tg.filter(pl.col("season") == season)["match_id"].to_list())
    every = ek.load(session, (season,))
    for look in lk.load_looks(gate):
        d = decided(every, cutoff(look, gate))
        mine = [t for t in d.ties if t.matches[0].match_id in ids]
        by = Counter(ek.CUP_NAME[t.cup] for t in mine)
        odd = Counter(knockout.check(t, knockout.rule_for(rules, t.cup, t.season, t.round))
                      for t in mine)  # fmt: skip
        fine = odd.pop(None, 0)
        n = unfinished(session, season, cutoff(look, gate))
        print(f"{look.name}: opens after {look.opens_after:%Y-%m-%d}, {len(mine)} ties so far "
              f"{dict(by)}, {fine} fit their rule {dict(odd) or ''}; {n} cup matches without a "
              "result yet")  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    cfg = harness.load_config()
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.cups_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="counts by look; compares nothing")
    a = sub.add_parser("score", help="one bundle's cup ties, from the production refits")
    a.add_argument("--bundle", required=True, choices=list(cfg.bundles))
    j = sub.add_parser("judge", help="the look's verdict, read once")
    for p in (a, j):
        p.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    gate, now = load_gate(), datetime.now(UTC)
    season, rules = gate["seasons"][0], knockout.load_rules()
    store = make_store(get_settings())
    with get_session() as s:
        if args.cmd == "plan":
            plan(s, gate)
            s.rollback()
            return
        look = lk.due(lk.load_looks(gate), store, MARKER, now)  # before any live result is read
        end = cutoff(look, gate)
        n = unfinished(s, season, end)
        if n:
            raise SystemExit(f"{n} cup matches of {look.name} have no result yet; nothing read")
        root = f"{PREFIX}/{args.run}"
        if args.cmd == "score":
            leagues, spec = cfg.bundles[args.bundle], bt.production_spec(cfg)
            df = bt._load(leagues, spec.xg, spec.manager)
            tg = cb.bundle_targets(s, args.bundle, df, leagues)
            s.rollback()
            tg = tg.filter((pl.col("season") == season) & (pl.col("kickoff") < end))
            rows = score(tg, df, leagues, args.bundle, season, spec, store)
            store.put(f"{root}/{args.bundle}.parquet", cb._parquet(rows))
            print(f"{args.bundle}: {tg.height} cup matches scored")
            return
        parts = []
        for b in cfg.bundles:
            raw = try_get(store, f"{root}/{b}.parquet")
            if raw is None:
                raise SystemExit(f"missing part {b}; nothing read")
            parts.append(pl.read_parquet(io.BytesIO(raw)))
        rows = pl.concat([p for p in parts if p.height], how="diagonal_relaxed")
        d = decided(ek.load(s, (season,)), end)
        a1 = rows.filter(~pl.col("early"))
        df, rep = ek.b3(a1, d, rules, [], False, [], False, targets=(season,))
        v = verdict(df, gate, look)
        early = before_leg1(rows, d, rules)
        note = stretched(s, store, df, rules)
        s.rollback()
    out = {**v, "look": look.name, "run": args.run, "skipped": rep["skipped"], "code": _git_sha()}
    store.put(f"{root}/ties.parquet", cb._parquet(df))
    store.put(f"{root}/verdict.json", json.dumps(out, default=str).encode())
    lk.record(store, MARKER, look, bool(v["passed"]), now)
    print("\n".join(lines(v, look.name)))
    print(note)
    if early.height:
        x = compared(early, lk.Z95)
        print(f"- reported, before leg 1: n {x['n']} {x['rel']:+.2%}")
    print(f"- skipped: {rep['skipped'] or 'none'}")


if __name__ == "__main__":
    main()
