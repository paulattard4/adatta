"""P3b-8 (D87): half markets for the eight C2 top flights (docs/PHASE3B_TASKS.md "P3b-8").

P3b-1's split on C2's served model. C2 serves Phase 1a, a deterministic point fit (D54), so
each match has one 90' matrix (20 goals a side, D53), split by binomial thinning with the
share draws; the half markets are point forecasts. 0 API requests; odds never read.

  matrices --upload RUN [--window] [--bundle B]
      Phase 1a refitted cold as of each weekly Monday (`c2_live.fit_as_of`, the served
      arithmetic) and every top-flight target's matrix: half/c2/matrix/RUN/<bundle>_<stage>
      .parquet. On the window, a target projected from a stored live C2 refit with the same
      as-of must equal that served 1X2 to 1e-9, or the stage stops. Numpy only.
  shares --variant S0|S1 --upload RUN [--window] [--part i/n] [--only YYYY-MM-DD,...]
      the share refits over the eight top flights (NUTS: the model container, D13), stored
      as P3b-1's (half/share/RUN/<variant>/<as_of>.npz, .json).
  assemble --matrices RUN --shares RUN [--window --variant V] [--upload RUN]
      the variant chosen by the conditional score, the half markets, B_clim and the gate
      (e), or window (i)'s checks 1, 3 and 4 (f): metrics to stdout and reports/c2_half/,
      rows and the verdict to half/c2/v1/RUN/.

The repo is public: the logs and reports carry metrics, never match rows. Holdout seasons
are refused; window (i) is 2026/27 with kickoff before WINDOW_END (fixed 2026-12-02).
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import c2, harness
from adatta.eval import half_split as eh
from adatta.eval.calibration import calibration_check
from adatta.eval.selection import DEV
from adatta.model import c2_live
from adatta.model import half_split as hm
from adatta.sim import half_split as hs

Arr = NDArray[np.float64]
IntArr = NDArray[np.int64]
PREFIX = "half/c2"
VARIANTS = ("S0", "S1")  # D87 (1): S2 left out (it failed convergence on the five)
WEEK = 7
WINDOW_SEASON = 2026
WINDOW_END = datetime(2026, 12, 2, tzinfo=UTC)  # D87 (2): kickoff before this, fixed now
SERVED_TOL = 1e-9
SEGMENT_MAX = 0.010  # check 5 (D18 rule)
Z80 = 2.8  # 1.96 + 0.84: 80% power at a two-sided 95% interval
OUT = Path("reports/c2_half")


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    return buf.getvalue()


def stage_name(window: bool) -> str:
    return "window" if window else "dev"


def matrix_key(run: str, bundle: str, window: bool) -> str:
    return f"{PREFIX}/matrix/{run}/{bundle}_{stage_name(window)}.parquet"


def tops(conf: c2.C2Config) -> list[int]:
    """The eight top flights, in config order."""
    return [int(ls[0]) for ls in conf.bundles.values()]


def seasons_for(window: bool) -> list[int]:
    return [WINDOW_SEASON] if window else list(DEV)


# ----------------------------------------------------------------------------------- data


def load_bundle(session: Session, leagues: list[int], cfg: harness.EvalConfig) -> pl.DataFrame:
    df, _ = c2.load_matches(session, leagues, cfg.result_available_after_hours)
    return df


def load_tops(session: Session, conf: c2.C2Config, cfg: harness.EvalConfig) -> pl.DataFrame:
    """The eight top flights' scored matches in C2's scope (D54), with the half-time score
    and `ht_ok` (`has_half_split_stats` available for the league-season, rule 8). Second
    tiers are left out: they are no forecast's target and train no share."""
    frames = [load_bundle(session, ls, cfg).filter(pl.col("target"))
              for ls in conf.bundles.values()]  # fmt: skip
    df = pl.concat(frames, how="diagonal_relaxed").sort("kickoff", "match_id")
    return hm.attach_half(session, df, tops(conf))


def share_plan(df: pl.DataFrame, cfg: harness.EvalConfig, window: bool
               ) -> list[tuple[datetime, IntArr, IntArr]]:  # fmt: skip
    """Dev: the 28-day share refits over the dev seasons (D14). Window (i): a share refit on
    each weekly Monday of the 2026/27 forecasts before WINDOW_END ("the same Mondays")."""
    if window:
        plan = harness.refit_plan(df, cfg, [WINDOW_SEASON], WEEK)
        return [p for p in plan if p[0] < WINDOW_END]
    return harness.refit_plan(df, cfg, list(DEV), hm.REFIT_DAYS)


# ------------------------------------------------------------------------------- matrices


def matrices(df: pl.DataFrame, leagues: list[int], bundle: str, cfg: harness.EvalConfig,
             window: bool) -> pl.DataFrame:  # fmt: skip
    """C2's Phase 1a point matrix of every top-flight target of one bundle, refitted cold as
    of each weekly Monday exactly as `c2_live` serves (same training rows, same fit)."""
    if cfg.max_goals != c2_live.scoring_config().max_goals:
        raise ValueError("C2 matrices are scored to 20 goals a side (D53)")
    plan = harness.refit_plan(df, cfg, seasons_for(window), WEEK)
    rows: list[dict[str, Any]] = []
    for as_of, tgt, _ in plan:
        targets = df[tgt]
        if window:
            targets = targets.filter(pl.col("kickoff") < WINDOW_END)
            if targets.is_empty():
                continue
        fit = c2_live.fit_as_of(df, leagues, cfg, as_of, bundle)
        for r in targets.iter_rows(named=True):
            m, tail = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
            p = hs.result(m)
            g = np.arange(m.shape[0])
            n_h, n_a = fit.n_prior(r["home"]), fit.n_prior(r["away"])
            rows.append({"match_id": int(r["match_id"]), "league_id": int(r["league_id"]),
                         "season": int(r["season"]), "kickoff": r["kickoff"], "as_of": as_of,
                         "home": int(r["home"]), "away": int(r["away"]), "bundle": bundle,
                         "hg": int(r["hg"]), "ag": int(r["ag"]), "p_home": float(p[0]),
                         "p_draw": float(p[1]), "p_away": float(p[2]),
                         "exp_total": float((m.sum(axis=1) * g).sum() + (m.sum(axis=0) * g).sum()),
                         "tail_mass": float(tail),
                         "cold_start": min(n_h, n_a) < cfg.min_warmup_matches,
                         "matrix": np.asarray(m).ravel().tolist(),
                         "source": "walk_forward"})  # fmt: skip
    return pl.DataFrame(rows)


def served_1x2(session: Session, bundle: str, match_ids: list[int]
               ) -> dict[tuple[int, datetime], list[tuple[float, float, float]]]:  # fmt: skip
    """Each stored C2 1X2 projection of these matches, keyed by (match, the serving refit's
    as-of): the forecasts as served."""
    from sqlalchemy import select

    from adatta.db import models

    MP, PR = models.MarketProjection, models.ProjectionRun
    acc: dict[tuple[int, int], dict[str, Any]] = {}
    for mid, sel, prob, pid, cv in session.execute(
        select(MP.match_id, MP.selection, MP.probability, PR.projection_run_id,
               PR.component_versions)
        .join(PR, PR.projection_run_id == MP.projection_run_id)
        .where(MP.match_id.in_(match_ids), MP.market_type == "1X2")
    ):  # fmt: skip
        comp = (cv or {}).get(bundle)
        if not comp or "as_of" not in comp:
            continue
        cur = acc.setdefault((int(mid), int(pid)), {"as_of": comp["as_of"], "p": {}})
        cur["p"][sel] = float(prob)
    out: dict[tuple[int, datetime], list[tuple[float, float, float]]] = {}
    for (mid, _), v in acc.items():
        if all(k in v["p"] for k in ("home", "draw", "away")):
            at = datetime.fromisoformat(v["as_of"]).astimezone(UTC)
            out.setdefault((mid, at), []).append((v["p"]["home"], v["p"]["draw"], v["p"]["away"]))
    return out


def check_served(rows: pl.DataFrame, served: dict[tuple[int, datetime], list[Any]]
                 ) -> dict[str, Any]:  # fmt: skip
    """Window (i): every target projected from a live refit with its Monday as-of equals its
    served 1X2 to 1e-9; SystemExit otherwise."""
    n, worst = 0, 0.0
    for r in rows.iter_rows(named=True):
        for p in served.get((r["match_id"], r["as_of"].astimezone(UTC)), []):
            d = max(abs(p[0] - r["p_home"]), abs(p[1] - r["p_draw"]), abs(p[2] - r["p_away"]))
            worst = max(worst, d)
            if d > SERVED_TOL:
                raise SystemExit(f"match {r['match_id']} differs from its served 1X2 by {d:.2e}")
        n += (r["match_id"], r["as_of"].astimezone(UTC)) in served
    return {"matches_served_from_their_monday": n, "max_abs_diff": worst}


# ----------------------------------------------------------------------------------- gate


def clim_over(train: pl.DataFrame, league: int, line: float = 1.5) -> float:
    """B_clim's half-time over `line`: the league's frequency over the share refit's training
    matches (Jeffreys pseudo-counts, as `half_split.climatology`)."""
    t = train.filter((pl.col("league_id") == league) & pl.col("xh").is_not_null()
                     & pl.col("xa").is_not_null())  # fmt: skip
    over = float(((t["xh"] + t["xa"]) > line).sum())
    return (over + eh.CLIM_PRIOR) / (t.height + 2 * eh.CLIM_PRIOR)


def d85(t: pl.DataFrame, over_clim: Arr) -> dict[str, Any]:
    """Check 4 (D85, against B_clim): each half-time 1X2 outcome. Half-time over 1.5 is out
    of the served markets (owner, 2026-12-02, on dev): its D85 check and its skill against
    B_clim are reported, not gating."""
    y_ht = np.array([hs.ht_index(a, b) for a, b in t.select("xh", "xa").iter_rows()])
    p_ht = np.array(t["ht_1x2"].to_list())
    b_ht = np.array(t["clim_ht"].to_list())
    ou = np.array(t["ht_ou"].to_list())[:, 1]
    y_ou = ((t["xh"] + t["xa"]).to_numpy() >= 2).astype(float)
    checks = {f"ht_{name}": calibration_check(p_ht[:, j], b_ht[:, j], (y_ht == j).astype(float))
              for j, name in enumerate(hs.RESULTS)}  # fmt: skip
    over = {
        "d85": calibration_check(ou, over_clim, y_ou).as_dict(),
        **over_skill(ou, over_clim, y_ou),
    }
    return {"checks": {k: c.as_dict() for k, c in checks.items()},
            "passes": all(c.passed for c in checks.values()),
            "reported_over_1.5": over}  # fmt: skip


def over_skill(p: Arr, clim: Arr, y: Arr) -> dict[str, Any]:
    """Half-time over 1.5 against B_clim's: paired log loss and Brier differences (95%), and
    the predicted vs observed rate by decile of the prediction."""
    q, c = np.clip(p, hs.EPS, 1 - hs.EPS), np.clip(clim, hs.EPS, 1 - hs.EPS)
    ll = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    lc = -(y * np.log(c) + (1 - y) * np.log(1 - c))

    def ci(d: Arr) -> list[float]:
        m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        return [m, m - 1.96 * se, m + 1.96 * se]

    edges = np.quantile(p, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    deciles = [[float(p[b == i].mean()), float(y[b == i].mean()), int((b == i).sum())]
               for i in range(10) if (b == i).any()]  # fmt: skip
    return {
        "logloss": [float(ll.mean()), float(lc.mean())],
        "logloss_diff": ci(ll - lc),
        "brier_diff": ci((p - y) ** 2 - (clim - y) ** 2),
        "deciles": deciles,
    }


def segments(t: pl.DataFrame) -> dict[str, Any]:
    """Check 5 as registered: no top flight worse than B_clim by more than 1.0% on half-time
    1X2 log loss."""
    y = np.array([hs.ht_index(a, b) for a, b in t.select("xh", "xa").iter_rows()])
    p, b = np.array(t["ht_1x2"].to_list()), np.array(t["clim_ht"].to_list())
    ll = -np.log(np.maximum(p[np.arange(len(y)), y], hs.EPS))
    lb = -np.log(np.maximum(b[np.arange(len(y)), y], hs.EPS))
    lg = t["league_id"].to_numpy()
    seg = {str(int(x)): {"n": int((lg == x).sum()),
                         "ht_logloss_rel_vs_clim": float(ll[lg == x].mean()
                                                         / lb[lg == x].mean() - 1)}
           for x in sorted(set(lg.tolist()))}  # fmt: skip
    worst = max(v["ht_logloss_rel_vs_clim"] for v in seg.values())
    return {"leagues": seg, "worst": worst, "passes": worst <= SEGMENT_MAX}


def power(t: pl.DataFrame) -> dict[str, float]:
    """The detectable gain at 80% power on these rows (GATE_POLICY: stated with the result)."""
    y = np.array([hs.ht_index(a, b) for a, b in t.select("xh", "xa").iter_rows()])
    p, b = np.array(t["ht_1x2"].to_list()), np.array(t["clim_ht"].to_list())
    i = np.arange(len(y))
    d = -np.log(np.maximum(p[i, y], hs.EPS)) + np.log(np.maximum(b[i, y], hs.EPS))
    sd = float(d.std(ddof=1))
    base = float(-np.log(np.maximum(b[i, y], hs.EPS)).mean())
    mdd = Z80 * sd / float(np.sqrt(len(d)))
    return {"n": len(d), "sd_diff": sd, "detectable": mdd, "detectable_rel": mdd / base}


def verdict(rows: pl.DataFrame, mk: pl.DataFrame, sh: eh.Shares, chosen: str,
            steps: dict[str, Any], meta: dict[str, Any], over_clim: dict[int, float],
            window: bool) -> dict[str, Any]:  # fmt: skip
    """P3b-1's gate with this acceptance's checks 4 (D85) and 5 (B_clim only), the power,
    and the gating checks of the stage: (e) 1-5 on dev, (f) 1, 3, 4 on the window."""
    checks = ("c1", "c3", "c4") if window else ("c1", "c2", "c3", "c4", "c5")
    v = eh.gate(rows, mk, sh, chosen, steps, meta, checks=checks)
    t = rows.join(mk, on="match_id", how="inner")
    v["reported"]["ece_old_rule"] = v.pop("c4")  # the pre-D85 rule, reported only
    v["reported"]["c5_with_conditional"] = v.pop("c5")
    v["c4"] = d85(t, np.array([over_clim[int(m)] for m in t["match_id"]]))
    v["c5"] = segments(t)
    v["power"] = power(t)
    v["passes"] = all(v[c]["passes"] for c in checks)
    v["stage"] = "window (i)" if window else "dev"
    return v


def markdown(v: dict[str, Any]) -> str:
    c3, c4, c5, pw = v["c3"], v["c4"], v["c5"], v["power"]
    f = "{:+.4f} [{:+.4f}, {:+.4f}]".format
    lines = [
        f"## P3b-8 {v['stage']}: {'PASSES' if v['passes'] else 'FAILS'} (chosen {v['chosen']}; "
        f"gating {', '.join(v['gating'])})", "",
        f"- targets {v['targets']}, scored {v['scored']} (out of scope {v['out_of_scope']})",
        f"- 1 coherence: {v['c1']['incoherent']} incoherent",
        *[f"- 2 {k}: n {s['n']}, {f(*s['diff'])} ({s['rel']:+.2%})"
          for k, s in v["selection"].items()],
        f"- 2 gates: {v['c2']['passing']}/{v['c2']['refits']} refits pass; served by "
        f"{v['c2']['served_by']}; failed {v['c2']['failed_by']}",
        f"- 3 HT 1X2 log loss {c3['ht_logloss'][0]:.4f} vs B_clim {c3['ht_logloss'][1]:.4f}: "
        f"{f(*c3['ht_logloss_diff'])}; RPS {f(*c3['ht_rps_diff'])}; HT/FT log loss "
        f"{c3['htft_logloss'][0]:.4f} vs {c3['htft_logloss'][1]:.4f}: "
        f"{f(*c3['htft_logloss_diff'])}",
        "- 4 (D85): " + "; ".join(
            f"{k} slope {c['slope']:.3f} [{c['slope_lo']:.3f}, {c['slope_hi']:.3f}] bias "
            f"{c['bias']:+.4f} {'pass' if c['passed'] else 'FAIL'} (ECE {c['ece']:.4f})"
            for k, c in c4["checks"].items()),
        f"- 5 worst league vs B_clim {c5['worst']:+.2%}: "
        + ", ".join(f"{k} {s['ht_logloss_rel_vs_clim']:+.2%} (n {s['n']})"
                    for k, s in c5["leagues"].items()),
        f"- power: n {pw['n']}, sd {pw['sd_diff']:.3f}, detectable {pw['detectable']:.4f} "
        f"({pw['detectable_rel']:.2%})",
    ]  # fmt: skip
    o = c4.get("reported_over_1.5")
    if o:
        lines.append(f"- HT over 1.5 (not served, reported): log loss {o['logloss'][0]:.4f} vs "
                     f"B_clim {o['logloss'][1]:.4f}: {f(*o['logloss_diff'])}; Brier "
                     f"{f(*o['brier_diff'])}; D85 slope {o['d85']['slope']:.3f} "
                     f"[{o['d85']['slope_lo']:.3f}, {o['d85']['slope_hi']:.3f}] (B_clim "
                     f"{o['d85']['slope_comparator']:.3f}); deciles (p, observed): "
                     + ", ".join(f"{a:.3f}/{b:.3f}" for a, b, _ in o["deciles"]))  # fmt: skip
    if "served" in v:
        lines.append(f"- served check: {v['served']}")
    r = v["reported"]
    lines.append(f"- reported: conditional {r['conditional']}; 2H if level observed "
                 f"{r['second_half_if_level']['observed']:.3f} vs implied "
                 f"{r['second_half_if_level']['implied']:.3f}")  # fmt: skip
    return "\n".join(lines)


# ------------------------------------------------------------------------------------ CLI


def assemble(session: Session, store: RawStore, matrices_run: str, shares_run: str,
             window: bool, variant: str | None) -> tuple[dict[str, Any], pl.DataFrame]:  # fmt: skip
    cfg, conf = c2_live.scoring_config(), c2.load_config()
    df = load_tops(session, conf, cfg)
    session.rollback()  # the scoring below takes minutes; hold no transaction idle through it
    parts = []
    for b in conf.bundles:
        raw = try_get(store, matrix_key(matrices_run, b, window))
        if raw is None:
            raise SystemExit(f"matrix part {b} {stage_name(window)} of run {matrices_run} is "
                             "missing")  # fmt: skip
        parts.append(pl.read_parquet(io.BytesIO(raw)))
    mx = pl.concat(parts, how="diagonal_relaxed")
    served = {}
    for p in parts:
        if "served_max_abs_diff" in p.columns and p.height:
            served[str(p["bundle"][0])] = int(p["served_n"][0])
    plan = share_plan(df, cfg, window)
    if window:
        if variant is None:
            raise SystemExit("the window takes the variant chosen on dev (--variant)")
        # S0 too: a refit failing its gates falls back to it (c)
        variants: tuple[str, ...] = tuple(dict.fromkeys(("S0", variant)))
    else:
        variants = VARIANTS
    sh = eh.Shares(store, shares_run, [d for d, _, _ in plan], variants=variants)
    rows, meta = eh.score(mx, df, sh, plan)
    steps: dict[str, Any] = {}
    if window:
        chosen = str(variant)
    else:
        chosen, steps = eh.choose(rows)
    mk = eh.markets(rows, mx, sh, chosen)
    train_of = {d: df[tr] for d, _, tr in plan}
    keys = rows.select("match_id", "share_date", "league_id").iter_rows(named=True)
    over = {int(r["match_id"]): clim_over(train_of[r["share_date"]], int(r["league_id"]))
            for r in keys}  # fmt: skip
    v = verdict(rows, mk, sh, chosen, steps, meta, over, window)
    if served:
        v["served"] = {"matches_equal_to_1e-9": served}
    v["cold_start_targets"] = int(mx["cold_start"].sum())
    return v, rows.join(mk, on="match_id", how="left")


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    ap = argparse.ArgumentParser(prog="python -m adatta.eval.c2_half")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("matrices")
    m.add_argument("--upload", required=True)
    m.add_argument("--bundle", default="")
    m.add_argument("--window", action="store_true")
    s = sub.add_parser("shares")
    s.add_argument("--variant", required=True, choices=VARIANTS)
    s.add_argument("--upload", required=True)
    s.add_argument("--window", action="store_true")
    s.add_argument("--part", default="0/1")
    s.add_argument("--only", default="")
    a = sub.add_parser("assemble")
    a.add_argument("--matrices", required=True)
    a.add_argument("--shares", required=True)
    a.add_argument("--window", action="store_true")
    a.add_argument("--variant", choices=VARIANTS)
    a.add_argument("--upload", default="")
    args = ap.parse_args(argv)
    cfg, conf = c2_live.scoring_config(), c2.load_config()
    store = make_store(get_settings())
    if args.cmd == "matrices":
        for b, leagues in conf.bundles.items():
            if args.bundle and b != args.bundle:
                continue
            t0 = time.monotonic()
            with get_session() as ses:
                df = load_bundle(ses, leagues, cfg)
                rows = matrices(df, leagues, b, cfg, args.window)
                info: dict[str, Any] = {}
                if args.window and rows.height:
                    info = check_served(rows, served_1x2(ses, b, rows["match_id"].to_list()))
                    rows = rows.with_columns(
                        served_n=pl.lit(info["matches_served_from_their_monday"]),
                        served_max_abs_diff=pl.lit(info["max_abs_diff"]),
                    )
                ses.rollback()
            store.put(matrix_key(args.upload, b, args.window), _parquet(rows))
            print(json.dumps({"stage": stage_name(args.window), "bundle": b,
                              "targets": rows.height, **info,
                              "seconds": round(time.monotonic() - t0)}), flush=True)  # fmt: skip
        return
    if args.cmd == "shares":
        with get_session() as ses:
            df = load_tops(ses, conf, cfg)
            ses.rollback()
        plan = share_plan(df, cfg, args.window)
        i, n = (int(x) for x in args.part.split("/"))
        mine = [p for k, p in enumerate(plan) if k % n == i]
        only = {x for x in args.only.split(",") if x}
        if only:
            mine = [p for p in mine if f"{p[0]:%Y-%m-%d}" in only]
        for as_of, _, train in mine:
            post, o, g = hm.refit(df, train, as_of, args.variant, tops(conf))
            store.put(hm.key(args.upload, args.variant, as_of, "npz"), hm.encode(post, o))
            store.put(hm.key(args.upload, args.variant, as_of, "json"), json.dumps(g).encode())
            print(f"{args.variant} {as_of:%Y-%m-%d}: "
                  f"{'pass' if g['passes'] else 'FAIL ' + str(g['failed'])}, {g['n_obs']} sides, "
                  f"{g['seconds']:.0f} s", flush=True)  # fmt: skip
        return
    if not args.window and args.variant:
        raise SystemExit("dev chooses the variant by the conditional score; --variant is the "
                         "window's")  # fmt: skip
    with get_session() as ses:
        v, rows = assemble(ses, store, args.matrices, args.shares, args.window, args.variant)
        ses.rollback()
    if args.upload:
        stage = stage_name(args.window)
        store.put(f"{PREFIX}/v1/{args.upload}/{stage}_rows.parquet", _parquet(rows))
        store.put(f"{PREFIX}/v1/{args.upload}/{stage}_verdict.json",
                  json.dumps(v, default=str).encode())  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    stage = stage_name(args.window)
    (OUT / f"{stage}_verdict.json").write_text(json.dumps(v, default=str, indent=1))
    (OUT / f"{stage}_verdict.md").write_text(markdown(v) + "\n")
    print(markdown(v))


if __name__ == "__main__":
    main()
