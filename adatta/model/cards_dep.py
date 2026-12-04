"""P3b-9 / P3b-7 (D100, D79): one cards dev rerun for both (docs/PHASE3B_TASKS.md P3b-9).

At each 28-day dev refit of P3b-3's plan, for one bundle-season:
- **C2** (P3b-3's served-in-shadow team cards model) is refitted as on dev, with D73's one
  redo. Its per-side card distributions at both horizons are written for the player cards
  (P3b-9), with its total-cards scores.
- **C3** (P3b-7) is C2 plus four game-state terms: eta += delta[b] for a team whose own 90'
  margin falls in bucket b of (<= -2, -1, 0, +1, >= +2), level the base, Normal(0, 0.2)
  each. Read only for training rows final by the refit's as-of. Its prior sensitivity (delta
  priors halved and doubled) and PPC are run; a refit failing its gates after D73's redo
  falls back to C2 there.
- **Prediction (T-60m, P3b-7 (a)):** for each of the five home-margin classes, the two teams'
  card pmfs given their buckets (the match term integrated by the same 9-node quadrature),
  mixed by the class probabilities of P's score matrix for the match, from P's cached
  weekly refit as of the milestone (never the result). Rows carry the six cells of
  1X2 x total cards O/U 4.5 for C3 and for the independence product (P's 1X2 x C2's
  O/U 4.5), and goals O/U 2.5 x cards O/U 4.5 (reported).

CLI (CI, model group; one backtest-type run at a time, never on a Monday):
  table                                                                  locally: the input
  run      --bundle B --season S --part i/n --upload RUN [--table DIGEST]   dev seasons only
  assemble --fetch RUN --parts n                                           P3b-7's gate
The repo is public: logs carry metrics only; per-match rows go to R2 (cards_dep/...).
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.model import cards as mc

Arr = NDArray[np.float64]
IntArr = NDArray[np.int64]

PREFIX = "cards_dep"
DELTA_SD = 0.2
N_BUCKETS = 5  # own margin <= -2, -1, 0, +1, >= +2; index 2 (level) is the base
BASE = 2
HOME_OF = {"H": (3, 4), "D": (2,), "A": (0, 1)}  # home-margin classes per 1X2 outcome
CELLS = tuple(f"{o}_{s}" for o in "HDA" for s in ("over", "under"))  # 1X2 x cards O/U 4.5
CARD_LINE, GOAL_LINE = 4.5, 2.5


def bucket(margin: NDArray[Any]) -> IntArr:
    """0..4 for an own margin of <= -2, -1, 0, +1, >= +2."""
    return np.asarray(np.clip(np.asarray(margin, dtype=np.int64), -2, 2) + 2, dtype=np.int64)


def with_margin(table: pl.DataFrame, matches: pl.DataFrame) -> pl.DataFrame:
    """The cards table's rows with each team's own 90' margin (`margin`), from the matches'
    hg and ag. A row whose match has no 90' score is dropped (never imputed)."""
    m = matches.select("match_id", "hg", "ag").drop_nulls()
    return table.join(m, on="match_id", how="inner").with_columns(
        margin=pl.when(pl.col("is_home")).then(pl.col("hg") - pl.col("ag"))
        .otherwise(pl.col("ag") - pl.col("hg")).cast(pl.Int64),
    )  # fmt: skip


# ------------------------------------------------------------------------------- C3 fit


def build_c3(d: mc.Design, b: IntArr, prior_scale: float = 1.0, delta_scale: float = 1.0
             ) -> Any:  # fmt: skip
    """C2 (`model.cards.build`'s C2 branch, unchanged) plus delta[b] on eta."""
    import pymc as pm
    import pytensor.tensor as pt

    if (d.ref < 0).any():
        raise ValueError("C3 trains on rows with a named referee only")
    k = prior_scale
    ix = d.index
    with pm.Model() as model:
        c_l = pm.Normal("c_league", mc.C_MEAN, mc.C_SD, shape=len(ix.leagues))
        delta = pm.Normal("delta_ls", 0.0, mc.SEASON_SD, shape=len(ix.ls))
        c_ls = pm.Deterministic("c_ls", c_l[d.ls_league] + delta)
        h = pm.Normal("h", 0.0, mc.H_SD)
        eta = c_ls[d.ls] + h * d.home
        s_a = pm.HalfNormal("sigma_a", mc.SIGMA_SD * k)
        s_b = pm.HalfNormal("sigma_b", mc.SIGMA_SD * k)
        z_a = pm.Normal("z_a", 0.0, 1.0, shape=len(ix.teams))
        z_b = pm.Normal("z_b", 0.0, 1.0, shape=len(ix.teams))
        eta = eta + s_a * z_a[d.team] + s_b * z_b[d.opp]
        s_r = pm.HalfNormal("sigma_ref", mc.SIGMA_SD * k)
        z_r = pm.Normal("z_ref", 0.0, 1.0, shape=len(ix.refs))
        eta = eta + s_r * z_r[d.ref]
        gs = pm.Normal("delta_gs", 0.0, DELTA_SD * delta_scale, shape=N_BUCKETS - 1)
        full = pt.concatenate([gs[:BASE], pt.zeros(1), gs[BASE:]])
        eta = eta + full[b]
        log_nu = pm.Normal("log_nu", 0.0, mc.NU_SD, shape=len(ix.leagues))
        s_m = pm.HalfNormal("sigma_match", mc.SIGMA_SD * k)
        z_m = pm.Normal("z_match", 0.0, 1.0, shape=int(d.match.max()) + 1)
        nu = pt.exp(log_nu)[d.ls_league[d.ls]]
        loglam = nu * (eta + s_m * z_m[d.match])
        pm.Potential("y_cmp", pt.sum(mc.cmp_logp_pt(d.y, loglam, nu)))
    return model


def gs_full(post: dict[str, Arr]) -> Arr:
    """(5, D) the game-state terms with the level bucket's 0."""
    g = post["delta_gs"]  # (4, D)
    return np.asarray(np.concatenate([g[:BASE], np.zeros((1, g.shape[1])), g[BASE:]]))


Fit = tuple[dict[str, Arr], dict[str, Any]]


def fit_c3(d: mc.Design, b: IntArr, delta_scale: float = 1.0, draws: int = mc.DRAWS,
           target_accept: float = mc.TARGET_ACCEPT) -> Fit:  # fmt: skip
    import pymc as pm

    from adatta.model import diagnostics as dg

    t0 = time.time()
    with build_c3(d, b, delta_scale=delta_scale):
        idata = pm.sample(draws=draws, tune=draws, chains=mc.CHAINS, nuts_sampler="numpyro",
                          random_seed=mc.SEED, target_accept=target_accept,
                          progressbar=False)  # fmt: skip
    conv = {c.name: c.value for c in dg.convergence(idata)}
    post = mc.post_draws(idata, "C2")
    flat = np.asarray(idata["posterior"]["delta_gs"].values).reshape(-1, N_BUCKETS - 1)
    take = np.linspace(0, len(flat) - 1, min(mc.PRED_DRAWS, len(flat))).astype(np.int64)
    post["delta_gs"] = flat[take].T
    diag: dict[str, Any] = {"rhat": conv["rhat"], "ess_bulk": conv["ess_bulk"],
                            "ess_tail": conv["ess_tail"], "divergences": conv["divergences"],
                            "fit_s": round(time.time() - t0)}  # fmt: skip
    diag["gates_ok"] = bool(diag["rhat"] <= dg.RHAT_MAX and diag["ess_bulk"] >= dg.ESS_MIN
                            and diag["ess_tail"] >= dg.ESS_MIN
                            and diag["divergences"] <= dg.DIVERGENCES_MAX)  # fmt: skip
    return post, diag


def ppc_c3(post: dict[str, Arr], d: mc.Design, b: IntArr) -> dict[str, Any]:
    """C2's PPC (`model.cards.ppc`, the total's dispersion gating) with the game-state terms
    in the fitted means. `cards.ppc` reads `cards.train_mu`; it is swapped for C3's means
    during the call and restored after."""
    mu = mc.train_mu(post, d) * np.exp(gs_full(post)[b])
    orig = mc.train_mu
    try:
        mc.train_mu = lambda post, d: mu
        return mc.ppc(post, d)
    finally:
        mc.train_mu = orig


def sensitivity_c3(base: dict[str, Arr], alt: dict[str, dict[str, Arr]]) -> dict[str, Any]:
    """The largest move of a delta's posterior mean under the halved and doubled priors, in
    posterior sds at scale 1 (each must move under 1 sd)."""
    from adatta.model import diagnostics as dg

    m = base["delta_gs"].mean(axis=1)
    sd = np.maximum(base["delta_gs"].std(axis=1), 1e-12)
    worst = {s: float(np.max(np.abs(p["delta_gs"].mean(axis=1) - m) / sd))
             for s, p in alt.items()}  # fmt: skip
    return {"worst": worst, "pass": all(v < dg.SENS_SHIFT_SD for v in worst.values())}


# ---------------------------------------------------------------------------- prediction


def class_probs(matrix: Arr) -> tuple[Arr, Arr]:
    """From P's (n, n) score matrix (home goals by row): the five home-margin classes'
    probabilities, and each class's probability of goals over 2.5."""
    n = matrix.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    c = bucket(i - j)
    over = (i + j) > GOAL_LINE
    pc = np.array([matrix[c == k].sum() for k in range(N_BUCKETS)])
    po = np.array([matrix[(c == k) & over].sum() for k in range(N_BUCKETS)])
    return pc, po


def c3_class_totals(eta_h: Arr, eta_a: Arr, nu_h: Arr, nu_a: Arr, post: dict[str, Arr]
                    ) -> Arr:  # fmt: skip
    """(5, T) the match total cards per home-margin class: the home side in its bucket, the
    away side in the mirrored one, each draw's joint averaged."""
    g = gs_full(post)
    out = []
    for k in range(N_BUCKETS):
        joint, _, _ = mc.match_pmfs(eta_h + g[k], eta_a + g[N_BUCKETS - 1 - k], nu_h, nu_a,
                                    post["sigma_match"])  # fmt: skip
        out.append(mc.joint_total(joint).mean(axis=0))
    return np.asarray(out)


def cells(pc: Arr, po_goals: Arr, totals: Arr) -> dict[str, float]:
    """The six cells of 1X2 x cards O/U 4.5 and the four of goals O/U 2.5 x cards O/U 4.5
    from class probabilities and each class's total-cards distribution (5, T)."""
    over = totals[:, int(np.floor(CARD_LINE)) + 1 :].sum(axis=1)
    mass = totals.sum(axis=1)
    out = {}
    for o, ks in HOME_OF.items():
        out[f"{o}_over"] = float(sum(pc[k] * over[k] for k in ks))
        out[f"{o}_under"] = float(sum(pc[k] * (mass[k] - over[k]) for k in ks))
    out["G_over_over"] = float((po_goals * over).sum())
    out["G_over_under"] = float((po_goals * (mass - over)).sum())
    out["G_under_over"] = float(((pc - po_goals) * over).sum())
    out["G_under_under"] = float(((pc - po_goals) * (mass - over)).sum())
    return out


def independence(pc: Arr, po_goals: Arr, total: Arr) -> dict[str, float]:
    """The same cells as the product of P's marginals and C2's total-cards distribution."""
    return cells(pc, po_goals, np.repeat(total[None, :], N_BUCKETS, axis=0))


def outcome_cell(hg: int, ag: int, y: int) -> tuple[str, str]:
    o = "H" if hg > ag else "D" if hg == ag else "A"
    s = "over" if y > CARD_LINE else "under"
    return f"{o}_{s}", f"G_{'over' if hg + ag > GOAL_LINE else 'under'}_{s}"


# ------------------------------------------------------------------------------- P's matrices


# P's dev fits as P3-d and P3-e read them. The current spec hashes differently only because
# D90 (90adf0b) added the `post` group to uv.lock (playwright, greenlet); no model package
# (pymc, numpyro, jax, numpy, scipy, pytensor) changed, so these are the served model's fits.
P_FIT_HASH = "a215d52e759864ed"


def p_matrices(bundle: str, season: int, store: Any) -> dict[int, Arr]:
    """P's posterior-mean score matrix per dev target, from P's cached weekly refits on the
    production plan (as P3-e's pmf stage reads them; a missing fit is an error, no refit)."""
    from adatta.eval import harness
    from adatta.model import backtest as bt
    from adatta.model import team_strength as ts

    cfg = harness.load_config()
    P = bt.production_spec(cfg)
    leagues = cfg.bundles[bundle]
    df = bt._load(leagues, xg=True)
    plan = harness.refit_plan(df, cfg, [season], P.every_days, None, P.grid)
    mh, ma = harness.mover_codes(df, leagues)
    df = df.with_columns(mover_home=pl.Series(mh), mover_away=pl.Series(ma))
    h = P_FIT_HASH
    out: dict[int, Arr] = {}
    for as_of, tgt, _ in plan:
        cached = mc_try_get(store, bt.cache_key(h, bundle, as_of))
        if cached is None:
            raise SystemExit(f"P fit {bundle} {as_of:%Y-%m-%d} is not cached (no refits here)")
        draws, _ = bt.decode(cached)
        fd = ts.prepare(df, leagues, as_of, cfg.lookback_days, cfg.result_available_after_hours)
        targets = df[tgt]
        for r, s in zip(targets.iter_rows(named=True),
                        bt.score_targets(draws, fd, targets, cfg.max_goals, matrix=True),
                        strict=True):  # fmt: skip
            m = np.asarray(s["matrix"], dtype=np.float64)
            k = int(round(np.sqrt(m.size)))
            out[int(r["match_id"])] = m.reshape(k, k)
    return out


def mc_try_get(store: Any, key: str) -> bytes | None:
    from adatta.adapters.storage import try_get

    return try_get(store, key)


# ---------------------------------------------------------------------------------- run


def score_refit(c2: dict[str, Arr], c3: dict[str, Arr] | None, ix: mc.Index,
                tgt: pl.DataFrame, as_of: datetime, matrices: dict[int, Arr],
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
    """(match rows, side pmf rows) for one refit's targets."""
    t = tgt.sort("match_id", "is_home", descending=[False, True])
    pairs = t.group_by("match_id", maintain_order=True).agg(pl.len()).filter(pl.col("len") == 2)
    t = t.join(pairs.select("match_id"), on="match_id").sort("match_id", "is_home",
                                                              descending=[False, True])  # fmt: skip
    rows: list[dict[str, Any]] = []
    sides: list[dict[str, Any]] = []
    if t.is_empty():
        return rows, sides
    lg = t["league_id"].to_numpy()
    named = t["referee"].is_not_null().to_numpy()
    nu = mc.row_nu(c2, ix, lg)
    for hz in mc.HORIZONS:
        pool = ~named | ((np.isin(lg, list(mc.POOL_24))) if hz == "24" else False)
        pool = np.asarray(pool, dtype=bool)
        eta = np.log(mc.target_mu(c2, ix, t, pool))
        eta3 = np.log(mc.target_mu(c3, ix, t, pool)) if c3 is not None and hz == "60" else None
        nu3 = mc.row_nu(c3, ix, lg) if c3 is not None else None
        for i in range(t.height // 2):
            h_, a_ = 2 * i, 2 * i + 1
            joint, ph, pa = mc.match_pmfs(eta[h_], eta[a_], nu[h_], nu[a_], c2["sigma_match"])
            mc.coherent(joint, ph, pa)
            mid = int(t["match_id"][h_])
            for j, p in ((h_, ph), (a_, pa)):
                sides.append({"match_id": mid, "team_id": int(t["team_id"][j]),
                              "is_home": bool(t["is_home"][j]), "horizon": hz,
                              "as_of": as_of, "pmf": p.mean(axis=0).tolist()})  # fmt: skip
            if hz != "60":
                continue
            total = mc.joint_total(joint).mean(axis=0)
            yh, ya = int(t["cards"][h_]), int(t["cards"][a_])
            hg, ag = int(t["hg"][h_]), int(t["ag"][h_])
            row: dict[str, Any] = {
                "match_id": mid, "league_id": int(lg[h_]), "season": int(t["season"][h_]),
                "kickoff": t["kickoff"][h_], "as_of": as_of, "y_home": yh, "y_away": ya,
                "hg": hg, "ag": ag, "has_p": mid in matrices, "c3": c3 is not None,
                **{f"c2_{k}": v for k, v in mc.score(total, ph.mean(axis=0), pa.mean(axis=0),
                                                     yh, ya).items()},
            }  # fmt: skip
            cell, gcell = outcome_cell(hg, ag, yh + ya)
            row |= {"cell": cell, "gcell": gcell}
            if mid in matrices:
                pc, po = class_probs(matrices[mid])
                row |= {f"ind_{k}": v for k, v in independence(pc, po, total).items()}
                if c3 is not None and eta3 is not None and nu3 is not None:
                    tot_k = c3_class_totals(eta3[h_], eta3[a_], nu3[h_], nu3[a_], c3)
                    marg = (pc[:, None] * tot_k).sum(axis=0) / max(pc.sum(), 1e-300)
                    sc = mc.score(marg, ph.mean(axis=0), pa.mean(axis=0), yh, ya)
                    row |= {f"c3_{k}": v for k, v in sc.items()}
                    row |= {f"c3cell_{k}": v for k, v in cells(pc, po, tot_k).items()}
            rows.append(row)
    return rows, sides


def run_part(table: pl.DataFrame, bundle: str, season: int, part: tuple[int, int],
             store: Any, on_refit: Any = None,
             ) -> tuple[pl.DataFrame, pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    if season not in mc.DEV:
        raise ValueError(f"season {season} is not a dev season")
    matrices = p_matrices(bundle, season, store)
    rows: list[dict[str, Any]] = []
    sides: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []
    for as_of, tgt, train in mc.plan(table, bundle, season)[part[0] :: part[1]]:
        assert (train["kickoff"] + mc.LAG <= as_of).all()  # leakage: final by the as-of
        d = mc.design(train)
        b = bucket(train["margin"].to_numpy())
        c2, g2 = mc.fit(d, "C2")
        if not g2["gates_ok"]:  # D73's one redo
            c2, g2 = mc.fit(d, "C2", draws=mc.REDO_DRAWS, target_accept=mc.REDO_TARGET_ACCEPT)
            g2["redone"] = True
        g2 |= {"ppc_ok": mc.ppc(c2, d)["pass"], "variant": "C2"}
        c3, g3 = fit_c3(d, b)
        if not g3["gates_ok"]:
            c3, g3 = fit_c3(d, b, draws=mc.REDO_DRAWS, target_accept=mc.REDO_TARGET_ACCEPT)
            g3["redone"] = True
        g3 |= {"ppc_ok": ppc_c3(c3, d, b)["pass"], "variant": "C3"}
        alt = {str(s): fit_c3(d, b, delta_scale=s)[0] for s in mc.SENS_SCALES}
        sens = sensitivity_c3(c3, alt)
        g3 |= {"sens": sens, "sens_ok": sens["pass"],
               "delta": gs_full(c3).mean(axis=1).tolist()}  # fmt: skip
        for g in (g2, g3):
            g |= {"bundle": bundle, "season": season, "as_of": as_of.isoformat(),
                  "n_train": len(d.y)}  # fmt: skip
            g["ok"] = bool(g["gates_ok"] and g["ppc_ok"] and g.get("sens_ok", True))
        diags += [g2, g3]
        r, s = score_refit(c2, c3 if g3["ok"] else None, d.index, tgt, as_of, matrices)
        rows += r
        sides += s
        print(f"  {as_of:%Y-%m-%d}: {len(d.y)} train rows, {tgt.height // 2} matches; C2 rhat "
              f"{g2['rhat']:.3f}, C3 rhat {g3['rhat']:.3f} ok {g3['ok']}, delta "
              + ", ".join(f"{x:+.2f}" for x in g3["delta"]), flush=True)  # fmt: skip
        if on_refit is not None:
            on_refit(pl.DataFrame(rows), pl.DataFrame(sides), diags)
    return pl.DataFrame(rows), pl.DataFrame(sides), diags


# ---------------------------------------------------------------------------------- CLI


def table_key(digest: str) -> str:
    return f"features/cards_dep/v1/{digest}/table.parquet"


def build_table(store: Any) -> str:
    """Locally (reads the database): P3b-3's dev cards table with each side's own margin."""
    import hashlib

    from adatta.db.session import get_session
    from adatta.eval import harness
    from adatta.features import cards as fc

    with get_session() as session:
        table, _ = fc.load(session, store)
        cfg = harness.load_config()
        ids = [int(x) for ids in cfg.bundles.values() for x in ids]
        matches, _ = harness.load_matches(session, ids)
    t = with_margin(table, matches)
    buf = io.BytesIO()
    t.write_parquet(buf, compression="zstd")
    h = hashlib.sha256(buf.getvalue()).hexdigest()[:16]
    store.put(table_key(h), buf.getvalue())
    store.put("features/cards_dep/v1/latest", h.encode())
    print(f"cards_dep table {h}: {t.height} rows, {table.height - t.height} without a 90' score")
    return h


def load_table(store: Any, ref: str = "latest") -> tuple[pl.DataFrame, str]:
    h = store.get("features/cards_dep/v1/latest").decode() if ref == "latest" else ref
    return pl.read_parquet(io.BytesIO(store.get(table_key(h)))), h


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    return buf.getvalue()


def collect(store: Any, run: str, parts: int, bundles: Sequence[str],
            seasons: Sequence[int]) -> tuple[pl.DataFrame, pl.DataFrame,
                                             list[dict[str, Any]]]:  # fmt: skip
    """Every bundle x season x part of a run; a missing part is an error."""
    rows, sides, diags = [], [], []
    for b in bundles:
        for season in seasons:
            for i in range(parts):
                key = f"{PREFIX}/parts/{run}/{b}_{season}_{i}of{parts}"
                got = mc_try_get(store, f"{key}.parquet")
                if got is None:
                    raise SystemExit(f"missing part {b} {season} {i}/{parts} of run {run}")
                rows.append(pl.read_parquet(io.BytesIO(got)))
                sides.append(pl.read_parquet(io.BytesIO(store.get(f"{key}_sides.parquet"))))
                diags += json.loads(store.get(f"{key}.json"))["diags"]
    return pl.concat(rows, how="diagonal"), pl.concat(sides, how="diagonal"), diags


def assemble(store: Any, run: str, parts: int, bundles: Sequence[str],
             seasons: Sequence[int]) -> str:  # fmt: skip
    from adatta.eval import cards_dep as ecd

    if any(s not in mc.DEV for s in seasons):
        raise ValueError(f"seasons {seasons}: dev seasons only")
    rows, sides, diags = collect(store, run, parts, bundles, seasons)
    v = ecd.gate(rows, diags)
    store.put(f"{PREFIX}/reports/{run}/gate.json", json.dumps(v, default=str).encode())
    store.put(f"{PREFIX}/reports/{run}/sides.parquet", _parquet(sides))
    return ecd.markdown(v, run)


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    p = argparse.ArgumentParser(prog="python -m adatta.model.cards_dep")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table")
    r = sub.add_parser("run")
    r.add_argument("--bundle", required=True)
    r.add_argument("--season", type=int, required=True)
    r.add_argument("--part", default="0/1")
    r.add_argument("--upload", required=True)
    r.add_argument("--table", default="latest")
    a = sub.add_parser("assemble")
    a.add_argument("--fetch", required=True)
    a.add_argument("--parts", type=int, default=3)
    a.add_argument("--bundles", default="england,spain,italy,germany,france")
    a.add_argument("--seasons", default="2019,2020,2021,2022,2023")
    args = p.parse_args(argv)
    store = make_store(get_settings())
    if args.cmd == "table":
        build_table(store)
        return
    if args.cmd == "assemble":
        print(assemble(store, args.fetch, args.parts, args.bundles.split(","),
                       [int(x) for x in args.seasons.split(",")]))  # fmt: skip
        return
    table, digest = load_table(store, args.table)
    i, n = (int(x) for x in args.part.split("/"))
    key = f"{PREFIX}/parts/{args.upload}/{args.bundle}_{args.season}_{i}of{n}"

    def save(rows: pl.DataFrame, sides: pl.DataFrame, diags: list[dict[str, Any]]) -> None:
        store.put(f"{key}.parquet", _parquet(rows))
        store.put(f"{key}_sides.parquet", _parquet(sides))
        store.put(f"{key}.json", json.dumps({"table": digest, "diags": diags},
                                            default=str).encode())  # fmt: skip

    rows, sides, diags = run_part(table, args.bundle, args.season, (i, n), store, save)
    save(rows, sides, diags)
    print(f"{args.bundle} {args.season} {i}/{n}: {rows.height} matches, {len(diags)} fits")


if __name__ == "__main__":
    main()
