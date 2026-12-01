"""D83 (docs/PHASE3B_TASKS.md P3b-4a): corners' stale terms shrunk at prediction.

P3b-4's dev gate failed on calibration alone (run 46542597342): the forecasts were too
spread, mostly from team pace and the season level. The fitted model is unchanged; each
draw's expected total becomes

    log mu_T = c_l + lam_s * delta[l, s] + lam_p * (p[home] + p[away])

(lam = 1 is P3b-4's K1; K0 has no pace, so only lam_s acts on it). The split is unchanged.

- Inputs: the `draws` stage of corners.yml (K0 and K1 refitted as run 46542597342, each
  refit's thinned draws kept). A refit serves K1 if K1 passed (b), else K0, else B_clim
  (P3b-4's fallback); K1's prior sensitivity is read from the base run.
- Fit: lam_s and lam_p by maximum likelihood of the observed totals on dev 2019-2021, with
  profile 95% intervals; and, for the cross-fitted check, on 2022-2023.
- Checks (all must pass), on 2022-2023 unless stated:
  1. O/U 8.5, 9.5, 10.5 ECE within the noise floor + 0.005, on 2022-2023 and on the whole
     dev window cross-fitted (each half scored with the other half's lam);
  2. total-corners RPS no worse than unshrunk K1: lower on the point estimate, paired 95%
     upper bound below +0.10%;
  3. better than B_clim: total-corners RPS and O/U 9.5 log loss, upper bound below 0;
  4. no league worse than B_clim by more than 1.0%, nor than K0 (P3b-4's check 5);
  5. lam_p's or lam_s's interval (the 2019-2021 fit) excludes 1.
- Reported: the calibration slopes and their split (league, season, the rest), corner 1X2
  and team O/U 4.5 ECE, both fits' lam, and the inputs check (lam = 1 against the rows the
  draws run scored).

Local, from R2: python -m adatta.eval.corners_shrink --fetch RUN --parts 3
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln

from adatta.eval import corners as ek
from adatta.eval import knockout as kb
from adatta.model import corners as mk

Arr = mk.Arr
BASE_RUN = "46542597342"  # P3b-4's dev run (its prior sensitivity)
FIT, CHECK = (2019, 2020, 2021), (2022, 2023)
BOUNDS = (0.0, 2.0)
NONINF = 0.0010  # check 2: the paired upper bound, relative
CHI2_95 = 3.841458820694124
REPORTS = Path("reports/corners_shrink")


@dataclass
class Refit:
    """One refit's served variant and its targets' parts (rows, D)."""

    bundle: str
    season: int
    as_of: datetime
    variant: str  # "K1" or "K0"
    parts: mk.Parts
    phi: Arr
    omega: Arr
    targets: pl.DataFrame  # match_id, league_id, season, ch, ca

    @property
    def y(self) -> Arr:
        return np.asarray((self.targets["ch"] + self.targets["ca"]).to_numpy(), dtype=float)


def served(
    diags: list[dict[str, Any]], base: list[dict[str, Any]], as_of: str, top: str = "K1"
) -> str:
    """One part's refit: `top` if it passed (b), K1's prior sensitivity read from the base
    run; else the next simpler variant; down to B_clim (P3b-4's fallback, per refit)."""
    sens = {g["variant"]: g.get("sens_ok", True) for g in base if g["as_of"] == as_of}
    for v in ("K1", "K0")[("K1", "K0").index(top) :]:
        g = next((g for g in diags if g["variant"] == v and g["as_of"] == as_of), None)
        if g is not None and g["ok"] and sens.get(v, True):
            return v
    return "B_clim"


def ref(rows: pl.DataFrame, serving: pl.DataFrame, path: str) -> pl.DataFrame:
    """The scored rows a path serves: `path` "k1" (K1, else K0, else B_clim) or "k0"."""
    pick = serving.select("match_id", "as_of", pl.col(path).alias("model"))
    return rows.join(pick, on=["match_id", "as_of", "model"])


def log_mu(r: Refit, lam: tuple[float, float]) -> Arr:
    q = r.parts
    out = q.league + lam[0] * q.season
    return np.asarray(out + lam[1] * q.pace if r.variant == "K1" else out)


def loglik(refits: Sequence[Refit], lam: tuple[float, float]) -> float:
    """Sum over targets of log (mean over draws of NB(total | mu, phi))."""
    tot = 0.0
    for r in refits:
        mu, f, y = np.exp(log_mu(r, lam)), r.phi[None, :], r.y[:, None]
        lp = (
            gammaln(y + f)
            - gammaln(f)
            - gammaln(y + 1)
            + f * np.log(f / (f + mu))
            + y * np.log(mu / (f + mu))
        )
        m = lp.max(axis=1, keepdims=True)
        tot += float(np.sum(m[:, 0] + np.log(np.mean(np.exp(lp - m), axis=1))))
    return tot


def fit(refits: Sequence[Refit]) -> dict[str, Any]:
    """lam by maximum likelihood, with profile 95% intervals."""
    res = minimize(  # type: ignore[call-overload]
        lambda x: -loglik(refits, (float(x[0]), float(x[1]))),
        np.array([1.0, 1.0]),
        method="L-BFGS-B",
        bounds=[BOUNDS, BOUNDS],
    )
    best, top = (float(res.x[0]), float(res.x[1])), -float(res.fun)

    def profile(i: int, x: float) -> float:
        def neg(o: float) -> float:
            lam = (x, o) if i == 0 else (o, x)
            return -loglik(refits, lam)

        return -float(minimize_scalar(neg, bounds=BOUNDS, method="bounded").fun)

    out: dict[str, Any] = {
        "lam_s": best[0],
        "lam_p": best[1],
        "loglik": top,
        "n": int(sum(r.targets.height for r in refits)),
    }
    for i, name in enumerate(("lam_s", "lam_p")):

        def gap(x: float, i: int = i) -> float:
            return 2 * (top - profile(i, x)) - CHI2_95

        lo = BOUNDS[0] if gap(BOUNDS[0]) < 0 else brentq(gap, BOUNDS[0], best[i], xtol=1e-4)
        hi = BOUNDS[1] if gap(BOUNDS[1]) < 0 else brentq(gap, best[i], BOUNDS[1], xtol=1e-4)
        out[f"{name}_ci"] = (float(lo), float(hi))
    return out


def _score_refit(args: tuple[Refit, tuple[float, float], str]) -> list[dict[str, Any]]:
    r, lam, model = args
    lm = log_mu(r, lam)
    post = {"phi": r.phi, "omega": r.omega}
    out = []
    for i, t in enumerate(r.targets.iter_rows(named=True)):
        j = mk.match_joint(lm[i], r.parts.lp[i], post)
        out.append(
            {
                "match_id": int(t["match_id"]),
                "league_id": int(t["league_id"]),
                "season": int(t["season"]),
                "as_of": r.as_of,
                "ch": int(t["ch"]),
                "ca": int(t["ca"]),
                "model": model,
                "served": r.variant,
                **mk.score(j, int(t["ch"]), int(t["ca"])),
            }
        )
    return out


def predict(
    refits: Sequence[Refit], lam: tuple[float, float], model: str = "S", workers: int | None = None
) -> pl.DataFrame:
    jobs = [(r, lam, model) for r in refits]
    if workers == 1:
        rows = [x for j in jobs for x in _score_refit(j)]
    else:
        with ProcessPoolExecutor(workers) as ex:
            rows = [x for part in ex.map(_score_refit, jobs, chunksize=4) for x in part]
    return pl.DataFrame(rows)


# ----------------------------------------------------------------------------- checks


def slope(p: Arr, y: Arr) -> float:
    """The calibration slope: logistic regression of the outcome on the log-odds."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.column_stack([np.ones_like(z), z])

    def nll(b: Arr) -> float:
        e = X @ b
        return float(-np.sum(y * e - np.logaddexp(0, e)))

    return float(minimize(nll, np.array([0.0, 1.0]), method="BFGS").x[1])


def split_slopes(rows: pl.DataFrame, line: float = 9.5) -> dict[str, float]:
    """The O/U line's slope split into the league mean, the season within the league and
    the rest (the within league-season spread: team pace and the level's updates)."""
    r = rows.with_columns(
        o=((pl.col("ch") + pl.col("ca")) > line).cast(pl.Float64),
        z=pl.col(f"p_over_{line}").clip(1e-6, 1 - 1e-6).pipe(lambda p: (p / (1 - p)).log()),
    ).with_columns(
        zb=pl.col("z").mean().over("league_id", "season"), zl=pl.col("z").mean().over("league_id")
    )
    X = np.column_stack(
        [
            np.ones(r.height),
            r["zl"].to_numpy(),
            (r["zb"] - r["zl"]).to_numpy(),
            (r["z"] - r["zb"]).to_numpy(),
        ]
    )
    y = r["o"].to_numpy()

    def nll(b: Arr) -> float:
        e = X @ b
        return float(-np.sum(y * e - np.logaddexp(0, e)))

    b = minimize(nll, np.array([0.0, 1.0, 1.0, 1.0]), method="BFGS").x
    return {"league": float(b[1]), "season": float(b[2]), "within": float(b[3])}


def reported_ece(rows: pl.DataFrame) -> dict[str, dict[str, float]]:
    ch, ca = rows["ch"].to_numpy(), rows["ca"].to_numpy()
    ev = {
        "1X2 home": (rows["p_h"], ch > ca),
        "1X2 draw": (rows["p_d"], ch == ca),
        "1X2 away": (rows["p_a"], ch < ca),
        "home O/U 4.5": (rows["p_home_4.5"], ch > 4.5),
        "away O/U 4.5": (rows["p_away_4.5"], ca > 4.5),
    }
    out = {}
    for k, (p, y) in ev.items():
        pa = p.to_numpy()
        out[k] = {"ece": kb.ece(pa, y.astype(float)), "noise_floor": kb.ece_null(pa)}
    return out


def check(
    s_cross: pl.DataFrame,
    base_rows: pl.DataFrame,
    serving: pl.DataFrame,
    fit_a: dict[str, Any],
    fit_b: dict[str, Any],
) -> dict[str, Any]:
    """D83's checks. `s_cross`: the served rows of the whole dev window, shrunk with the
    other half's lam (B_clim where no variant passed (b)), so 2022-2023's are shrunk with
    2019-2021's lam; `base_rows`: the draws run's rows (B_clim, K0 and K1 at lam = 1)."""
    chk = pl.col("season").is_in(list(CHECK))
    clim = base_rows.filter((pl.col("model") == "B_clim") & chk)
    k1 = ref(base_rows, serving, "k1").filter(chk)
    k0 = ref(base_rows, serving, "k0").filter(chk)
    s = s_cross.filter(chk)
    out: dict[str, Any] = {
        "n_check": s.height,
        "n_cross": s_cross.height,
        "fit_2019_2021": fit_a,
        "fit_2022_2023": fit_b,
    }
    c1a, c1b = ek.calibration(s), ek.calibration(s_cross)
    out["c1"] = {
        "check": c1a,
        "cross": c1b,
        "passes": all(x["pass"] for x in (*c1a.values(), *c1b.values())),
    }
    r2 = ek.paired(s, k1, "rps_total")
    hi_rel = r2["hi"] / float(k1["rps_total"].mean())  # type: ignore[arg-type]
    out["c2"] = {**r2, "hi_rel": hi_rel, "passes": r2["diff"] < 0 and hi_rel < NONINF}
    c3 = {m: ek.paired(s, clim, m) for m in ("rps_total", "ll_over_9.5")}
    out["c3"] = {**c3, "passes": all(x["hi"] < 0 for x in c3.values())}
    seg = []
    for (lg,), g in sorted(s.group_by(["league_id"]), key=lambda x: int(x[0][0])):
        ids = g.select("match_id")
        seg.append(
            {
                "league": int(lg),
                "vs_clim": ek.paired(g, clim.join(ids, on="match_id"), "rps_total")["rel"],
                "vs_k0": ek.paired(g, k0.join(ids, on="match_id"), "rps_total")["rel"],
            }
        )
    out["c4"] = {
        "leagues": seg,
        "passes": all(x["vs_clim"] <= ek.SEGMENT_MAX and x["vs_k0"] <= ek.SEGMENT_MAX for x in seg),
    }
    out["c5"] = {
        "passes": not (fit_a["lam_s_ci"][0] <= 1 <= fit_a["lam_s_ci"][1])
        or not (fit_a["lam_p_ci"][0] <= 1 <= fit_a["lam_p_ci"][1])
    }
    out["passed"] = all(out[k]["passes"] for k in ("c1", "c2", "c3", "c4", "c5"))
    y = (s["ch"] + s["ca"]).to_numpy()
    yk = (k1["ch"] + k1["ca"]).to_numpy()
    yc = (s_cross["ch"] + s_cross["ca"]).to_numpy()
    out["slopes"] = {
        str(x): {
            "shrunk": slope(s[f"p_over_{x}"].to_numpy(), (y > x).astype(float)),
            "K1": slope(k1[f"p_over_{x}"].to_numpy(), (yk > x).astype(float)),
            "cross": slope(s_cross[f"p_over_{x}"].to_numpy(), (yc > x).astype(float)),
        }
        for x in ek.LINES
    }
    out["split"] = {"shrunk": split_slopes(s), "K1": split_slopes(k1)}
    out["ece_reported"] = reported_ece(s)
    out["scores"] = {
        k: {
            m: float(np.mean(d[m].to_numpy()))
            for m in ("rps_total", "logs_total", "ll_over_9.5", "ll_1x2")
        }
        for k, d in (("B_clim", clim), ("K0", k0), ("K1", k1), ("shrunk", s))
    }
    return out


def _pct(r: dict[str, float]) -> str:
    return (
        f"{r['rel']:+.2%} (diff {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], n {int(r['n'])})"
    )


def _ok(x: bool) -> str:
    return "pass" if x else "FAIL"


def markdown(v: dict[str, Any], run: str, inputs: dict[str, float]) -> str:
    """Metrics only."""
    a, b = v["fit_2019_2021"], v["fit_2022_2023"]

    def lam(f: dict[str, Any]) -> str:
        return (
            f"lam_s {f['lam_s']:.3f} [{f['lam_s_ci'][0]:.3f}, {f['lam_s_ci'][1]:.3f}], "
            f"lam_p {f['lam_p']:.3f} [{f['lam_p_ci'][0]:.3f}, {f['lam_p_ci'][1]:.3f}] "
            f"({f['n']} matches)"
        )

    ln = [
        f"# D83 corners shrink on dev, draws run {run}",
        "",
        f"**Dev check: {'PASS' if v['passed'] else 'FAIL'}** ({v['n_check']} matches "
        f"2022-2023; {v['n_cross']} cross-fitted)",
        "",
        f"- Fit 2019-2021: {lam(a)}",
        f"- Fit 2022-2023 (cross-fit only): {lam(b)}",
    ]
    for k in ("check", "cross"):
        ln.append(
            f"- 1 ECE (floor + 0.005), {'2022-2023' if k == 'check' else 'cross-fitted'}: "
            + "; ".join(
                f"O/U {x} {e['ece']:.4f} ({e['noise_floor'] + ek.ECE_MARGIN:.4f})"
                for x, e in v["c1"][k].items()
            )
        )
    ln.append(f"- 1: {_ok(v['c1']['passes'])}")
    ln.append(f"- 2 shrunk vs K1, total-corners RPS: {_pct(v['c2'])}: {_ok(v['c2']['passes'])}")
    for m in ("rps_total", "ll_over_9.5"):
        ln.append(f"- 3 shrunk vs B_clim, {m}: {_pct(v['c3'][m])}")
    ln.append(f"- 3: {_ok(v['c3']['passes'])}")
    ln.append(
        "- 4 by league, RPS vs B_clim / vs K0: "
        + "; ".join(
            f"{s['league']} {s['vs_clim']:+.2%} / {s['vs_k0']:+.2%}" for s in v["c4"]["leagues"]
        )
        + f": {_ok(v['c4']['passes'])}"
    )
    ln.append(f"- 5 an interval excludes 1: {_ok(v['c5']['passes'])}")
    ln += ["", "Reported:"]
    ln.append(
        "- slopes (shrunk / K1 / cross-fitted): "
        + "; ".join(
            f"O/U {x} {s['shrunk']:.2f} / {s['K1']:.2f} / {s['cross']:.2f}"
            for x, s in v["slopes"].items()
        )
    )
    for k, s in v["split"].items():
        ln.append(
            f"- O/U 9.5 slope split, {k}: league {s['league']:.2f}, season "
            f"{s['season']:.2f}, within {s['within']:.2f}"
        )
    ln.append(
        "- ECE (floor): "
        + "; ".join(
            f"{k} {e['ece']:.4f} ({e['noise_floor']:.4f})" for k, e in v["ece_reported"].items()
        )
    )
    for k, s in v["scores"].items():
        ln.append(f"- {k}: " + ", ".join(f"{m} {x:.4f}" for m, x in s.items()))
    ln.append(
        "- inputs: K1 at lam = 1 against the draws run's rows, largest |diff| "
        f"rps_total {inputs['rps_total']:.2e}, p_over_9.5 {inputs['p_over_9.5']:.2e} "
        f"({int(inputs['n'])} matches); the draws run's K1 mean RPS "
        f"{inputs['draws_k1']:.4f} against the base run's {inputs['base_k1']:.4f}"
    )
    return "\n".join(ln) + "\n"


# ------------------------------------------------------------------------------ input


def load(
    store: Any, run: str, bundles: Sequence[str], n: int, table: pl.DataFrame
) -> tuple[list[Refit], pl.DataFrame, pl.DataFrame]:
    """The draws run's served refits (K1 or K0), its rows and the serving table (match_id,
    as_of, k1, k0: the variant each path serves, per bundle and refit)."""
    refits: list[Refit] = []
    rows, serving = [], []
    for b in bundles:
        for s in mk.DEV:
            plans = mk.plan(table, b, s)
            for i in range(n):
                key = mk.part_key(b, s, (i, n))
                rows.append(
                    pl.read_parquet(io.BytesIO(store.get(f"{mk.PREFIX}/parts/{run}/{key}.parquet")))
                )
                dg = json.loads(store.get(f"{mk.PREFIX}/parts/{run}/{key}.json"))["diags"]
                base = json.loads(store.get(f"{mk.PREFIX}/parts/{BASE_RUN}/{key}.json"))["diags"]
                posts, index = mk.unpack_posts(
                    store.get(f"{mk.PREFIX}/parts/{run}/{key}.draws.npz")
                )
                for as_of, tgt, _ in plans[i::n]:
                    a = as_of.isoformat()
                    v = served(dg, base, a)
                    serving += [
                        {
                            "match_id": int(m),
                            "as_of": as_of,
                            "k1": v,
                            "k0": served(dg, base, a, "K0"),
                        }
                        for m in tgt["match_id"]
                    ]
                    if v == "B_clim":
                        continue
                    post = posts[(a, v)]
                    refits.append(
                        Refit(
                            bundle=b,
                            season=s,
                            as_of=as_of,
                            variant=v,
                            parts=mk.target_parts(post, index[a], tgt),
                            phi=post["phi"],
                            omega=post["omega"],
                            targets=tgt.select("match_id", "league_id", "season", "ch", "ca"),
                        )
                    )
    sv = pl.DataFrame(serving).with_columns(pl.col("as_of").cast(pl.Datetime("us", "UTC")))
    return refits, pl.concat(rows, how="diagonal"), sv


def inputs_check(
    refits: Sequence[Refit], rows: pl.DataFrame, base_k1: float, serving: pl.DataFrame, k: int = 40
) -> dict[str, float]:
    """K1 at lam = 1 from the stored draws against the rows the draws run scored."""
    sample = [r for r in refits if r.variant == "K1"][:: max(1, len(refits) // k)]
    mine = predict(sample, (1.0, 1.0), "K1", workers=1).with_columns(
        pl.col("as_of").cast(pl.Datetime("us", "UTC"))
    )
    theirs = rows.filter(pl.col("model") == "K1").join(
        mine.select("match_id", "as_of"), on=["match_id", "as_of"]
    )
    j = mine.join(theirs, on=["match_id", "as_of"], suffix="_r")
    return {
        "n": float(j.height),
        "rps_total": float(
            np.max(np.abs(j["rps_total"].to_numpy() - j["rps_total_r"].to_numpy()), initial=0.0)
        ),
        "p_over_9.5": float(
            np.max(np.abs(j["p_over_9.5"].to_numpy() - j["p_over_9.5_r"].to_numpy()), initial=0.0)
        ),
        "draws_k1": float(ref(rows, serving, "k1")["rps_total"].mean() or 0.0),  # type: ignore[arg-type]
        "base_k1": base_k1,
    }


def main(argv: list[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import harness
    from adatta.features import corners as fk

    p = argparse.ArgumentParser(prog="python -m adatta.eval.corners_shrink")
    p.add_argument("--fetch", required=True, help="the corners.yml draws run id")
    p.add_argument("--parts", type=int, default=3)
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args(argv)
    store = make_store(get_settings())
    bundles = list(harness.load_config().bundles)
    first = mk.part_key(bundles[0], mk.DEV[0], (0, args.parts))
    digest = json.loads(store.get(f"{mk.PREFIX}/parts/{args.fetch}/{first}.json"))["table"]
    table, _, _ = fk.load_table(store, digest)
    refits, rows, serving = load(store, args.fetch, bundles, args.parts, table)
    gate = json.loads(store.get(f"{mk.PREFIX}/reports/{BASE_RUN}/gate.json"))
    inputs = inputs_check(refits, rows, float(gate["scores"]["K1"]["rps_total"]), serving)
    early = [r for r in refits if r.season in FIT]
    late = [r for r in refits if r.season in CHECK]
    fit_a, fit_b = fit(early), fit(late)
    lam_a = (fit_a["lam_s"], fit_a["lam_p"])
    lam_b = (fit_b["lam_s"], fit_b["lam_p"])
    shrunk = pl.concat(
        [predict(late, lam_a, workers=args.workers), predict(early, lam_b, workers=args.workers)]
    ).drop("served")
    shrunk = shrunk.with_columns(pl.col("as_of").cast(pl.Datetime("us", "UTC")))
    fallback = ref(rows, serving, "k1").filter(pl.col("model") == "B_clim")
    s_cross = pl.concat([shrunk, fallback.select(shrunk.columns)])
    v = check(s_cross, rows, serving, fit_a, fit_b)
    md = markdown(v, args.fetch, inputs)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{args.fetch}.json").write_text(
        json.dumps({**v, "inputs": inputs}, default=str, indent=1)
    )
    (REPORTS / f"{args.fetch}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
