"""D82's dev check (docs/PHASE1B_TASKS.md section 9): the dispersion tilt fitted on dev
2019-2021 and checked on 2022-2023, against the production model's own forecasts.

- **Fit:** δ_home and δ_away by maximum likelihood of the observed 90' scores on 2019-2021,
  from P3-1b's stored posterior-mean matrices (`half/matrix/local-7d419a7`), with a profile
  95% interval each. The fit tilts the posterior-mean matrix: tilting every draw for every
  candidate δ would cost hours and only moves the fitted value slightly; the check below
  uses the per-draw tilt, exactly as it would be served.
- **Check, on 2022-2023 (not used by the fit):** each target's per-draw rates rebuilt from
  the production weekly run's fit cache (run 43421580602, its stored config hash), its 1X2
  equal to the run's stored one to 1e-9 (as P3b-1's `matrices` stage). Production's
  forecast is the mean of its per-draw markets; the challenger's the mean of the per-draw
  tilted markets. Checks 1-5 of the acceptance.

    python -m adatta.eval.dispersion rates --bundle england --season 2022   # per-draw inputs
    python -m adatta.eval.dispersion dev                                     # fit and check
Match-level inputs stay in data/dispersion/ (git-ignored); the verdict is metrics only.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import optimize

from adatta.eval import half_split as hs
from adatta.eval import harness, metrics, phase2
from adatta.sim import tilt

Arr = NDArray[np.float64]
FIT_SEASONS, CHECK_SEASONS = (2019, 2020, 2021), (2022, 2023)
DATA = Path("data/dispersion")
OUT = Path("reports/dispersion")
MARGIN, ECE_MARGIN, SEGMENT_FLOOR, DISP_TOL = 0.0010, 0.005, 0.010, 0.02
Z = 1.959963984540054


# ------------------------------------------------------------------------------------ fit


def fit_frame(run: str = "local-7d419a7") -> pl.DataFrame:
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings

    cfg, store = harness.load_config(), make_store(get_settings())
    parts = []
    for b in cfg.bundles:
        for s in FIT_SEASONS:
            raw = try_get(store, hs.matrix_key(run, b, s))
            if raw is None:
                raise SystemExit(f"dev matrices {b} {s} missing")
            parts.append(pl.read_parquet(io.BytesIO(raw)).select("hg", "ag", "matrix"))
    return pl.concat(parts)


def fit(frame: pl.DataFrame) -> dict[str, Any]:
    """Maximum likelihood (δ ≥ 0) and each δ's profile 95% interval."""
    n = int(round(np.sqrt(len(frame["matrix"][0]))))
    mats = np.array(frame["matrix"].to_list()).reshape(-1, n, n)
    hg, ag = frame["hg"].to_numpy(), frame["ag"].to_numpy()

    def nll(x: Arr) -> float:
        return -tilt.log_likelihood(mats, hg, ag, max(x[0], 0.0), max(x[1], 0.0))

    best = optimize.minimize(
        nll, np.array([0.05, 0.05]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3}
    )
    dh, da = (max(float(v), 0.0) for v in best.x)
    top = -nll(np.array([dh, da]))
    base = -nll(np.array([0.0, 0.0]))

    def profile(side: int) -> tuple[float, float]:
        crit = top - 1.920729  # chi-square(1) 95% / 2

        def other_best(v: float) -> float:
            f = (
                (lambda y: nll(np.array([v, y])))
                if side == 0
                else (lambda y: nll(np.array([y, v])))
            )
            r = optimize.minimize_scalar(f, bounds=(0.0, 1.0), method="bounded")
            return -float(r.fun) - crit

        centre = (dh, da)[side]
        lo = (
            0.0
            if other_best(0.0) >= 0
            else optimize.brentq(other_best, 0.0, centre)
            if centre > 0
            else 0.0
        )
        hi = optimize.brentq(other_best, centre, centre + 1.0)
        return float(lo), float(hi)

    return {
        "delta_home": dh,
        "delta_away": da,
        "loglik": top,
        "loglik_zero": base,
        "lr": 2 * (top - base),
        "n": int(len(hg)),
        "ci_home": profile(0),
        "ci_away": profile(1),
    }


# --------------------------------------------------------------------- per-draw inputs


def rates(bundle: str, season: int) -> pl.DataFrame:
    """2022-2023 targets of one bundle-season: per-draw rates, rho and kappa from the
    production run's cached fits, each target's 1X2 equal to the run's stored one."""
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.model import backtest as bt
    from adatta.model import team_strength as ts

    if season not in CHECK_SEASONS:
        raise SystemExit(f"season {season} is not a check season {CHECK_SEASONS}")
    cfg, store = harness.load_config(), make_store(get_settings())
    P = bt.production_spec(cfg)
    got = bt.fetch_part(store, f"{hs.FT_RUN}/{P.model_name}_{bundle}_{season}.parquet")
    ref = pl.concat([pl.read_parquet(io.BytesIO(b)) for _, b in got], how="diagonal_relaxed")
    h = str(ref["config_hash"].unique().to_list()[0])
    want = {
        (int(a), b): (float(x), float(y))
        for a, b, x, y in ref.select("match_id", "as_of", "p_home", "p_draw").iter_rows()
    }
    leagues = cfg.bundles[bundle]
    df = bt._load(leagues)
    plan = harness.refit_plan(df, cfg, [season], P.every_days, None, P.grid)
    rows = []
    for as_of, tgt, _ in plan:
        cached = try_get(store, bt.cache_key(h, bundle, as_of))
        if cached is None:
            raise SystemExit(f"fit {bundle} {as_of:%Y-%m-%d} of {h} is not cached")
        draws, _ = bt.decode(cached)
        fd = ts.prepare(df, leagues, as_of, cfg.lookback_days, cfg.result_available_after_hours)
        targets = df[tgt]
        scored = bt.score_targets(draws, fd, targets, cfg.max_goals, exact=True)
        for r, s in zip(targets.iter_rows(named=True), scored, strict=True):
            w = want.get((int(r["match_id"]), as_of))
            if w is None or max(abs(w[0] - s["p_home"]), abs(w[1] - s["p_draw"])) > 1e-9:
                raise SystemExit(
                    f"{bundle} {season}: target {r['match_id']} differs from run {hs.FT_RUN}"
                )
            rows.append(
                {
                    "match_id": int(r["match_id"]),
                    "bundle": bundle,
                    "season": season,
                    "hg": int(r["hg"]),
                    "ag": int(r["ag"]),
                    "lam": s["draws_lam"],
                    "mu": s["draws_mu"],
                    "rho": s["draws_rho"],
                    "kappa": s["draws_kappa"],
                }
            )
    out = pl.DataFrame(rows)
    DATA.mkdir(parents=True, exist_ok=True)
    out.write_parquet(DATA / f"rates_{bundle}_{season}.parquet")
    return out


# ------------------------------------------------------------------------------- check


def _forecasts(r: dict[str, Any], dh: float, da: float, max_goals: int) -> tuple[Arr, Arr]:
    """(production, tilted) posterior-mean matrices: each the mean over draws."""
    from adatta.sim import serve

    m = serve.score_matrices(
        np.asarray(r["lam"]),
        np.asarray(r["mu"]),
        np.asarray(r["rho"]),
        np.asarray(r["kappa"]),
        max_goals,
    )
    return m.mean(axis=0), tilt.tilt(m, dh, da).mean(axis=0)


def _paired(a: Arr, b: Arr) -> dict[str, float]:
    d = a - b
    mean, half = float(d.mean()), float(Z * d.std(ddof=1) / np.sqrt(len(d)))
    base = float(b.mean())
    return {
        "diff": mean,
        "hi": mean + half,
        "lo": mean - half,
        "rel": mean / base,
        "rel_hi": (mean + half) / base,
    }


def check(frame: pl.DataFrame, dh: float, da: float, max_goals: int) -> dict[str, Any]:
    prod, chal, hg, ag, bundle = [], [], [], [], []
    for r in frame.iter_rows(named=True):
        a, b = _forecasts(r, dh, da, max_goals)
        prod.append(a)
        chal.append(b)
        hg.append(r["hg"])
        ag.append(r["ag"])
        bundle.append(r["bundle"])
    P, C = np.array(prod), np.array(chal)
    hg_, ag_ = np.array(hg), np.array(ag)
    seg = np.array(bundle)

    def scores(M: Arr) -> dict[str, Arr]:
        out: dict[str, list[float]] = {
            k: [] for k in ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "total:crps")
        }
        p1, pou = [], []
        for m, h, a in zip(M, hg_, ag_, strict=True):
            mk = metrics.markets(m)
            s = metrics.score_markets(mk, int(h), int(a))
            for k in out:
                out[k].append(s[k])
            p1.append(mk["1X2"])
            pou.append(mk["OU2.5"][0])
        res = {k: np.array(v) for k, v in out.items()}
        res["p1x2"], res["pou"] = np.array(p1), np.array(pou)
        return res

    sp, sc_ = scores(P), scores(C)
    res: dict[str, Any] = {"n": int(len(hg_)), "delta_home": dh, "delta_away": da}
    res["scores"] = {
        k: _paired(sc_[k], sp[k])
        for k in ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "total:crps")
    }
    y = np.where(hg_ > ag_, 0, np.where(hg_ == ag_, 1, 2))
    ece = {}
    for j, name in enumerate(("home", "draw", "away")):
        ece[name] = phase2.ece(sc_["p1x2"][:, j], (y == j).astype(float)) - phase2.ece(
            sp["p1x2"][:, j], (y == j).astype(float)
        )
    ece["over2.5"] = phase2.ece(sc_["pou"], (hg_ + ag_ > 2).astype(float)) - phase2.ece(
        sp["pou"], (hg_ + ag_ > 2).astype(float)
    )
    res["ece_diff"] = ece
    k = np.arange(P.shape[1])

    def disp(M: Arr, g: Arr, axis: int) -> tuple[float, float]:
        pm = M.sum(axis=axis)
        e = pm @ k
        v = pm @ k**2 - e**2
        return float(v.mean() / e.mean()), float(((g - e) ** 2).mean() / e.mean())

    res["dispersion"] = {
        "home": dict(zip(("tilted", "observed"), disp(C, hg_, 2), strict=True)),
        "home_production": disp(P, hg_, 2)[0],
        "away": dict(zip(("tilted", "observed"), disp(C, ag_, 1), strict=True)),
        "away_production": disp(P, ag_, 1)[0],
    }
    ii, jj = np.indices(P.shape[1:])
    tails = {
        "home scores 0": (ii == 0, hg_ == 0),
        "home by 2+": (ii - jj >= 2, hg_ - ag_ >= 2),
        "home by 1": (ii - jj == 1, hg_ - ag_ == 1),
        "total 0-1": (ii + jj <= 1, hg_ + ag_ <= 1),
    }
    res["tails"] = {}
    for name, (mask, hit) in tails.items():
        obs = float(hit.mean())
        half = Z * np.sqrt(obs * (1 - obs) / len(hit))
        pc, pp = float(C[:, mask].sum(axis=1).mean()), float(P[:, mask].sum(axis=1).mean())
        res["tails"][name] = {
            "tilted": pc,
            "production": pp,
            "observed": obs,
            "pass": bool(abs(pc - obs) <= half),
        }
    res["segments"] = {}
    for s in np.unique(seg):
        r = seg == s
        res["segments"][str(s)] = _paired(sc_["total:crps"][r], sp["total:crps"][r])
    sc = res["scores"]
    checks = {
        "1 route 2T: total CRPS and O/U 2.5 better, upper bound < +0.10%": all(
            sc[m]["diff"] < 0 and sc[m]["rel_hi"] < MARGIN for m in ("total:crps", "OU2.5:log_loss")
        ),
        "1 route 2T: 1X2 log loss and RPS no worse": all(
            sc[m]["diff"] <= 0 for m in ("1X2:log_loss", "1X2:rps")
        ),
        "1 route 2T: ECE within +0.005": all(v <= ECE_MARGIN for v in ece.values()),
        "2 dispersion within 0.02": all(
            abs(res["dispersion"][s]["tilted"] - res["dispersion"][s]["observed"]) <= DISP_TOL
            for s in ("home", "away")
        ),
        "3 tails calibrated": all(t["pass"] for t in res["tails"].values()),
        "4 no bundle worse than 1.0%": all(
            v["rel"] <= SEGMENT_FLOOR for v in res["segments"].values()
        ),
    }
    res["checks"] = checks
    return res


def markdown(f: dict[str, Any], c: dict[str, Any], passed: bool) -> str:
    sc = c["scores"]
    lines = [
        f"# D82 dev check: {'PASS' if passed else 'FAIL'}",
        "",
        f"Fit (2019-2021, {f['n']} matches): delta_home {f['delta_home']:.4f} "
        f"[{f['ci_home'][0]:.4f}, {f['ci_home'][1]:.4f}], delta_away {f['delta_away']:.4f} "
        f"[{f['ci_away'][0]:.4f}, {f['ci_away'][1]:.4f}]; likelihood ratio {f['lr']:.1f}.",
        "",
        f"Check (2022-2023, {c['n']} matches), tilted minus production:",
    ]
    for m, x in sc.items():
        lines.append(f"- {m}: {x['rel']:+.3%} (upper {x['rel_hi']:+.3%})")
    lines.append(
        "- ECE, tilted − production: "
        + ", ".join(f"{k} {v:+.4f}" for k, v in c["ece_diff"].items())
    )
    d = c["dispersion"]
    lines.append(
        f"- variance/mean: home tilted {d['home']['tilted']:.3f} (production "
        f"{d['home_production']:.3f}) vs observed {d['home']['observed']:.3f}; away "
        f"{d['away']['tilted']:.3f} ({d['away_production']:.3f}) vs {d['away']['observed']:.3f}"
    )
    for name, t in c["tails"].items():
        lines.append(
            f"- {name}: tilted {t['tilted']:.4f}, production {t['production']:.4f}, "
            f"observed {t['observed']:.4f}: {'pass' if t['pass'] else 'FAIL'}"
        )
    lines.append(
        "- total CRPS by bundle: "
        + ", ".join(f"{k} {v['rel']:+.2%}" for k, v in c["segments"].items())
    )
    lines += ["", "Checks:"] + [f"- {k}: {'pass' if v else 'FAIL'}" for k, v in c["checks"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(prog="adatta.eval.dispersion")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rates")
    r.add_argument("--bundle", required=True)
    r.add_argument("--season", type=int, required=True)
    sub.add_parser("fit")
    sub.add_parser("dev")
    args = ap.parse_args()
    if args.cmd == "rates":
        print(f"{args.bundle} {args.season}: {rates(args.bundle, args.season).height} targets")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    f = fit(fit_frame())
    (OUT / "fit.json").write_text(json.dumps(f, indent=1))
    print(json.dumps(f, indent=1), flush=True)
    if args.cmd == "fit":
        return
    cfg = harness.load_config()
    frames = []
    for b in cfg.bundles:
        for s in CHECK_SEASONS:
            p = DATA / f"rates_{b}_{s}.parquet"
            frames.append(pl.read_parquet(p) if p.exists() else rates(b, s))
            print(f"rates {b} {s}: {frames[-1].height}", flush=True)
    c = check(pl.concat(frames), f["delta_home"], f["delta_away"], cfg.max_goals)
    ci_ok = f["ci_home"][0] > 0
    c["checks"]["5 delta_home's interval excludes 0"] = ci_ok
    passed = all(c["checks"].values())
    (OUT / "verdict.json").write_text(
        json.dumps({"fit": f, "check": c, "passed": passed}, indent=1, default=str)
    )
    text = markdown(f, c, passed)
    (OUT / "verdict.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
