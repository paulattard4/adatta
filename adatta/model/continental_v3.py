"""C1 v3 (D112; docs/BEYOND_LEAGUES_PLAN.md "A club's own European results"): C1 v2 plus a
European offset u per club and season, from the club's own UEFA results.

    log lambda_home + (u_home - u_away),  log lambda_away - (u_home - u_away)
    u[club, season] = phi u[club, season - 1] + noise, stationary sd sigma_u

Fitted inside each 28-day refit on the matches final by then (`continental.fit_q` with an
`Euro`). Dev only here: the 1,082 matches of 2019/20-2023/24 against C1 v2's stored scored
rows, with the same refit times and side strengths. The spent UEFA holdout is never loaded.

    python -m adatta.model.continental_v3 fit --part i/n --upload RUN   # the refits, in parts
    python -m adatta.model.continental_v3 sens --upload RUN             # prior sensitivity
    python -m adatta.model.continental_v3 judge --run RUN --parts n     # the dev verdict
    python -m adatta.model.continental_v3 again --run RUN --parts n     # D114, then the verdict
The repo is public: logs carry metrics, never data; match rows and clubs' offsets go to R2.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.model import continental as ct

Arr = NDArray[np.float64]
SIGMA_PRIOR = 0.15  # HalfNormal
PHI_MEAN, PHI_K = 0.8, 10.0  # Beta(8, 2) as mean and a + b
BASE = "45975097719"  # C1 v2's dev run: its side strengths and (under v2/) its scored rows
BASE_PARTS = 4
PREFIX = f"{ct.PREFIX}/v3"
ROUTE2_MARGIN = 0.001  # D59: each paired 95% upper bound under +0.10%
COMP_MAX = 0.010  # no competition worse by more than 1.0%
OUTCOMES = ("home", "draw", "away")
AGAIN_TARGET_ACCEPT = 0.999  # D114: a refit failing its redo is redone once more, at this


def phi_prior(scale: float = 1.0) -> tuple[float, float]:
    """Beta(a, b) with mean PHI_MEAN and `scale` times Beta(8, 2)'s sd."""
    k = (PHI_K + 1) / scale**2 - 1
    return PHI_MEAN * k, (1 - PHI_MEAN) * k


@dataclass(frozen=True)
class Euro:
    """The training matches' clubs and seasons, for `continental.fit_q`."""

    clubs: list[int]
    seasons: list[int]  # consecutive, the first to the last trained on
    home: NDArray[np.int64]  # club index per training match
    away: NDArray[np.int64]
    season: NDArray[np.int64]
    scale: float = 1.0  # of sigma_u's and phi's prior widths (sensitivity)

    @classmethod
    def of(cls, train: pl.DataFrame, scale: float = 1.0) -> Euro:
        clubs = sorted(set(train["home"].to_list()) | set(train["away"].to_list()))
        ix = {c: i for i, c in enumerate(clubs)}
        years = [int(y) for y in train["season"].to_list()]
        seasons = list(range(min(years), max(years) + 1))
        return cls(clubs, seasons, np.array([ix[c] for c in train["home"]], dtype=np.int64),
                   np.array([ix[c] for c in train["away"]], dtype=np.int64),
                   np.array([y - seasons[0] for y in years], dtype=np.int64), scale)  # fmt: skip

    def term(self, pm: Any) -> Any:
        """u_home - u_away per training match, inside a PyMC model."""
        import pytensor.tensor as pt

        sigma = pm.HalfNormal("sigma_u", SIGMA_PRIOR * self.scale)
        a, b = phi_prior(self.scale)
        phi = pm.Beta("phi_u", a, b)
        z = pm.Normal("z_u", 0.0, 1.0, shape=(len(self.clubs), len(self.seasons)))
        step = sigma * pt.sqrt(1 - phi**2)
        cols = [sigma * z[:, 0]]
        for s in range(1, len(self.seasons)):
            cols.append(phi * cols[-1] + step * z[:, s])
        u = pt.stack(cols, axis=1)
        return u[self.home, self.season] - u[self.away, self.season]

    def offsets(self, flat: dict[str, Arr], idx: NDArray[np.int64]) -> dict[str, Arr]:
        """The kept draws: sigma_u, phi_u (k,) and u (k, clubs, seasons), with what prediction
        needs to place a match in it (the clubs' ids and the first season)."""
        sigma, phi, z = flat["sigma_u"][idx], flat["phi_u"][idx], flat["z_u"][idx]
        u = np.empty_like(z)
        u[:, :, 0] = sigma[:, None] * z[:, :, 0]
        step = sigma * np.sqrt(1 - phi**2)
        for s in range(1, z.shape[2]):
            u[:, :, s] = phi[:, None] * u[:, :, s - 1] + step[:, None] * z[:, :, s]
        return {"sigma_u": sigma, "phi_u": phi, "u": u,
                "u_clubs": np.asarray(self.clubs, dtype=np.float64),
                "u_first": np.asarray([self.seasons[0]], dtype=np.float64)}  # fmt: skip

    def gap(self, u: Arr) -> Arr:
        return np.asarray(u[:, self.home, self.season] - u[:, self.away, self.season])


def offset(post: dict[str, Arr], club: int, season: int) -> Arr:
    """(k,) draws of a club's u in a season: fitted; carried on from the last season fitted;
    or, for a club the fit has not seen, its prior at this sigma_u. Seeded by club and season,
    so a match's forecast doesn't depend on the others."""
    sigma, phi, u = post["sigma_u"], post["phi_u"], post["u"]
    rng = np.random.default_rng([ct.SEED, int(club), int(season)])
    where = np.flatnonzero(post["u_clubs"] == club)
    if not len(where):
        return np.asarray(sigma * rng.normal(size=len(sigma)))
    s = int(season) - int(post["u_first"][0])
    if s < 0:
        raise ValueError(f"season {season} is before the fit's first")
    mine = u[:, int(where[0])]
    if s < mine.shape[1]:
        return np.asarray(mine[:, s])
    ahead = s - (mine.shape[1] - 1)
    keep = phi**ahead
    return np.asarray(mine[:, -1] * keep
                      + sigma * np.sqrt(1 - keep**2) * rng.normal(size=len(sigma)))  # fmt: skip


def shifted(post: dict[str, Arr], tg: pl.DataFrame) -> pl.DataFrame:
    """The targets with each match's offset gap in its sides' attack draws, which is where it
    enters: `continental.predict` and `tails` on these rows are C1 v3's."""
    home, away = [], []
    for r in tg.iter_rows(named=True):
        d = offset(post, r["home"], r["season"]) - offset(post, r["away"], r["season"])
        home.append((np.asarray(r["att_draws_home"]) + d).tolist())
        away.append((np.asarray(r["att_draws_away"]) - d).tolist())
    f = pl.List(pl.Float64)
    return tg.with_columns(pl.Series("att_draws_home", home, dtype=f),
                           pl.Series("att_draws_away", away, dtype=f))  # fmt: skip


# ----------------------------------------------------------------------------------- dev


def dev_targets(session: Any, store: RawStore) -> pl.DataFrame:
    """The cross-bundle targets with C1 v2's side strengths, as its dev run had them."""
    parts = [pl.read_parquet(io.BytesIO(store.get(
        f"{ct.PREFIX}/strengths/{BASE}/{b}_{i}of{BASE_PARTS}.parquet")))
        for b in ct.BUNDLE_ORDER for i in range(BASE_PARTS)]  # fmt: skip
    sides = pl.concat([p for p in parts if p.height], how="diagonal_relaxed")
    tg = ct.join_sides(ct.targets(session, ct.bundles()), sides)
    return tg.filter(pl.col("refit_ok_home") & pl.col("refit_ok_away")
                     & pl.col("phase").is_not_null() & pl.col("cross"))  # fmt: skip


def grid(tg: pl.DataFrame) -> list[tuple[datetime, pl.DataFrame]]:
    """(refit time, its targets), as `continental.run_fit` on dev."""
    from adatta.eval import harness

    dev = tg.filter(pl.col("season").is_in(list(ct.DEV)))
    times = harness.as_of_times(dev["monday"].min(), dev["monday"].max(), ct.REFIT_DAYS)  # type: ignore[arg-type]
    out = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else datetime.max.replace(tzinfo=UTC)
        mine = dev.filter((pl.col("monday") >= t) & (pl.col("monday") < nxt))
        if mine.height:
            out.append((t, mine))
    return out


def training(tg: pl.DataFrame, t: datetime) -> pl.DataFrame:
    return tg.filter(pl.col("kickoff") + ct.LAG <= t)


def prior_matches(train: pl.DataFrame, mine: pl.DataFrame) -> list[int]:
    """Per target, the fewer of its two clubs' matches in the training set."""
    n = Counter(train["home"].to_list()) + Counter(train["away"].to_list())
    return [min(n[h], n[a]) for h, a in zip(mine["home"], mine["away"], strict=True)]


def fit_again(train: pl.DataFrame, with_q: bool, rho_u: bool = False, euro: Any = None
              ) -> tuple[dict[str, Arr], dict[str, Any]]:  # fmt: skip
    """D114: one more redo, of a refit that failed `continental.fit_redo`."""
    post, diag = ct.fit_q(train, with_q, rho_u=rho_u, target_accept=AGAIN_TARGET_ACCEPT,
                          draws=ct.REDO_DRAWS, euro=euro)  # fmt: skip
    return post, {**diag, "redone": True, "again": True}


def fit(train: pl.DataFrame, with_q: bool, rho_u: bool = False
        ) -> tuple[dict[str, Arr], dict[str, Any]]:  # fmt: skip
    """C1 v3 as it is tested and shown: the offsets fitted, with D62's redo and D114's."""
    euro = Euro.of(train)
    post, diag = ct.fit_redo(train, with_q, rho_u=rho_u, euro=euro)
    return (post, diag) if diag["gates_ok"] else fit_again(train, with_q, rho_u, euro)


def replaced(rows: pl.DataFrame, diags: list[dict[str, Any]], new_rows: pl.DataFrame,
             new_diags: list[dict[str, Any]]
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """A run's forecasts and diagnostics with its failing refits' swapped for the new ones:
    the same refits, the same matches, nothing else."""
    failing = {d["as_of"] for d in diags if not d["c1"]["gates_ok"]}
    if {d["as_of"] for d in new_diags} != failing:
        raise ValueError("not the failing refits")
    keep = rows.join(new_rows.select("match_id"), on="match_id", how="anti")
    out = pl.concat([keep, new_rows])
    times = {t.isoformat() for t in new_rows["refit"].unique().to_list()}
    left = {t.isoformat() for t in keep["refit"].unique().to_list()}
    if out.height != rows.height or times != failing or left & failing:
        raise ValueError("not the failing refits' matches")
    return out, [d for d in diags if d["as_of"] not in failing] + new_diags


def run_part(tg: pl.DataFrame, part: tuple[int, int], fitter: Any = ct.fit_redo
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """Every n-th refit from the i-th: C1 v3's forecasts of its targets, and diagnostics."""
    return run_refits(tg, grid(tg)[part[0] :: part[1]], fitter)


def run_refits(tg: pl.DataFrame, refits: list[tuple[datetime, pl.DataFrame]],
               fitter: Any = ct.fit_redo
               ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    rows, diags = [], []
    for t, mine in refits:
        train = training(tg, t)
        post, d = fitter(train, True, rho_u=True, euro=Euro.of(train))
        there = shifted(post, mine)
        p = ct.predict(post, there)
        rows.append(mine.select("match_id", "comp", "season", "hg", "ag", "bundle_home",
                                "bundle_away", "phase").with_columns(
            refit=pl.lit(t), prior_matches=pl.Series(prior_matches(train, mine)),
            c1_tail=pl.Series(ct.tails(post, there)),
            **{f"c1_{o}": pl.Series(p[:, k]) for k, o in enumerate(OUTCOMES)}))  # fmt: skip
        u = post["u"][:, :, -1].mean(axis=0)
        diags.append({
            "as_of": t.isoformat(), "targets": mine.height, "c1": d,
            "sigma_u": [float(post["sigma_u"].mean()), float(post["sigma_u"].std())],
            "phi_u": [float(post["phi_u"].mean()), float(post["phi_u"].std())],
            "offsets": dict(zip([str(int(c)) for c in post["u_clubs"]], u.tolist(),
                                strict=True)),
        })  # fmt: skip
        print(f"refit {t:%Y-%m-%d}: {train.height} train, {mine.height} targets; rhat "
              f"{d['rhat']:.3f} div {d['divergences']:.0f}{' (redone)' if d['redone'] else ''}; "
              f"gates {'pass' if d['gates_ok'] else 'FAIL'}; sigma_u {diags[-1]['sigma_u'][0]:.3f}"
              f", phi {diags[-1]['phi_u'][0]:.2f}", flush=True)  # fmt: skip
    return (pl.concat(rows) if rows else pl.DataFrame()), diags


def sensitivity(tg: pl.DataFrame, fitter: Any = ct.fit_redo) -> dict[str, dict[str, list[float]]]:
    """sigma_u and phi (mean, sd) at the last dev refit, their priors' widths x0.5, x1, x2."""
    train = training(tg, grid(tg)[-1][0])
    out = {}
    for k in (0.5, 1.0, 2.0):
        post, _ = fitter(train, True, rho_u=True, euro=Euro.of(train, k))
        out[str(k)] = {v: [float(post[v].mean()), float(post[v].std())]
                       for v in ("sigma_u", "phi_u")}  # fmt: skip
    return out


def shifts(sens: dict[str, dict[str, list[float]]]) -> dict[str, float]:
    """The larger move of each mean under x0.5 and x2, in posterior sds at x1."""
    return {v: max(abs(sens[k][v][0] - sens["1.0"][v][0]) for k in ("0.5", "2.0"))
            / max(sens["1.0"][v][1], 1e-12) for v in ("sigma_u", "phi_u")}  # fmt: skip


def leakage(tg: pl.DataFrame) -> dict[str, Any]:
    """Sampled dev targets: the refit is at or before the match's Monday, and its training set
    and offset index are the same when every match not final by that Monday is removed (the
    fit is deterministic given them and the seed)."""
    flat = [(t, r) for t, mine in grid(tg) for r in mine.iter_rows(named=True)]
    rng = np.random.default_rng(ct.SEED)
    pick = rng.choice(len(flat), min(ct.LEAKAGE_N, len(flat)), replace=False)
    bad = 0
    for i in pick:
        t, r = flat[int(i)]
        full, cut = training(tg, t), training(training(tg, r["monday"]), t)
        a, b = Euro.of(full), Euro.of(cut)
        same = (full["match_id"].to_list() == cut["match_id"].to_list()
                and a.clubs == b.clubs and a.seasons == b.seasons)  # fmt: skip
        bad += not (same and t <= r["monday"] <= r["kickoff"]
                    and r["match_id"] not in set(full["match_id"]))  # fmt: skip
    return {"n": len(pick), "changed": int(bad), "ok": bad == 0}


def judge(new: pl.DataFrame, base: pl.DataFrame, diags: list[dict[str, Any]],
          sens: dict[str, dict[str, list[float]]], leak: dict[str, Any]
          ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """D112 (a): C1 v3 against C1 v2 on the dev matches, the five checks."""
    from adatta.eval import calibration as cal
    from adatta.model import diagnostics as dg

    j = new.join(base.select("match_id", *[pl.col(f"c1_{o}").alias(f"v2_{o}") for o in OUTCOMES]),
                 on="match_id", how="inner")  # fmt: skip
    if not j.height == new.height == base.height:
        raise ValueError(f"not the same matches: v3 {new.height}, v2 {base.height}, "
                         f"both {j.height}")  # fmt: skip
    y = ct.outcome(j["hg"].to_numpy(), j["ag"].to_numpy())
    p = j.select(*[f"c1_{o}" for o in OUTCOMES]).to_numpy()
    q = j.select(*[f"v2_{o}" for o in OUTCOMES]).to_numpy()
    ll, llq = ct.log_loss(p, y), ct.log_loss(q, y)
    scores = {"log loss": ct.paired(ll, llq), "RPS": ct.paired(ct.rps(p, y), ct.rps(q, y))}
    upper = {"log loss": scores["log loss"]["hi"] / float(llq.mean()),
             "RPS": scores["RPS"]["hi"] / float(ct.rps(q, y).mean())}  # fmt: skip

    def part(sel: Any) -> dict[str, float]:
        s = np.asarray(sel)
        return ct.paired(ll[s], llq[s]) if s.sum() > 1 else {"n": int(s.sum())}

    comp = {c: part(j["comp"] == c) for c in sorted(set(j["comp"].to_list()))}
    c85 = cal.check_1x2(p, q, y)
    moved = shifts(sens)
    failing = sum(not d["c1"]["gates_ok"] for d in diags)
    checks = {
        "1 log loss and RPS better, each upper bound under +0.10%":
            all(v["mean"] < 0 and upper[k] < ROUTE2_MARGIN for k, v in scores.items()),
        "2 no competition worse by > 1.0%": all(v.get("rel", 0.0) <= COMP_MAX
                                                for v in comp.values()),
        "3 calibration (D85) against C1 v2": all(c.spread_ok and c.level_ok for c in c85.values()),
        "4 inference gates and prior sensitivity":
            failing == 0 and all(v < dg.SENS_SHIFT_SD for v in moved.values()),
        "5 leakage": bool(leak["ok"]),
    }  # fmt: skip
    proven = all(v["hi"] < 0 for v in scores.values())
    five = set(ct.BUNDLE_ORDER[:5])
    n = j["prior_matches"]
    split = {"five only": part(j["bundle_home"].is_in(five) & j["bundle_away"].is_in(five)),
             "a C2 side": part(~(j["bundle_home"].is_in(five) & j["bundle_away"].is_in(five))),
             "under 10 earlier matches": part(n < 10), "10-29": part((n >= 10) & (n < 30)),
             "30 or more": part(n >= 30)}  # fmt: skip

    def show(v: dict[str, float]) -> str:
        if "mean" not in v:
            return f"n {v['n']}"
        return f"n {v['n']} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] ({v['rel']:+.2%})"

    last = max(diags, key=lambda d: d["as_of"])
    off = np.abs(np.array(list(last["offsets"].values())))
    lines = [
        "# C1 v3 against C1 v2 on dev: each club's own European results (D112)", "",
        f"{j.height} matches, {len(diags)} refits. v3 minus v2, negative is better:",
        *[f"- {k}: {show(v)}, upper bound {upper[k]:+.2%}" for k, v in scores.items()],
        "- by competition, log loss: " + "; ".join(f"{c} {show(v)}" for c, v in comp.items()),
        *[f"- calibration, {o}: {cal.line(c)}" for o, c in c85.items()],
        f"- inference: {failing} of {len(diags)} refits fail, worst R-hat "
        f"{max(d['c1']['rhat'] for d in diags):.3f}; redone "
        f"{sum(bool(d['c1'].get('redone')) for d in diags)}",
        "- prior sensitivity (x0.5 / x1 / x2, largest shift in posterior sds): " + "; ".join(
            f"{v} " + " / ".join(f"{sens[k][v][0]:.3f}" for k in ("0.5", "1.0", "2.0"))
            + f" (sd {sens['1.0'][v][1]:.3f}, shift {moved[v]:.2f})" for v in moved),
        f"- leakage: {leak['changed']} of {leak['n']} changed",
        "Reported, log loss: " + "; ".join(f"{k} {show(v)}" for k, v in split.items()),
        f"At the last refit: sigma_u {last['sigma_u'][0]:.3f} (sd {last['sigma_u'][1]:.3f}), phi "
        f"{last['phi_u'][0]:.2f} (sd {last['phi_u'][1]:.2f}); clubs' offsets, size: median "
        f"{np.median(off):.3f}, largest {off.max():.3f}. Largest tail "
        f"{float(j['c1_tail'].max()):.1e}.", "",  # type: ignore[arg-type]
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**C1 v3 {'PASSES' if all(checks.values()) else 'FAILS'} on dev"
        + (" (proven better, route 1)" if proven and all(checks.values()) else "") + ".**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", {"passed": all(checks.values()), "proven": proven,
                                     "checks": checks, "scores": scores, "comp": comp,
                                     "split": split, "shifts": moved}  # fmt: skip


# ----------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.db.session import get_session

    ap = argparse.ArgumentParser(prog="adatta.model.continental_v3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="every n-th dev refit from the i-th")
    f.add_argument("--part", default="0/1")
    f.add_argument("--upload", required=True, metavar="RUN_ID")
    e = sub.add_parser("sens", help="prior sensitivity at the last dev refit")
    e.add_argument("--upload", required=True, metavar="RUN_ID")
    g = sub.add_parser("judge", help="the dev verdict (D112 (a))")
    g.add_argument("--run", required=True, metavar="RUN_ID")
    g.add_argument("--parts", type=int, required=True)
    a = sub.add_parser("again", help="D114: the failing refits once more, then the verdict")
    a.add_argument("--run", required=True, metavar="RUN_ID")
    a.add_argument("--parts", type=int, required=True)
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    with get_session() as s:
        tg = dev_targets(s, store)
        s.rollback()

    def put(name: str, data: bytes) -> None:
        store.put(f"{PREFIX}/{args.run if 'run' in args else args.upload}/{name}", data)

    if args.cmd == "fit":
        i, n = (int(x) for x in args.part.split("/"))
        rows, diags = run_part(tg, (i, n))
        buf = io.BytesIO()
        rows.write_parquet(buf, compression="zstd")
        put(f"scored_{i}of{n}.parquet", buf.getvalue())
        put(f"diags_{i}of{n}.json", json.dumps(diags, default=str).encode())
        return
    if args.cmd == "sens":
        out = sensitivity(tg)
        put("sens.json", json.dumps(out).encode())
        print(json.dumps(out))
        return
    root = f"{PREFIX}/{args.run}"
    new = pl.concat([pl.read_parquet(io.BytesIO(store.get(f"{root}/scored_{i}of{args.parts}"
                                                          ".parquet")))
                     for i in range(args.parts)])  # fmt: skip
    diags = [d for i in range(args.parts)
             for d in json.loads(store.get(f"{root}/diags_{i}of{args.parts}.json"))]  # fmt: skip
    verdict = "verdict.json"
    if args.cmd == "again":
        verdict = "again/verdict.json"
        if try_get(store, f"{root}/again/diags.json") is not None:
            raise SystemExit("already redone and judged (D114: once)")
        failing = {d["as_of"] for d in diags if not d["c1"]["gates_ok"]}
        mine = [(t, m) for t, m in grid(tg) if t.isoformat() in failing]
        more, fresh = run_refits(tg, mine, fit_again)
        buf = io.BytesIO()
        more.write_parquet(buf, compression="zstd")
        put("again/scored.parquet", buf.getvalue())
        put("again/diags.json", json.dumps(fresh, default=str).encode())
        new, diags = replaced(new, diags, more, fresh)
    base = pl.read_parquet(io.BytesIO(store.get(f"{ct.PREFIX}/reports/{BASE}/v2/scored.parquet")))
    text, rep = judge(new, base, diags, json.loads(store.get(f"{root}/sens.json")), leakage(tg))
    put(verdict, json.dumps(rep, default=str).encode())
    print(text)


if __name__ == "__main__":
    main()
