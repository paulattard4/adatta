"""D132 step 1's dev gate in D145's form (docs/PHASE3B_TASKS.md "P3b-10c",
config/stats_dev_gate_d145.yml: D140's checks, check 3's D85 check against B_team taking
D144's `baseline=True`). D140's gate (config/stats_dev_gate_d140.yml) was read for shots, as
were D132's (config/stats_dev_gate.yml); D139's closed unread. Pure
numpy / polars. Rows: one per match and model (B_clim, B_team, S0, S1, S2) with the scores
of `model.stat_counts.score`; diagnostics one per refit and variant (`fitted`, `ok`).

Checks, at T-24h on the five bundles' dev seasons, read once:
  1. the variant: S1 replaces S0, then S2 the chosen, when its total RPS's paired 95% upper
     bound is below 0; the chosen variant's fitted refits pass the inference gates and the
     prior sensitivity at REFIT_PASS or more, and across those refits each PPC (the total's
     dispersion, the sides' correlation) has at most PPC_OUTSIDE_MAX outside its 95% band
     and a median quantile within PPC_MEDIAN (D140);
  2. RPS of the team count and of the match total better than B_clim and B_team, each paired
     95% upper bound below 0;
  3. the main total line and the main team line (both sides pooled): ECE within its noise
     floor + ECE_MARGIN, and D85's calibration check against B_team, a baseline (D144: no
     comparator branch);
  4. no league credibly worse than SEGMENT_MAX against either baseline on either RPS (D135);
  5. leakage: in LEAK_REFITS sampled refits, every training row final by the as-of and every
     expected-goals value from a P refit before its match.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from adatta.eval import calibration as cal
from adatta.eval import knockout as kb
from adatta.eval import looks
from adatta.model import stat_counts as sc

FALLBACK = {"S2": "S1", "S1": "S0", "S0": "B_clim"}
BASELINES = ("B_clim", "B_team")
REFIT_PASS = 0.97
PPC_OUTSIDE_MAX = 0.10  # a correct model sits at 5% (D140)
PPC_MEDIAN = (0.25, 0.75)
PPCS = ("disp_total", "corr")
ECE_MARGIN = 0.005
SEGMENT_MAX = 0.010
LEAK_REFITS = 50
LEAK_SEED = 20261217
Z95 = 1.959963984540054
METRICS = ("rps_team", "rps_total")


def effective(pred: pl.DataFrame, diags: list[dict[str, Any]], v: str) -> pl.DataFrame:
    """Variant v's rows, a refit that failed or wasn't fitted (or a match it didn't score)
    replaced by the next simpler variant's rows, down to B_clim."""
    if v in BASELINES:
        return pred.filter(pl.col("model") == v)
    bad = [datetime.fromisoformat(g["as_of"]) for g in diags
           if g["variant"] == v and not g["ok"]]  # fmt: skip
    rows = pred.filter(pl.col("model") == v)
    keep = rows.filter(~pl.col("as_of").is_in(bad)) if bad else rows
    lower = effective(pred, diags, FALLBACK[v])
    swap = lower.join(keep.select("match_id"), on="match_id", how="anti")
    return pl.concat([keep, swap.select(keep.columns)], how="diagonal")


def paired(a: pl.DataFrame, b: pl.DataFrame, metric: str) -> dict[str, float]:
    """Mean of a - b over shared matches, its 95% interval, and relative to b's mean."""
    j = a.select("match_id", x=metric).join(b.select("match_id", y=metric), on="match_id")
    d = (j["x"] - j["y"]).to_numpy()
    m = float(d.mean()) if len(d) else float("nan")
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    base = float(j["y"].mean()) if len(d) else float("nan")  # type: ignore[arg-type]
    return {"n": float(len(d)), "diff": m, "lo": m - Z95 * se, "hi": m + Z95 * se,
            "rel": m / base if base else float("nan"),
            "rel_lo": (m - Z95 * se) / base if base else float("nan")}  # fmt: skip


def _line_check(rows: pl.DataFrame, comp: pl.DataFrame, p_cols: tuple[str, ...],
                y_cols: tuple[str, ...], line: float) -> dict[str, Any]:  # fmt: skip
    j = rows.join(comp.select("match_id", *(pl.col(c).alias(f"c_{c}") for c in p_cols)),
                  on="match_id")  # fmt: skip
    p = np.concatenate([j[c].to_numpy() for c in p_cols])
    pc = np.concatenate([j[f"c_{c}"].to_numpy() for c in p_cols])
    if len(y_cols) == 1:
        y = (j[y_cols[0]].to_numpy() > line).astype(float)
    else:
        y = np.concatenate([(j[c].to_numpy() > line).astype(float) for c in y_cols])
    e, null = kb.ece(p, y), kb.ece_null(p)
    c = cal.calibration_check(p, pc, y, baseline=True)  # D144: B_team is a baseline
    return {"ece": e, "noise_floor": null, "ece_ok": e <= null + ECE_MARGIN,
            "d85": c.as_dict(), "pass": bool(e <= null + ECE_MARGIN and c.passed)}  # fmt: skip


def ppc_across(gs: list[dict[str, Any]]) -> dict[str, Any]:
    """D140's PPC check over the chosen variant's fitted refits: per PPC, the share of refits
    outside the 95% band and the median quantile."""
    out: dict[str, Any] = {}
    for name in PPCS:
        q = np.array([g["ppc"][name]["q"] for g in gs], dtype=np.float64)
        outside = float(np.mean((q < sc.PPC_BAND[0]) | (q > sc.PPC_BAND[1]))) if len(q) else 1.0
        med = float(np.median(q)) if len(q) else float("nan")
        out[name] = {"outside": outside, "median_q": med,
                     "pass": bool(len(q) and outside <= PPC_OUTSIDE_MAX
                                  and PPC_MEDIAN[0] <= med <= PPC_MEDIAN[1])}  # fmt: skip
    out["pass"] = all(out[n]["pass"] for n in PPCS)
    return out


def gate(stat: sc.Stat, pred: pl.DataFrame, diags: list[dict[str, Any]],
         leak: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    pred = pred.with_columns(y_total=pl.col("y_home") + pl.col("y_away"))
    base = {b: effective(pred, diags, b) for b in BASELINES}
    eff = {v: effective(pred, diags, v) for v in sc.VARIANTS}
    out: dict[str, Any] = {"stat": stat.name, "n_matches": base["B_clim"].height}
    # 1. the variant, nested, by the total's RPS
    chosen, steps = "S0", []
    for v in ("S1", "S2"):
        r = paired(eff[v], eff[chosen], "rps_total")
        steps.append({"challenger": v, "against": chosen, **r, "replaces": r["hi"] < 0})
        if r["hi"] < 0:
            chosen = v
    fitted = {v: [g for g in diags if g["variant"] == v and g.get("fitted", True)]
              for v in sc.VARIANTS}  # fmt: skip
    ok = {v: float(np.mean([g["ok"] for g in gs])) if gs else 0.0 for v, gs in fitted.items()}
    share = {v: len(gs) / max(1, sum(g["variant"] == v for g in diags))
             for v, gs in fitted.items()}  # fmt: skip
    pp = ppc_across(fitted[chosen])
    out["c1"] = {"steps": steps, "chosen": chosen, "refits_ok": ok, "fitted_share": share,
                 "ppc": pp, "passes": ok[chosen] >= REFIT_PASS and pp["pass"]}  # fmt: skip
    c = eff[chosen]
    # 2. better than both baselines on both levels
    c2 = {f"{m} vs {b}": paired(c, base[b], m) for m in METRICS for b in BASELINES}
    out["c2"] = {**c2, "passes": all(x["hi"] < 0 for x in c2.values())}
    # 3. the main lines' calibration
    tot = _line_check(c, base["B_team"], (f"p_over_{stat.main_total}",), ("y_total",),
                      stat.main_total)  # fmt: skip
    team = _line_check(c, base["B_team"], (f"p_team_home_{stat.main_team}",
                                           f"p_team_away_{stat.main_team}"),
                       ("y_home", "y_away"), stat.main_team)  # fmt: skip
    out["c3"] = {"total": tot, "team": team, "passes": tot["pass"] and team["pass"]}
    # 4. segments, D135's credible rule
    seg = []
    for (lg,), g in sorted(c.group_by(["league_id"]), key=lambda x: int(x[0][0])):
        ids = g.select("match_id")
        for b in BASELINES:
            for m in METRICS:
                r = paired(g, base[b].join(ids, on="match_id"), m)
                fails = looks.segment_fails(r["rel"], r["rel_lo"], SEGMENT_MAX)
                seg.append({"league": int(lg), "against": b, "metric": m, "rel": r["rel"],
                            "fails": fails})  # fmt: skip
    out["c4"] = {"segments": seg, "passes": not any(s["fails"] for s in seg)}
    # 5. leakage
    out["c5"] = {**leak, "passes": leak["violations"] == 0}
    out["passed"] = all(out[k]["passes"] for k in ("c1", "c2", "c3", "c4", "c5"))
    out["chosen"] = chosen
    # reported
    out["scores"] = {v: {m: float(effective(pred, diags, v)[m].mean() or 0.0)  # type: ignore[arg-type]
                         for m in ("rps_team", "rps_total", "logs_total",
                                   f"ll_over_{stat.main_total}", f"ll_team_{stat.main_team}")}
                     for v in (*BASELINES, *sc.VARIANTS)}  # fmt: skip
    out["max_tail"] = float(pred.filter(~pl.col("model").is_in(BASELINES))["tail"].max() or 0.0)  # type: ignore[arg-type]
    gs = [g for g in fitted[chosen]]
    keys = (*sc.TEAM_SCALES[sc.FORM], "sigma_s", "sigma_d", "gamma")
    out["medians"] = {k: float(np.median([g[k] for g in gs if k in g])) if any(k in g for g in gs)
                      else float("nan") for k in keys}  # fmt: skip
    out["ppc_team_q"] = float(np.median([g["ppc"]["disp_team"]["q"] for g in gs])) if gs else 0.0
    out["ppc_corr"] = (float(np.median([g["ppc"]["corr"]["obs"] - g["ppc"]["corr"]["rep_mean"]
                                        for g in gs])) if gs else 0.0)  # fmt: skip
    sens = [g["sens"]["worst"] for g in gs if "sens" in g]
    out["sens_worst"] = max((max(w.values()) for w in sens), default=float("nan"))
    return out


def leakage(table: pl.DataFrame, stat: sc.Stat, bundles: list[str], n: int = LEAK_REFITS,
            seed: int = LEAK_SEED) -> dict[str, Any]:  # fmt: skip
    """Check 5 on `n` sampled refits of the dev plan: training rows final by the as-of (kickoff
    + LAG), targets on or after it, and expected goals from a P refit before each match."""
    rng = np.random.default_rng(seed)
    plans = [(b, s, x) for b in bundles for s in sc.DEV for x in sc.plan(table, b, s)]
    pick: list[int] = (rng.choice(len(plans), size=min(n, len(plans)), replace=False).tolist()
                       if plans else [])  # fmt: skip
    bad = 0
    for k in pick:
        _, _, (t, tgt, train) = plans[int(k)]
        if (train["kickoff"] + sc.LAG > t).any() or (tgt["kickoff"] < t).any():
            bad += 1
            continue
        for frame in (train, tgt):
            if "xg_as_of" in frame.columns:
                f = frame.filter(pl.col("xg").is_not_null())
                if (f["xg_as_of"] > f["kickoff"] - timedelta(0)).any():
                    bad += 1
                    break
    return {"refits": len(pick), "violations": bad}


def _pct(r: dict[str, float]) -> str:
    return (f"{r['rel']:+.2%} (diff {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], "
            f"n {int(r['n'])})")  # fmt: skip


def markdown(stat: sc.Stat, v: dict[str, Any], digest: str) -> str:
    """Metrics only."""
    ok = {True: "pass", False: "FAIL"}
    lines = [f"# D145 {stat.label} on dev (T-24h), stats table {digest}", "",
             f"**Dev gate: {'PASS' if v['passed'] else 'FAIL'}; chosen {v['chosen']}** "
             f"({v['n_matches']} matches)", ""]  # fmt: skip
    for s in v["c1"]["steps"]:
        lines.append(f"- 1 {s['challenger']} vs {s['against']}, total RPS: {_pct(s)}: "
                     f"{'replaces' if s['replaces'] else 'stays out'}")  # fmt: skip
    lines.append("- 1 fitted refits passing: " + ", ".join(
        f"{k} {x:.1%} (fitted {v['c1']['fitted_share'][k]:.0%})"
        for k, x in v["c1"]["refits_ok"].items())
        + f" (inference gates and prior sensitivity); chosen needs {REFIT_PASS:.0%}")  # fmt: skip
    pp = v["c1"]["ppc"]
    lines.append("- 1 PPCs across refits: " + "; ".join(
        f"{n} {pp[n]['outside']:.1%} outside (max {PPC_OUTSIDE_MAX:.0%}), median q "
        f"{pp[n]['median_q']:.3f}: {ok[pp[n]['pass']]}" for n in PPCS)
        + f"; check 1: {ok[v['c1']['passes']]}")  # fmt: skip
    for k, r in v["c2"].items():
        if k != "passes":
            lines.append(f"- 2 {v['chosen']} vs {k.split(' vs ')[1]}, {k.split(' vs ')[0]}: "
                         f"{_pct(r)}")  # fmt: skip
    lines.append(f"- 2: {ok[v['c2']['passes']]}")
    for name, line in (("total", stat.main_total), ("team", stat.main_team)):
        x = v["c3"][name]
        lines.append(f"- 3 {name} O/U {line}: ECE {x['ece']:.4f} (floor {x['noise_floor']:.4f}); "
                     f"{cal.line(cal.Check(**{k: x['d85'][k] for k in x['d85'] if k != 'passed'}))}"
                     f": {ok[x['pass']]}")  # fmt: skip
    worst = sorted(v["c4"]["segments"], key=lambda s: -s["rel"])[:3]
    lines.append("- 4 worst league segments: " + "; ".join(
        f"{s['league']} {s['metric']} vs {s['against']} {s['rel']:+.2%}" for s in worst)
        + f": {ok[v['c4']['passes']]}")  # fmt: skip
    lines.append(f"- 5 leakage: {v['c5']['violations']} of {v['c5']['refits']} refits: "
                 f"{ok[v['c5']['passes']]}")  # fmt: skip
    lines += ["", "Reported:"]
    for k, s in v["scores"].items():
        lines.append(f"- {k}: " + ", ".join(f"{m} {x:.4f}" for m, x in s.items()))
    lines.append("- chosen's medians: " + ", ".join(f"{k} {x:.3f}" for k, x in v["medians"].items())
                 + f"; team-dispersion PPC quantile {v['ppc_team_q']:.3f}; sides' correlation, "
                 f"observed minus replicated {v['ppc_corr']:+.3f}; prior sensitivity, worst "
                 f"{v['sens_worst']:.2f} sd; largest tail beyond the caps "
                 f"{v['max_tail']:.1e}")  # fmt: skip
    return "\n".join(lines) + "\n"
