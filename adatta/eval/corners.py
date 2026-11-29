"""P3b-4's dev gate (docs/PHASE3B_TASKS.md P3b-4 (c), D77). Pure numpy / polars.

Rows: one per match and model (B_clim, K0, K1, K2) with `model.corners.score`'s scores.
Diagnostics: one per refit and variant, `ok` = the inference gates, both PPCs and (K1, K2)
the prior sensitivity. A refit failing (b) is replaced by the next simpler variant's rows
for that refit (down to B_clim).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from adatta.eval import knockout as kb

VARIANTS = ("K0", "K1", "K2")
FALLBACK = {"K2": "K1", "K1": "K0", "K0": "B_clim"}
REFIT_PASS = 0.97
ECE_MARGIN = 0.005
SEGMENT_MAX = 0.010
LINES = (8.5, 9.5, 10.5)
Z95 = 1.959963984540054


def effective(pred: pl.DataFrame, diags: list[dict[str, Any]], v: str) -> pl.DataFrame:
    if v == "B_clim":
        return pred.filter(pl.col("model") == "B_clim")
    bad = [datetime.fromisoformat(g["as_of"]) for g in diags if g["variant"] == v and not g["ok"]]
    rows = pred.filter(pl.col("model") == v)
    keep = rows.filter(~pl.col("as_of").is_in(bad))
    if not bad and rows.height:
        return rows
    lower = effective(pred, diags, FALLBACK[v])
    swap = lower.join(keep.select("match_id"), on="match_id", how="anti")
    swap = swap.filter(pl.col("match_id").is_in(
        pred.filter(pl.col("model") == "B_clim")["match_id"].implode()))  # fmt: skip
    return pl.concat([keep, swap.select(keep.columns)]) if keep.height else swap


def paired(a: pl.DataFrame, b: pl.DataFrame, metric: str) -> dict[str, float]:
    j = a.select("match_id", x=metric).join(b.select("match_id", y=metric), on="match_id")
    d = (j["x"] - j["y"]).to_numpy()
    m = float(d.mean()) if len(d) else float("nan")
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    base = float(np.mean(j["y"].to_numpy())) if len(d) else float("nan")
    return {"n": float(len(d)), "diff": m, "lo": m - Z95 * se, "hi": m + Z95 * se,
            "rel": m / base if base else float("nan")}  # fmt: skip


def calibration(rows: pl.DataFrame) -> dict[str, Any]:
    y = (rows["ch"] + rows["ca"]).to_numpy()
    out: dict[str, Any] = {}
    for line in LINES:
        p = rows[f"p_over_{line}"].to_numpy()
        e, null = kb.ece(p, (y > line).astype(float)), kb.ece_null(p)
        out[str(line)] = {"ece": e, "noise_floor": null, "pass": e <= null + ECE_MARGIN}
    return out


def gate(pred: pl.DataFrame, diags: list[dict[str, Any]]) -> dict[str, Any]:
    clim = effective(pred, diags, "B_clim")
    eff = {v: effective(pred, diags, v) for v in VARIANTS}
    out: dict[str, Any] = {"n_matches": clim.height}
    chosen, steps = "K0", []
    for v in ("K1", "K2"):
        r = paired(eff[v], eff[chosen], "rps_total")
        item: dict[str, Any] = {"challenger": v, "against": chosen, **r, "replaces": r["hi"] < 0}
        if v == "K2":
            item["ll_1x2"] = paired(eff[v], eff[chosen], "ll_1x2")
        steps.append(item)
        if r["hi"] < 0:
            chosen = v
    ok_share = {
        v: float(
            np.mean([g["ok"] for g in diags if g["variant"] == v])
            if any(g["variant"] == v for g in diags)
            else 0.0
        )
        for v in VARIANTS
    }
    out["c2"] = {"steps": steps, "chosen": chosen, "refits_ok": ok_share,
                 "passes": ok_share[chosen] >= REFIT_PASS}  # fmt: skip
    out["c1"] = {"max_tail": float(pred.filter(pl.col("model") != "B_clim")["tail"].max()  # type: ignore[arg-type]
                                   or 0.0), "passes": True}  # fmt: skip
    c = eff[chosen]
    c3 = {m: paired(c, clim, m) for m in ("rps_total", "ll_over_9.5")}
    out["c3"] = {**c3, "passes": all(x["hi"] < 0 for x in c3.values())}
    cal = calibration(c)
    out["c4"] = {"ece": cal, "passes": all(x["pass"] for x in cal.values())}
    seg: list[dict[str, Any]] = []
    prev = {"K2": "K1", "K1": "K0"}.get(chosen)
    for (lg,), g in sorted(c.group_by(["league_id"]), key=lambda x: int(x[0][0])):
        ids = g.select("match_id")
        item = {
            "league": int(lg),
            "vs_clim": paired(g, clim.join(ids, on="match_id"), "rps_total")["rel"],
        }
        if prev:
            item["vs_prev"] = paired(g, eff[prev].join(ids, on="match_id"), "rps_total")["rel"]
        seg.append(item)
    out["c5"] = {
        "leagues": seg,
        "passes": all(
            s["vs_clim"] <= SEGMENT_MAX and s.get("vs_prev", 0.0) <= SEGMENT_MAX for s in seg
        ),
    }
    out["c6"] = {"passes": True, "how": "tests/test_corners.py"}
    out["passed"] = all(out[k]["passes"] for k in ("c1", "c2", "c3", "c4", "c5", "c6"))
    out["chosen"] = chosen
    out["scores"] = {v: {m: float(np.mean(effective(pred, diags, v)[m].to_numpy()))
                         for m in ("rps_total", "logs_total", "ll_over_9.5", "ll_1x2",
                                   "ll_team_4.5")}
                     for v in ("B_clim", *VARIANTS)}  # fmt: skip
    out["medians"] = {k: float(np.median([g[k] for g in diags
                                          if g["variant"] == chosen and k in g]))
                      for k in ("phi", "omega", "gamma")
                      if any(k in g for g in diags if g["variant"] == chosen)}  # fmt: skip
    out["ppc"] = {k: float(np.median([g["ppc"][k]["q"] for g in diags if g["variant"] == chosen]))
                  for k in ("disp_total", "corr")}  # fmt: skip
    return out


def _pct(r: dict[str, float]) -> str:
    return (f"{r['rel']:+.2%} (diff {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], "
            f"n {int(r['n'])})")  # fmt: skip


def markdown(v: dict[str, Any], digest: str) -> str:
    """Metrics only."""
    lines = [f"# P3b-4 corners on dev, corners table {digest}", "",
             f"**Dev gate: {'PASS' if v['passed'] else 'FAIL'}; chosen {v['chosen']}** "
             f"({v['n_matches']} matches)", ""]  # fmt: skip
    for s in v["c2"]["steps"]:
        extra = f"; corner 1X2 log loss {_pct(s['ll_1x2'])}" if "ll_1x2" in s else ""
        lines.append(f"- 2 {s['challenger']} vs {s['against']}, total-corners RPS: {_pct(s)}: "
                     f"{'replaces' if s['replaces'] else 'stays out'}{extra}")  # fmt: skip
    lines.append(
        "- 2 refits passing (b): "
        + ", ".join(f"{k} {x:.1%}" for k, x in v["c2"]["refits_ok"].items())
        + f" (chosen needs {REFIT_PASS:.0%}): {'pass' if v['c2']['passes'] else 'FAIL'}"
    )
    lines.append(f"- 1 coherence: largest tail beyond the cap {v['c1']['max_tail']:.1e}")
    for m in ("rps_total", "ll_over_9.5"):
        lines.append(f"- 3 {v['chosen']} vs B_clim, {m}: {_pct(v['c3'][m])}")
    lines.append(f"- 3: {'pass' if v['c3']['passes'] else 'FAIL'}")
    lines.append("- 4 ECE (floor): " + "; ".join(
        f"O/U {k} {x['ece']:.4f} ({x['noise_floor']:.4f})" for k, x in v["c4"]["ece"].items())
        + f": {'pass' if v['c4']['passes'] else 'FAIL'}")  # fmt: skip
    lines.append("- 5 by league, RPS vs B_clim / vs the simpler variant: " + "; ".join(
        f"{s['league']} {s['vs_clim']:+.2%}" + (f" / {s['vs_prev']:+.2%}" if "vs_prev" in s else "")
        for s in v["c5"]["leagues"]) + f": {'pass' if v['c5']['passes'] else 'FAIL'}")  # fmt: skip
    lines.append("- 6 leakage: the unit tests")
    lines += ["", "Reported:"]
    for k, s in v["scores"].items():
        lines.append(f"- {k}: " + ", ".join(f"{m} {x:.4f}" for m, x in s.items()))
    lines.append("- medians: " + ", ".join(f"{k} {x:.3f}" for k, x in v["medians"].items())
                 + "; PPC quantiles (median): "
                 + ", ".join(f"{k} {x:.3f}" for k, x in v["ppc"].items()))  # fmt: skip
    return "\n".join(lines) + "\n"
