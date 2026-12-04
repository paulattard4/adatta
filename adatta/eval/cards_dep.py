"""P3b-7's dev gate (docs/PHASE3B_TASKS.md P3b-7 (b)-(c), D79), over the rows of
`model.cards_dep` (one per match at T-60m). Pure numpy / polars.

A refit whose C3 fails its gates after D73's redo falls back to C2 there: its rows carry
no C3 columns, and C2's scores and the independence cells stand in (C3 = C2 + nothing).
Matches without P's forecast are left out of checks 3-5 and counted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from adatta.eval import cards as ec
from adatta.eval import knockout as kb
from adatta.model.cards_dep import CELLS

REFIT_PASS = 0.97
RPS_MARGIN = 0.001  # check 2: the upper bound under +0.10% (D59 route 2's margin)
ECE_MARGIN = ec.ECE_MARGIN
SEGMENT_MAX = ec.SEGMENT_MAX
LINES = ec.LINES
GCELLS = ("G_over_over", "G_over_under", "G_under_over", "G_under_under")
P_FLOOR = 1e-12


def effective(rows: pl.DataFrame) -> pl.DataFrame:
    """Each row's C3 scores and cells, C2's and the independence product's where C3 fell
    back (no C3 there)."""
    fill = [pl.col(f"c3_{c}").fill_null(pl.col(f"c2_{c}")).alias(f"e_{c}")
            for c in ("rps_total", *[f"p_over_{x}" for x in LINES])]  # fmt: skip
    fill += [pl.col(f"c3cell_{k}").fill_null(pl.col(f"ind_{k}")).alias(f"e3_{k}")
             for k in (*CELLS, *GCELLS)]  # fmt: skip
    for k in (*CELLS, *GCELLS):
        if f"c3cell_{k}" not in rows.columns:
            rows = rows.with_columns(pl.lit(None, pl.Float64).alias(f"c3cell_{k}"))
    for c in ("rps_total", *[f"p_over_{x}" for x in LINES]):
        if f"c3_{c}" not in rows.columns:
            rows = rows.with_columns(pl.lit(None, pl.Float64).alias(f"c3_{c}"))
    return rows.with_columns(fill)


def cell_log_loss(rows: pl.DataFrame, prefix: str, cells: tuple[str, ...], col: str) -> np.ndarray:
    """-log P(observed cell), each row's cells renormalised over the listed ones."""
    p = np.stack([rows[f"{prefix}{k}"].to_numpy() for k in cells], axis=1)
    p = p / p.sum(axis=1, keepdims=True)
    obs = np.array([cells.index(c) for c in rows[col].to_list()])
    return np.asarray(-np.log(np.clip(p[np.arange(len(obs)), obs], P_FLOOR, 1.0)))


def _paired(d: np.ndarray, base: np.ndarray) -> dict[str, float]:
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    b = float(base.mean())
    return {"n": float(len(d)), "diff": m, "lo": m - ec.Z95 * se, "hi": m + ec.Z95 * se,
            "rel": m / b if b else float("nan"),
            "rel_lo": (m - ec.Z95 * se) / b if b else float("nan"),
            "rel_hi": (m + ec.Z95 * se) / b if b else float("nan")}  # fmt: skip


def gate(rows: pl.DataFrame, diags: list[dict[str, Any]]) -> dict[str, Any]:
    """Checks 2-5 and the refit pass rate (check 1 is the coherence tests; 6 the leakage
    assertions and tests)."""
    e = effective(rows)
    c3d = [g for g in diags if g["variant"] == "C3"]
    share = sum(g["ok"] for g in c3d) / max(len(c3d), 1)
    out: dict[str, Any] = {"c3_refits": len(c3d), "c3_ok_share": share,
                           "refits_pass": share >= REFIT_PASS}  # fmt: skip
    # check 2: the cards marginal is no worse than C2's
    r2 = _paired((e["e_rps_total"] - e["c2_rps_total"]).to_numpy(), e["c2_rps_total"].to_numpy())
    y = (e["y_home"] + e["y_away"]).to_numpy()
    ece = {}
    for line in LINES:
        p = e[f"e_p_over_{line}"].to_numpy()
        v, null = kb.ece(p, (y > line).astype(float)), kb.ece_null(p)
        ece[str(line)] = {"ece": v, "noise_floor": null, "pass": v <= null + ECE_MARGIN}
    out["c2"] = {"rps": r2, "ece": ece,
                 "pass": r2["diff"] <= 0 and r2["rel_hi"] < RPS_MARGIN
                 and all(x["pass"] for x in ece.values())}  # fmt: skip
    # checks 3-5 on matches with P's forecast
    w = e.filter(pl.col("has_p") & pl.col("ind_H_over").is_not_null())
    out["matches"] = {"rows": e.height, "with_p": w.height}
    ll3, lli = cell_log_loss(w, "e3_", CELLS, "cell"), cell_log_loss(w, "ind_", CELLS, "cell")
    r3 = _paired(ll3 - lli, lli)
    out["c3"] = {**r3, "pass": r3["hi"] < 0}
    cal = {}
    for k in CELLS:
        p = (w[f"e3_{k}"] / sum(w[f"e3_{c}"] for c in CELLS)).to_numpy()
        hit = (w["cell"] == k).to_numpy().astype(float)
        v, null = kb.ece(p, hit), kb.ece_null(p)
        cal[k] = {"ece": v, "noise_floor": null, "pass": v <= null + ECE_MARGIN}
    out["c4"] = {"cells": cal, "pass": all(x["pass"] for x in cal.values())}
    seg = {}
    lg = w["league_id"].to_numpy()
    for x in sorted(set(lg.tolist())):
        on = lg == x
        seg[str(x)] = float((ll3[on] - lli[on]).mean() / lli[on].mean())
    out["c5"] = {"leagues": seg, "pass": all(v <= SEGMENT_MAX for v in seg.values())}
    g3, gi = cell_log_loss(w, "e3_", GCELLS, "gcell"), cell_log_loss(w, "ind_", GCELLS, "gcell")
    out["reported_goals_cards"] = _paired(g3 - gi, gi)
    deltas = np.array([g["delta"] for g in c3d if g.get("delta")])
    out["delta_mean"] = deltas.mean(axis=0).tolist() if len(deltas) else []
    out["passed"] = bool(out["refits_pass"] and out["c2"]["pass"] and out["c3"]["pass"]
                         and out["c4"]["pass"] and out["c5"]["pass"])  # fmt: skip
    return out


def markdown(v: dict[str, Any], run: str) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:+.2f}%"

    r2, r3 = v["c2"]["rps"], v["c3"]
    lines = [
        f"# P3b-7 goals and cards — dev gate, run {run}", "",
        f"**Verdict: {'pass' if v['passed'] else 'fail'}**", "",
        f"- C3 refits passing: {v['c3_ok_share']:.1%} of {v['c3_refits']} "
        f"({'ok' if v['refits_pass'] else 'BELOW 97%'})",
        f"- 2 total-cards RPS vs C2: {pct(r2['rel'])}, upper {pct(r2['rel_hi'])} "
        f"({'pass' if v['c2']['pass'] else 'FAIL'})",
        "- 2 O/U ECE (floor): " + ", ".join(
            f"{k} {x['ece']:.4f} ({x['noise_floor']:.4f})" for k, x in v["c2"]["ece"].items()),
        f"- 3 six-cell log loss vs independence: {pct(r3['rel'])} [{pct(r3['rel_lo'])}, "
        f"{pct(r3['rel_hi'])}] ({'pass' if r3['pass'] else 'FAIL'}), n {r3['n']:.0f}",
        "- 4 cell ECE (floor): " + ", ".join(
            f"{k} {x['ece']:.4f} ({x['noise_floor']:.4f})" for k, x in v["c4"]["cells"].items()),
        "- 5 leagues vs independence: " + ", ".join(
            f"{k} {pct(x)}" for k, x in v["c5"]["leagues"].items()),
        f"- reported: goals O/U 2.5 x cards O/U 4.5 vs independence "
        f"{pct(v['reported_goals_cards']['rel'])}",
        "- mean delta (<= -2, -1, 0, +1, >= +2): "
        + ", ".join(f"{x:+.3f}" for x in v["delta_mean"]),
        f"- matches {v['matches']['rows']}, with P's forecast {v['matches']['with_p']}",
    ]  # fmt: skip
    return "\n".join(lines)
