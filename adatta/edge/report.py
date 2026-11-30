"""The weekly edge report (§15.5, D80 choice 7 (a)): CLV trend by segment, the EV
distribution, edge against confidence and sample sizes, every figure with its interval and
thin segments flagged. Metrics only: no match, team or player appears."""

from __future__ import annotations

from datetime import timedelta

from adatta.api import schemas as sc


def _f(v: float, pct: bool) -> str:
    return f"{v:+.2%}" if pct else f"{v:+.4f}"


def _iv(x: sc.EdgeInterval, pct: bool = True) -> str:
    if x.lo is None or x.hi is None:
        return f"{_f(x.mean, pct)} (no interval)"
    return f"{_f(x.mean, pct)} [{_f(x.lo, pct)}, {_f(x.hi, pct)}]"


def _row(r: sc.EdgeSummary) -> str:
    cal = "pass" if all(c.passed for c in r.calibration) else "FAIL"
    thin = " (thin)" if r.thin else ""
    return (f"| {r.label}{thin} | {r.n} | {r.matches} | {_iv(r.clv)} | {_iv(r.roi)} | "
            f"{r.ev:+.2%} | {_iv(r.hit_minus_ours)} | {cal} | {r.verdict} |")  # fmt: skip


def markdown(v: sc.EdgeView) -> str:
    t = v.test
    lines = [
        f"# Edge report, {v.generated_at:%Y-%m-%d}",
        "",
        f"Selections: EV > 0 at the {v.milestone} forecast, {v.source} odds; closing-line value "
        "against the de-margined closing consensus (Pinnacle's own for the sharp source). "
        f"Odds stored since {v.odds_since:%Y-%m-%d}."
        if v.odds_since
        else "No odds stored.",
        "Intervals are 95%, clustered by match. A segment under 200 selections or 100 "
        "matches is thin: read, not headlined. An edge needs its calibration cross-check "
        "(§15.4) to pass.",
        "",
        f"**Edge test (D80):** {t.status}; kickoffs {t.window_from:%Y-%m-%d} to "
        f"{t.window_to - timedelta(days=1):%Y-%m-%d}, read once after {t.opens_after:%Y-%m-%d}; "
        f"{t.selections} selections on {t.matches} matches so far.",
        "",
    ]
    if v.headline is None:
        return "\n".join([*lines, "No settled selections yet.", ""])
    head = (
        "| segment | selections | matches | CLV | ROI | mean EV | hit − ours | calibration "
        "| reading |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines += ["## All selections", "", head, sep, _row(v.headline), ""]
    lines += ["## CLV by kickoff week (cumulative)", "", "| week | selections | CLV | that week |",
              "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {p.week} | {p.n} | {_iv(p.clv)} | {p.week_clv:+.2%} ({p.week_n}) |"
              for p in v.trend]  # fmt: skip
    lines.append("")
    for seg in v.segments:
        if seg.dimension == "competition":
            continue  # many thin rows; the page has them
        lines += [f"## {seg.title}", "", head, sep, *(_row(r) for r in seg.rows), ""]
    lines += ["## EV distribution", "", "| EV | selections | mean CLV |", "|---|---|---|"]
    for b in v.ev_hist:
        hi = f"{b.hi:.1%}" if b.hi is not None else "+"
        clv = f"{b.clv:+.2%}" if b.clv is not None else "–"
        lines.append(f"| {b.lo:.1%} to {hi} | {b.n} | {clv} |")
    return "\n".join(lines) + "\n"
