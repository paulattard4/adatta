"""Opening the locked holdout, once per opening, and the pre-registered Phase 1b promotion
gate (spec §14.3; D18, D28; `config/evaluation.yml` phase1b_gate). D30: a second opening for
the Phase 2 promotion, its own marker, judged with the D36 gate (`config/phase2_gate.yml`).
C2 step 2 (g), D52: an opening for the eight C2 bundles, judged per top flight with
`config/c2_gate.yml`.

A holdout run first claims a marker in the store. Every later step of the same run (refit
jobs, their reruns, assembly) checks the marker carries its run id; any other run is refused.
Only `unlock` issues the `HoldoutKey` that `harness.refit_plan` needs for holdout seasons.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
import yaml

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import harness
from adatta.eval.harness import HoldoutKey, HoldoutLocked, Phase1bGate

MARKER = "backtest/holdout/opened.json"  # the Phase 1b opening (2026-11-11)
MARKERS = {
    "phase1b": MARKER,
    "phase2": "backtest/holdout/opened_phase2.json",  # D30
    "cups": "backtest/holdout/opened_cups.json",  # Stage A/B: the cup ties, once
    "cups_b": "backtest/holdout/opened_cups_b.json",  # D151: the other countries' cups, once
    "cups_outside": "backtest/holdout/opened_cups_outside.json",  # D162: five cups' outside ties
    "international": "backtest/holdout/opened_international.json",  # Stage D, once
    "women": "backtest/holdout/opened_women.json",  # D117: women's internationals, once
    "youth_int": "backtest/holdout/opened_youth_int.json",  # D160: youth internationals, once
    "c2": "backtest/holdout/opened_c2.json",  # C2 step 2 (g), D52: the eight C2 bundles
    "uefa": "backtest/holdout/opened_uefa.json",  # C2 step 4 (e), D58: UEFA between bundles
    "uefa_wide": "backtest/holdout/opened_uefa_wide.json",  # D136: C1 wide, once
    "p6a": "backtest/holdout/opened_p6a.json",  # Phase 6 wave A step 2 (f), D103
    "p6a_retest": "backtest/holdout/opened_p6a_retest.json",  # D105, after 2028-07-01
    "p6b": "backtest/holdout/opened_p6b.json",  # Phase 6 wave B step 2 (f), D108
    "p6b_retest": "backtest/holdout/opened_p6b_retest.json",  # D108 (2) (a), after 2028-07-01
    "p6c": "backtest/holdout/opened_p6c.json",  # Phase 6 wave C (f), D120: the third tiers
    "p6c_retest": "backtest/holdout/opened_p6c_retest.json",  # D120 retest, after 2028-07-01
    "p6d": "backtest/holdout/opened_p6d.json",  # Phase 6 wave D (f), D120: the Americas, once
    "p6d_retest": "backtest/holdout/opened_p6d_retest.json",  # D120 retest, after 2028-07-01
    "p6e": "backtest/holdout/opened_p6e.json",  # wave D second half (f), D120: 25 leagues, once
    "p6e_retest": "backtest/holdout/opened_p6e_retest.json",  # D120 retest, after 2028-07-01
    "youth_club": "backtest/holdout/opened_youth_club.json",  # D121 (f): 13 youth leagues, once
    "youth_club_retest": "backtest/holdout/opened_youth_club_retest.json",  # D121, after 2028-07
    "wclub": "backtest/holdout/opened_wclub.json",  # D119 (f): the women's club leagues, once
    "wclub_nwsl": "backtest/holdout/opened_wclub_nwsl.json",  # D146: USA's NWSL, once
    "wclub_retest": "backtest/holdout/opened_wclub_retest.json",  # D119 (h), after 2028-07-01
    "tier2": "backtest/holdout/opened_tier2.json",  # D152: the second divisions, once
    "p6m": "backtest/holdout/opened_p6m.json",  # D109, after 2027-12-31
    "goal_level_1": "backtest/holdout/opened_goal_level_1.json",  # D110, after 2027-03-02
    "goal_level_2": "backtest/holdout/opened_goal_level_2.json",  # D110, after 2027-06-15
}
C2_GATE_FILE = "config/c2_gate.yml"
C2_RETEST_GATE_FILE = "config/c2_retest_gate.yml"  # D54 (h): the 1b retest, 2026/27-2027/28


def _marker(opening: str) -> str:
    if opening not in MARKERS:
        raise ValueError(f"unknown holdout opening {opening!r}; known: {sorted(MARKERS)}")
    return MARKERS[opening]


def claim(store: RawStore, run_id: str, model: str, commit: str, opening: str = "phase1b",
          models: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """Open the holdout for `run_id`, once per opening. Refused if another run has made this
    opening; the same run id may claim again (a rerun of its first job). The Phase 2 opening
    (D30) needs the 1b opening first and never touches its marker; `models` are the specs
    its run may score (the challenger `model` and the 1b reference)."""
    key = _marker(opening)
    raw = try_get(store, key)
    if raw is not None:
        marker: dict[str, Any] = json.loads(raw)
        if marker["run_id"] != run_id:
            raise HoldoutLocked(
                f"the holdout's {opening} opening was made by run {marker['run_id']} "
                f"({marker['model']}, {marker['opened_at']}); it is made once"
            )
        return marker
    if opening != "phase1b" and try_get(store, MARKER) is None:
        raise HoldoutLocked("the Phase 1b opening comes first (D30)")
    marker = {"run_id": run_id, "model": model, "commit": commit, "opening": opening,
              "models": sorted(set(models or [model])),
              "opened_at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
    store.put(key, json.dumps(marker).encode())
    return marker


# D165 (docs/GATE_POLICY.md "D165"): a new challenger, fixed on dev, may read an opened holdout
# once. Each opening keeps a tally of those reads; from the fourth the interval is 99%.
REREAD_PREFIX = "backtest/holdout/d165"
TALLY_FREE = 3
Z95 = 1.959963984540054
Z99 = 2.5758293035489004


def tally_key(opening: str) -> str:
    _marker(opening)
    return f"{REREAD_PREFIX}/{opening}.json"


def tally(store: RawStore, opening: str) -> list[dict[str, Any]]:
    """The D165 reads of an opening, in order (earlier, pre-D165 reads are not counted)."""
    raw = try_get(store, tally_key(opening))
    return list(json.loads(raw)["reads"]) if raw is not None else []


def reread_z(rank: int) -> float:
    """The two-sided critical value for the rank-th D165 read of an opening."""
    if rank < 1:
        raise ValueError("ranks start at 1")
    return Z95 if rank <= TALLY_FREE else Z99


def claim_reread(store: RawStore, opening: str, challenger: str, run_id: str, model: str,
                 commit: str, *, changed_from: str | None = None,
                 prompted_by_holdout: bool = False,
                 models: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """Register `challenger`'s one read of an opened holdout (D165 rules 1-4) and return its
    tally entry: rank, critical value z and interval. The same run may claim again (a rerun
    of its first job). Refused: an unopened holdout (claim it as usual); a challenger already
    read by another run; a version changed from one already judged on this opening, or one
    prompted by a holdout result (both go to the fresh window, rule 3). `models`: the specs
    the run may score (the challenger and its comparator refitted beside it)."""
    if try_get(store, _marker(opening)) is None:
        raise HoldoutLocked(f"the {opening} holdout is unopened: claim it as usual")
    reads = tally(store, opening)
    for r in reads:
        if r["challenger"] == challenger:
            if r["run_id"] != run_id:
                raise HoldoutLocked(
                    f"{challenger} read the {opening} holdout once (run {r['run_id']}, "
                    f"{r['read_at']}); it is never re-read"
                )
            return r
    if prompted_by_holdout:
        raise HoldoutLocked(f"{challenger} was prompted by a holdout result: it is judged on "
                            "its fresh window (D165 rule 3)")  # fmt: skip
    judged = {r["challenger"] for r in reads} | {r["model"] for r in reads}
    first = json.loads(store.get(_marker(opening)))
    judged |= {first["model"], *first.get("models", [])}
    if changed_from is not None and changed_from in judged:
        raise HoldoutLocked(f"{challenger} is a changed version of {changed_from}, already "
                            f"judged on the {opening} holdout: it is judged on its fresh "
                            "window (D165 rule 3)")  # fmt: skip
    rank = len(reads) + 1
    z = reread_z(rank)
    entry = {"challenger": challenger, "run_id": run_id, "model": model, "commit": commit,
             "models": sorted(set(models or []) | {model}),
             "changed_from": changed_from, "rank": rank, "z": z,
             "interval": round(math.erf(z / math.sqrt(2.0)), 4),
             "read_at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
    store.put(
        tally_key(opening), json.dumps({"opening": opening, "reads": [*reads, entry]}).encode()
    )
    return entry


def unlock_reread(store: RawStore, run_id: str, model: str, opening: str) -> HoldoutKey:
    """The key for a run with a D165 read of this opening, for one of the specs it registered."""
    for r in tally(store, opening):
        allowed = r.get("models") or [r["model"]]
        if r["run_id"] == run_id and model in allowed:
            return HoldoutKey(run_id, opening, tuple(allowed))
    raise HoldoutLocked(f"run {run_id} ({model}) has no D165 read of the {opening} holdout; "
                        "claim_reread first")  # fmt: skip


def unlock(store: RawStore, run_id: str, model: str, opening: str = "phase1b") -> HoldoutKey:
    """The key for a run that has made this opening, for one of the specs it may score."""
    raw = try_get(store, _marker(opening))
    if raw is None:
        raise HoldoutLocked(f"the holdout's {opening} opening has not been claimed; run the "
                            "claim step first")  # fmt: skip
    marker = json.loads(raw)
    allowed = marker.get("models") or [marker["model"]]
    if marker["run_id"] != run_id or model not in allowed:
        raise HoldoutLocked(
            f"the holdout's {opening} opening belongs to run {marker['run_id']} "
            f"({', '.join(allowed)}), not {run_id} ({model})"
        )
    return HoldoutKey(run_id, opening)


def verdict(cmp: pl.DataFrame, gate: Phase1bGate) -> tuple[str, list[dict[str, Any]]]:
    """Apply the gate to a `backtest.compare` table (challenger vs Phase 1a, warm matches).
    Returns ("champion" | "rejected", checks); every check has name, value, limit, passed.
    rel < 0 means the challenger is better."""
    if gate.paired_interval != 0.95:
        raise ValueError("compare() reports 95% intervals; the gate asks for another level")
    checks: list[dict[str, Any]] = []
    overall = cmp.filter(pl.col("segment_type") == "all")
    for metric, gain in (("1X2:log_loss", gate.min_rel_logloss_gain_1x2),
                         ("1X2:rps", gate.min_rel_rps_gain)):  # fmt: skip
        row = overall.filter(pl.col("metric") == metric)
        if row.height != 1:
            raise ValueError(f"no overall row for {metric}")
        r = row.row(0, named=True)
        checks.append({"name": f"overall {metric} gain", "value": r["rel"], "limit": -gain,
                       "passed": r["rel"] < -gain})  # fmt: skip
        checks.append({"name": f"overall {metric} interval upper bound", "value": r["rel_hi"],
                       "limit": 0.0, "passed": r["rel_hi"] < 0.0})  # fmt: skip
    seg = cmp.filter(
        (pl.col("segment_type") == "league_id") & pl.col("metric").is_in(gate.segment_metrics)
    )
    leagues = seg["seg"].unique().to_list()
    missing = [
        (lg, m)
        for lg in leagues
        for m in gate.segment_metrics
        if seg.filter((pl.col("seg") == lg) & (pl.col("metric") == m)).height == 0
    ]
    if not leagues or missing:
        raise ValueError(f"segment table incomplete: {missing or 'no league segments'}")
    for r in seg.sort("seg", "metric").iter_rows(named=True):
        checks.append({"name": f"league {r['seg']} {r['metric']}", "value": r["rel"],
                       "limit": gate.max_segment_rel_worse,
                       "passed": r["rel"] <= gate.max_segment_rel_worse})  # fmt: skip
    return ("champion" if all(c["passed"] for c in checks) else "rejected"), checks


def reliability(pred: pl.DataFrame) -> pl.DataFrame:
    """Reliability per 1X2 outcome for every model (acceptance item 4), warm matches."""
    return pl.concat([harness.reliability(pred, m).with_columns(model=pl.lit(m))
                      for m in sorted(pred["model"].unique())])  # fmt: skip


class C2Gate(Phase1bGate):
    """The C2 holdout gate (D52): D18 with D28's segments, per top flight, pooled over those
    that pass their segments (`segment_fail` league_alone, choice 3a)."""

    segment_fail: Literal["league_alone"]
    top_flights: list[int]


def load_c2_gate(path: Path | str = C2_GATE_FILE) -> C2Gate:
    return C2Gate(**yaml.safe_load(Path(path).read_text())["c2_gate"])


def c2_verdict(cmp: pl.DataFrame, pooled: Callable[[list[int]], pl.DataFrame],
               gate: C2Gate) -> dict[str, Any]:  # fmt: skip
    """D52 on a `backtest.compare` table of the production spec vs Phase 1a over the eight
    top flights (warm matches). Step 1: a top flight with any D28 segment worse than the
    limit is rejected alone. Step 2: `pooled(leagues)` compares over the top flights left;
    D18 there (gain on 1X2 log loss and RPS, interval excluding zero) makes each of them
    champion, else every top flight is rejected. Returns the verdict per league with
    reasons, the checks of both steps, and "champion" overall if any league is."""
    seen = {int(x) for x in cmp.filter(pl.col("segment_type") == "league_id")["seg"].to_list()}
    if seen != set(gate.top_flights):
        raise ValueError(f"league segments {sorted(seen)} are not the gate's top flights "
                         f"{sorted(gate.top_flights)}")  # fmt: skip
    _, checks = verdict(cmp, gate)
    segments = [c for c in checks if c["name"].startswith("league ")]
    failed_seg: dict[int, list[str]] = {}
    for c in segments:
        if not c["passed"]:
            failed_seg.setdefault(int(c["name"].split()[1]), []).append(c["name"])
    kept = sorted(lg for lg in gate.top_flights if lg not in failed_seg)
    pooled_checks: list[dict[str, Any]] = []
    if kept:
        _, kc = verdict(pooled(kept), gate)
        pooled_checks = [{**c, "name": f"pooled {c['name']}"} for c in kc
                         if c["name"].startswith("overall ")]  # fmt: skip
    pooled_ok = bool(kept) and all(c["passed"] for c in pooled_checks)
    pooled_fail = [c["name"] for c in pooled_checks if not c["passed"]] or (
        [] if kept else ["no top flight left after the segment rule"]
    )
    leagues = {
        lg: ({"status": "rejected", "reasons": failed_seg[lg]} if lg in failed_seg
             else {"status": "champion", "reasons": []} if pooled_ok
             else {"status": "rejected", "reasons": pooled_fail})
        for lg in gate.top_flights
    }  # fmt: skip
    champions = [lg for lg, v in leagues.items() if v["status"] == "champion"]
    return {
        "verdict": "champion" if champions else "rejected",
        "leagues": leagues,
        "pooled_over": kept,
        "checks": segments + pooled_checks,
        "failed": [c["name"] for c in segments + pooled_checks if not c["passed"]],
    }
