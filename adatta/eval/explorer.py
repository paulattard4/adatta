"""Backtest explorer (spec §16.11; D88): slice the walk-forward rows of the five bundles by
league, bundle, season, market, metric, span, team level and confederation, with the naive
base rate on every chart and a per-segment breakdown that flags regressions (§14.1).

The unit is an assembled report under `backtest/reports/<stamp>/`: its `predictions.parquet`
holds every challenger's rows and Phase 1a's (`dixon_coles`) on the same refit plan, and its
`compare_*.csv` / `vs_*.csv` / `gate.json` are the recorded verdicts. The explorer's numbers
use the gate's own arithmetic (`harness.paired`, `backtest.compare`'s rel), so `verify`
reproduces the recorded CSVs exactly.

Owner choices (D88): (1) the five bundles only, widened by D143 to the C2 bundles' reports
(their holdout opens only through C2's own marker); (2) the opened Phase 1b holdout shown,
labelled "opened holdout: read-only, never for tuning"; (3) Phase 1a where stored, plus any
model of the report as the reference; (4) the live period stays on the ops page (P4-d), so
a report with a season from `live_from_season` on is not listed.

Never shown: a window registered and unread. Only `backtest/reports` is read, and a report
with a season inside a locked holdout whose opening marker is absent is refused.

The repo is public: rows stay in R2 and in process memory; nothing match-level is logged.
0 API requests."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import harness, metrics
from adatta.eval import holdout as ho

PREFIX = "backtest/reports"
REFERENCE = "dixon_coles"  # Phase 1a, on the same plan in every report
NAIVE = "naive"  # the league's base rate as of each row's as-of (harness `base_rate`)
METRICS = harness.METRICS
MARKET_OF = {m: m.split(":")[0] for m in METRICS}
SEGMENT_MAX = 0.010  # D18: no segment worse than 1.0%
Z80 = 2.8  # 1.96 + 0.84: the detectable gain at 80% power (GATE_POLICY)
SEGMENTS = ("bundle", "league_id", "season", "team_level", "confederation")
HOLDOUT_LABEL = "opened holdout: read-only, never for tuning"
# competition.country -> confederation (spec §14.1's segment); unknown says so
UEFA = {"England", "Spain", "Italy", "Germany", "France", "Portugal", "Netherlands", "Belgium",
        "Austria", "Scotland", "Turkey", "Czech-Republic", "Denmark", "Switzerland", "Greece",
        "Poland", "Norway", "Sweden", "Croatia", "Serbia", "Ukraine", "Russia",
        "Wales"}  # fmt: skip
OUTCOMES = {"1X2": ("home", "draw", "away"), "OU2.5": ("over",), "BTTS": ("yes",),
            "total": ("over",)}  # fmt: skip


def confederation(country: str | None) -> str:
    if country is None:
        return "unknown"
    return "UEFA" if country in UEFA else "unknown"


# ------------------------------------------------------------------------------- reports


@dataclass(frozen=True)
class Report:
    stamp: str
    run: str
    models: list[str]
    bundles: list[str]
    seasons: list[int]
    span: str  # "dev" or "holdout"
    label: str
    reference: str | None  # the report's own reference run model (vs_*.csv), if any
    verdict: str | None
    holdout_run: str | None
    refit_every_days: int | None


def _bundles_seasons(parts: Sequence[str], bundles: Sequence[str]) -> tuple[set[str], set[int]]:
    bs: set[str] = set()
    ss: set[int] = set()
    for p in parts:
        name = Path(str(p)).name
        for b in bundles:
            m = re.search(rf"_{b}_((?:\d{{4}}-?)+)(?:_s\d+of\d+)?\.parquet$", name)
            if m:
                bs.add(b)
                ss.update(int(x) for x in m.group(1).split("-") if x)
    return bs, ss


def classify(manifest: Mapping[str, Any], cfg: harness.EvalConfig, opened: Callable[[str], bool],
             all_bundles: Sequence[str], shown: Sequence[str] | None = None,
             ) -> tuple[str | None, str]:  # fmt: skip
    """(span, reason): span "dev" or "holdout" when the report is shown, None with the
    reason when it is not (another scope, the live period, or a holdout not opened).
    `shown`: the bundles that may be sliced, the five by default (D88 (1)); D143 adds C2's.
    A holdout opens through the manifest's own `opening` when it names one; a report with a
    bundle outside the five opens only through C2's marker (D143), never the five's."""
    bs, ss = _bundles_seasons(manifest.get("parts") or [], all_bundles)
    five = set(cfg.bundles)
    allowed = set(shown) if shown is not None else five
    if not bs:
        return None, "no part names a bundle"
    if bs - allowed:
        return None, ("outside the five bundles (D88 (1))" if shown is None
                      else "outside the five bundles and C2 (D143)")  # fmt: skip
    if any(s >= cfg.live_from_season for s in ss):
        return None, "the live period stays on the ops page (D88 (4))"
    locked = ss & set(cfg.holdout_seasons)
    if locked:
        named = manifest.get("opening")
        opening = str(named) if named else "phase2" if manifest.get("reference") or "phase2" in str(
            manifest.get("run", "")) else "phase1b"  # fmt: skip
        if bs - five and opening != "c2":
            return None, "a C2 holdout opens only through C2's marker (D143)"
        if opening not in ho.MARKERS:
            return None, f"an unknown opening ({opening})"
        need = {opening, "phase1b"} if opening in ("phase1b", "phase2") else {opening}
        if not all(opened(o) for o in need):
            return None, "a locked holdout not opened"
        if ss - set(cfg.holdout_seasons):
            return None, "mixes holdout and other seasons"
        return "holdout", ""
    return "dev", ""


class Store:
    """Reports listed and loaded from R2 once per process."""

    def __init__(self, store: RawStore, cfg: harness.EvalConfig, all_bundles: Sequence[str],
                 shown: Sequence[str] | None = None) -> None:  # fmt: skip
        self.store, self.cfg, self.all_bundles = store, cfg, list(all_bundles)
        self.shown = None if shown is None else list(shown)
        self._reports: dict[str, Report] | None = None
        self._skipped: dict[str, str] = {}
        self._rows: dict[str, pl.DataFrame] = {}

    def _stamps(self) -> list[str]:
        client = getattr(self.store, "_client", None)
        if client is None:  # a local store (tests): its directory
            root = Path(getattr(self.store, "root", "")) / PREFIX
            return sorted(p.name for p in root.iterdir()) if root.exists() else []
        out: list[str] = []
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=self.store._bucket, Prefix=PREFIX + "/", Delimiter="/")  # type: ignore[attr-defined]  # fmt: skip
        for page in pages:
            out += [p["Prefix"].split("/")[-2] for p in page.get("CommonPrefixes", [])]
        return sorted(out)

    def opened(self, opening: str) -> bool:
        return try_get(self.store, ho.MARKERS[opening]) is not None

    def reports(self) -> dict[str, Report]:
        if self._reports is not None:
            return self._reports
        out: dict[str, Report] = {}
        for stamp in self._stamps():
            raw = try_get(self.store, f"{PREFIX}/{stamp}/manifest.json")
            if raw is None:
                self._skipped[stamp] = "no manifest"
                continue
            man = json.loads(raw)
            span, why = classify(man, self.cfg, self.opened, self.all_bundles, self.shown)
            if span is None:
                self._skipped[stamp] = why
                continue
            bs, ss = _bundles_seasons(man.get("parts") or [], self.all_bundles)
            models = sorted({m for p in man.get("parts") or []
                             for m in [_model_of(str(p), self.all_bundles)] if m})  # fmt: skip
            run = str(man.get("run") or stamp)
            label = f"{stamp[:8]} {run}" + (f" ({HOLDOUT_LABEL})" if span == "holdout" else "")
            out[stamp] = Report(
                stamp=stamp, run=run, models=[REFERENCE, *models], bundles=sorted(bs),
                seasons=sorted(ss), span=span, label=label, reference=man.get("reference"),
                verdict=man.get("verdict"), holdout_run=man.get("holdout_run"),
                refit_every_days=man.get("refit_every_days"),
            )  # fmt: skip
        self._reports = out
        return out

    def skipped(self) -> dict[str, str]:
        self.reports()
        return dict(self._skipped)

    def rows(self, stamp: str) -> pl.DataFrame:
        if stamp not in self.reports():
            raise KeyError(stamp)
        if stamp not in self._rows:
            raw = self.store.get(f"{PREFIX}/{stamp}/predictions.parquet")
            self._rows[stamp] = pl.read_parquet(io.BytesIO(raw))
        return self._rows[stamp]

    def recorded(self, stamp: str, name: str) -> pl.DataFrame | None:
        raw = try_get(self.store, f"{PREFIX}/{stamp}/{name}")
        return None if raw is None else pl.read_csv(io.BytesIO(raw))


def _model_of(part: str, bundles: Sequence[str]) -> str | None:
    name = Path(part).name
    for b in sorted(bundles, key=len, reverse=True):
        m = re.match(rf"(.+)_{b}_\d{{4}}", name)
        if m:
            return m.group(1)
    return None


# --------------------------------------------------------------------------------- naive


def naive_rows(pred: pl.DataFrame, frames: Mapping[str, pl.DataFrame],
               cfg: harness.EvalConfig,
               bundles: Mapping[str, Sequence[int]] | None = None) -> pl.DataFrame:  # fmt: skip
    """The naive baseline on the report's own (match, as-of) pairs: the league's outcome
    frequencies over the matches observable at the as-of (kickoff + the result lag at or
    before it, within the lookback), exactly the harness's `base_rate` model. A row's own
    result is never in its window (it kicks off at or after the as-of). `bundles`: each
    bundle's leagues, the five's by default (D143 adds C2's)."""
    leagues_of = bundles if bundles is not None else cfg.bundles
    keys = pred.filter(pl.col("model") == REFERENCE).select(
        "match_id", "league_id", "season", "kickoff", "as_of", "hg", "ag", "bundle", "cold_start"
    )
    lag = round(cfg.result_available_after_hours * 3600)
    lookback = cfg.lookback_days * int(harness.DAY)
    out: list[dict[str, Any]] = []
    for (bundle,), g in keys.group_by(["bundle"]):
        df = frames[str(bundle)]
        leagues = leagues_of[str(bundle)]
        lidx = {lid: i for i, lid in enumerate(leagues)}
        kick = np.array([round(t.timestamp()) for t in df["kickoff"].to_list()], dtype=np.int64)
        lg = np.array([lidx[x] for x in df["league_id"].to_list()], dtype=np.int64)
        hg, ag = df["hg"].to_numpy(), df["ag"].to_numpy()
        empty = np.zeros(0, dtype=np.int64)
        for (as_of,), h in g.group_by(["as_of"]):
            t = round(as_of.timestamp())
            sel = (kick + lag <= t) & (kick >= t - lookback)
            win = harness.Window(home=empty, away=empty, league=lg[sel], hg=hg[sel], ag=ag[sel],
                                 age_days=np.zeros(int(sel.sum())), team_ids=empty)  # fmt: skip
            cache: dict[int, dict[str, Any]] = {}
            for r in h.iter_rows(named=True):
                li = lidx[int(r["league_id"])]
                if li not in cache:
                    cache[li] = harness._base_rate(win, li, cfg.max_goals)
                mk = cache[li]
                out.append({**r, "model": NAIVE,
                            "p_home": float(mk["1X2"][0]), "p_draw": float(mk["1X2"][1]),
                            "p_away": float(mk["1X2"][2]), "p_over25": float(mk["OU2.5"][0]),
                            "p_btts": float(mk["BTTS"][0]),
                            **metrics.score_markets(mk, int(r["hg"]), int(r["ag"]))})  # fmt: skip
    return pl.DataFrame(out)


def frames(
    session: Any, cfg: harness.EvalConfig, bundles: Mapping[str, Sequence[int]] | None = None
) -> dict[str, pl.DataFrame]:
    """Each bundle's matches as the harness loads them (the naive baseline's training)."""
    every = bundles if bundles is not None else cfg.bundles
    return {b: harness.load_matches(session, list(leagues))[0] for b, leagues in every.items()}


PHASE1A_REPORT = "20261105T162900Z"  # the Phase 1a dev report: its `base_rate` rows
PHASE1A_KEY = f"backtest/phase1a/{PHASE1A_REPORT}/predictions.parquet"
PHASE1A_MAX_GOALS = 10  # its manifest: scored before the cap rose to 15


def naive_check(report: pl.DataFrame, fr: Mapping[str, pl.DataFrame],
                cfg: harness.EvalConfig) -> dict[str, Any]:  # fmt: skip
    """Acceptance 3: `naive_rows` on the Phase 1a report's own (match, as-of) pairs against
    its `base_rate` rows, every metric and probability."""
    keys = report.filter(pl.col("model") == "dixon_coles").with_columns(model=pl.lit(REFERENCE))
    mine = naive_rows(keys, fr, cfg)
    theirs = report.filter(pl.col("model") == "base_rate")
    cols = ["p_home", "p_draw", "p_away", "p_over25", "p_btts", *METRICS]
    j = mine.join(theirs, on=["match_id", "as_of"], how="inner", suffix="_rec")
    worst = {c: float((j[c] - j[f"{c}_rec"]).abs().max()) for c in cols}  # type: ignore[arg-type]
    return {"rows": theirs.height, "matched": j.height, "max_abs_diff": max(worst.values()),
            "by_column": worst}  # fmt: skip


# --------------------------------------------------------------------------------- slices


@dataclass
class Query:
    model: str
    reference: str = REFERENCE
    metric: str = "1X2:log_loss"
    leagues: list[int] = field(default_factory=list)
    bundles: list[str] = field(default_factory=list)
    seasons: list[int] = field(default_factory=list)
    start: datetime | None = None
    end: datetime | None = None
    by: str = "league_id"
    team_levels: list[str] = field(default_factory=list)
    confederations: list[str] = field(default_factory=list)


def attach(pred: pl.DataFrame, league_country: Mapping[int, str | None],
           team_level: Mapping[int, str]) -> pl.DataFrame:  # fmt: skip
    """Segment columns: team level (the home side's `team.team_level`) and confederation
    (`competition.country` by the fixed map)."""
    conf = {k: confederation(v) for k, v in league_country.items()}
    return pred.with_columns(
        team_level=pl.col("home").replace_strict(team_level, default="unknown",
                                                 return_dtype=pl.Utf8),
        confederation=pl.col("league_id").replace_strict(conf, default="unknown",
                                                         return_dtype=pl.Utf8),
    )  # fmt: skip


def select_rows(pred: pl.DataFrame, q: Query) -> pl.DataFrame:
    f = pl.lit(True)
    if q.leagues:
        f &= pl.col("league_id").is_in(q.leagues)
    if q.bundles:
        f &= pl.col("bundle").is_in(q.bundles)
    if q.seasons:
        f &= pl.col("season").is_in(q.seasons)
    if q.start is not None:
        f &= pl.col("kickoff") >= q.start
    if q.end is not None:
        f &= pl.col("kickoff") < q.end
    if q.team_levels:
        f &= pl.col("team_level").is_in(q.team_levels)
    if q.confederations:
        f &= pl.col("confederation").is_in(q.confederations)
    return pred.filter(f)


def _num(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def versus(g: pl.DataFrame, metric: str, a: str, b: str) -> dict[str, Any]:
    """a against b, the gate's arithmetic: `harness.paired` (mean per-match difference, 95%)
    and `backtest.compare`'s rel (difference / b's mean). Negative favours a."""
    if g.filter(pl.col("model") == a).height == 0 or g.filter(pl.col("model") == b).height == 0:
        return {"n": 0, "a": None, "b": None, "diff": None, "lo": None, "hi": None, "rel": None,
                "rel_lo": None, "rel_hi": None, "detectable_rel": None}  # fmt: skip
    p = harness.paired(g, metric, a, b)
    base = float(g.filter(pl.col("model") == b)[metric].mean())  # type: ignore[arg-type]
    wide = (g.filter(pl.col("model").is_in([a, b]))
            .pivot(on="model", index="match_id", values=metric).drop_nulls())  # fmt: skip
    d = (wide[a] - wide[b]).to_numpy()
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    detect = Z80 * sd / math.sqrt(len(d)) / base if len(d) > 1 else float("nan")
    return {"n": int(p["n"]), "a": _num(base + p["mean_diff"]), "b": _num(base),
            "diff": _num(p["mean_diff"]), "lo": _num(p["lo"]), "hi": _num(p["hi"]),
            "rel": _num(p["mean_diff"] / base), "rel_lo": _num(p["lo"] / base),
            "rel_hi": _num(p["hi"] / base), "detectable_rel": _num(detect)}  # fmt: skip


def breakdown(pred: pl.DataFrame, q: Query) -> list[dict[str, Any]]:
    """One row per segment of `q.by` (warm matches), then the cold-start segment: n, the
    model against the reference and against the naive, a worse flag (rel above +1.0%, D18)
    and a small flag (a 1.0% regression is not detectable at 80% power). Worst first."""
    warm = pred.filter(~pl.col("cold_start"))
    rows = []
    for (v,), g in warm.group_by([q.by]):
        rows.append(_seg(str(v), g, q))
    rows.sort(key=lambda r: -(r["vs_reference"]["rel"] if r["vs_reference"]["rel"] is not None
                              else -1e9))  # fmt: skip
    cold = pred.filter(pl.col("cold_start"))
    if cold.height:
        rows.append({**_seg("cold start", cold, q), "cold_start": True})
    return rows


def _seg(name: str, g: pl.DataFrame, q: Query) -> dict[str, Any]:
    vr, vn = versus(g, q.metric, q.model, q.reference), versus(g, q.metric, q.model, NAIVE)
    rel, det = vr["rel"], vr["detectable_rel"]
    return {"segment": name, "n": vr["n"], "vs_reference": vr, "vs_naive": vn,
            "naive": vn["b"], "cold_start": False,
            "worse": rel is not None and rel > SEGMENT_MAX,
            "small": det is None or det > SEGMENT_MAX}  # fmt: skip


def monthly(pred: pl.DataFrame, q: Query) -> list[dict[str, Any]]:
    """Mean score by kickoff month (warm) for the model, the reference and the naive, with
    the model's 95% interval on its mean."""
    warm = pred.filter(~pl.col("cold_start")).with_columns(
        month=pl.col("kickoff").dt.strftime("%Y-%m")
    )
    out = []
    for (month,), g in sorted(warm.group_by(["month"]), key=lambda x: str(x[0][0])):
        row: dict[str, Any] = {"month": month}
        for key, m in (("model", q.model), ("reference", q.reference), ("naive", NAIVE)):
            s = g.filter(pl.col("model") == m)[q.metric].drop_nulls()
            row[key] = _num(float(s.mean())) if len(s) else None  # type: ignore[arg-type]
            if key == "model":
                se = float(s.std()) / math.sqrt(len(s)) if len(s) > 1 else float("nan")  # type: ignore[arg-type]
                row["n"] = len(s)
                row["lo"] = _num(row[key] - 1.96 * se) if row[key] is not None else None
                row["hi"] = _num(row[key] + 1.96 * se) if row[key] is not None else None
        out.append(row)
    return out


def reliability(pred: pl.DataFrame, q: Query, outcome: str,
                bins: int = 10) -> dict[str, list[dict[str, Any]]]:  # fmt: skip
    """Forecast against observed by tenth of probability (as `holdout.reliability`), warm
    matches, for the model, the reference and the naive. Over 2.5 for the total goals."""
    market = MARKET_OF[q.metric]
    col, hit = {
        ("1X2", "home"): ("p_home", pl.col("hg") > pl.col("ag")),
        ("1X2", "draw"): ("p_draw", pl.col("hg") == pl.col("ag")),
        ("1X2", "away"): ("p_away", pl.col("hg") < pl.col("ag")),
        ("OU2.5", "over"): ("p_over25", pl.col("hg") + pl.col("ag") > 2),
        ("total", "over"): ("p_over25", pl.col("hg") + pl.col("ag") > 2),
        ("BTTS", "yes"): ("p_btts", (pl.col("hg") > 0) & (pl.col("ag") > 0)),
    }[(market, outcome)]
    warm = pred.filter(~pl.col("cold_start"))
    out: dict[str, list[dict[str, Any]]] = {}
    for key, m in (("model", q.model), ("reference", q.reference), ("naive", NAIVE)):
        g = (warm.filter(pl.col("model") == m)
             .with_columns(bin=(pl.col(col) * bins).floor().clip(0, bins - 1), hit=hit)
             .group_by("bin").agg(pl.len().alias("n"), pl.col(col).mean().alias("predicted"),
                                  pl.col("hit").mean().alias("observed"))
             .sort("bin"))  # fmt: skip
        out[key] = [{"lo": r["bin"] / bins, "hi": (r["bin"] + 1) / bins, "n": int(r["n"]),
                     "predicted": float(r["predicted"]), "observed": float(r["observed"])}
                    for r in g.iter_rows(named=True)]  # fmt: skip
    return out


def facets(pred: pl.DataFrame) -> dict[str, list[Any]]:
    one = pred.filter(pl.col("model") == REFERENCE)
    return {c: sorted(one[c].unique().to_list()) for c in SEGMENTS} | {
        "months": [str(one["kickoff"].min()), str(one["kickoff"].max())]
    }


def explore(pred: pl.DataFrame, q: Query, outcome: str | None = None) -> dict[str, Any]:
    """Everything one view needs for a slice."""
    models = set(pred["model"].unique().to_list())
    for m in (q.model, q.reference):
        if m not in models:
            raise ValueError(f"{m} is not in this report")
    if q.metric not in METRICS:
        raise ValueError(f"unknown metric {q.metric}")
    if q.by not in SEGMENTS:
        raise ValueError(f"unknown segment {q.by}")
    s = select_rows(pred, q)
    warm = s.filter(~pl.col("cold_start"))
    market = MARKET_OF[q.metric]
    oc = outcome if outcome in OUTCOMES[market] else OUTCOMES[market][0]
    return {
        "n": warm.filter(pl.col("model") == REFERENCE).height,
        "n_cold": s.filter(pl.col("cold_start") & (pl.col("model") == REFERENCE)).height,
        "vs_reference": versus(warm, q.metric, q.model, q.reference),
        "vs_naive": versus(warm, q.metric, q.model, NAIVE),
        "reference_vs_naive": versus(warm, q.metric, q.reference, NAIVE),
        "breakdown": breakdown(s, q),
        "monthly": monthly(s, q),
        "outcome": oc,
        "outcomes": list(OUTCOMES[market]),
        "reliability": reliability(s, q, oc),
    }


# ------------------------------------------------------------------------------- checks


def recorded_rows(rec: pl.DataFrame) -> pl.DataFrame:
    """A recorded compare CSV's rows that the explorer's breakdown covers."""
    return rec.filter(pl.col("segment_type").is_in(["all", "bundle", "league_id",
                                                    "cold_start"]))  # fmt: skip


def verify(pred: pl.DataFrame, rec: pl.DataFrame, a: str, b: str) -> dict[str, Any]:
    """Acceptance 1: the explorer's numbers against a recorded compare CSV, segment by
    segment and metric by metric. Returns the largest absolute differences."""
    worst = {"rel": 0.0, "rel_lo": 0.0, "rel_hi": 0.0, "n": 0}
    warm, cold = pred.filter(~pl.col("cold_start")), pred.filter(pl.col("cold_start"))
    checked = 0
    for r in recorded_rows(rec).iter_rows(named=True):
        st, seg = r["segment_type"], str(r["seg"])
        g = {"all": warm, "cold_start": cold}.get(st)
        if g is None:
            col = pl.col(st).cast(pl.Utf8)
            g = warm.filter(col == seg)
        v = versus(g, r["metric"], a, b)
        if v["n"] == 0:
            raise AssertionError(f"segment {st}={seg} is empty in the explorer")
        worst["n"] = max(worst["n"], abs(v["n"] - int(r["n"])))
        for k in ("rel", "rel_lo", "rel_hi"):
            worst[k] = max(worst[k], abs(float(v[k]) - float(r[k])))
        checked += 1
    return {"rows": checked, **worst}


def verdict_kind(verdict: str) -> str:
    """D143's filter: "pass" or "fail" as the verdict cell starts, else "partial" (some of a
    test's parts passed, e.g. "9 of 13 leagues pass")."""
    v = verdict.strip().lower()
    return "pass" if v.startswith("pass") else "fail" if v.startswith("fail") else "partial"


def window_kind(window: str) -> str:
    """D143's filter: "dev", "holdout" (the 2024/25-2025/26 seasons), "live" (2026/27) or
    "other", from the register's window cell."""
    w = window.strip().lower()
    if w.startswith("dev"):
        return "dev"
    if "holdout" in w or "2024/25-2025/26" in w:
        return "holdout"
    if "2026/27" in w or "live" in w:
        return "live"
    return "other"


def register(path: Path = Path("docs/TEST_REGISTER.md")) -> list[dict[str, str]]:
    """The register's closed rows (the other experiments, D88 (1) (a)): verdicts only, each
    with D143's window and verdict kinds."""
    if not path.exists():
        return []
    out = []
    head = ("n", "date", "item", "window", "result", "verdict", "source")
    closed = False
    for line in path.read_text().splitlines():
        if line.startswith("## Closed"):
            closed = True
        elif line.startswith("## "):
            closed = False
        if closed and re.match(r"^\| \d+ \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            # rows 96-106 (2026-12-24 to 27) were written without the source cell; the
            # register is append-only, so a missing cell reads as blank, not as an error
            row = dict(zip(head, (cells + [""] * 7)[:7], strict=True))
            row["window_kind"] = window_kind(row.get("window", ""))
            row["verdict_kind"] = verdict_kind(row.get("verdict", ""))
            out.append(row)
    return out


def open_register(path: Path = Path("docs/TEST_REGISTER.md")) -> list[dict[str, str]]:
    """The register's open rows (D143): pre-registered, not read. Their columns are what
    was registered (item, decision, window, gate) and when they are read; there is no
    result or verdict column, so no score can reach the page."""
    if not path.exists():
        return []
    out = []
    head = ("id", "item", "decision", "window", "gate", "read")
    in_open = False
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            in_open = line.startswith("## Open")
        if in_open and re.match(r"^\| O\d+ \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out.append(dict(zip(head, (cells + [""] * 6)[:6], strict=True)))
    return out


# ----------------------------------------------------------------------------------- CLI


CHECKS = (  # acceptance 1: (stamp, compare CSV, model a, model b, the register row)
    ("20261111T143819Z", "compare_phase1b_strength_open_xg.csv", "phase1b_strength_open_xg",
     REFERENCE, "row 9, Phase 1b holdout, pass: log loss -0.48% [-0.76%, -0.20%], RPS -0.75%"),
    ("20261106T161314Z", "compare_phase1b_strength_open.csv", "phase1b_strength_open",
     REFERENCE, "row 3, Phase 1b vs 1a on dev, fail: log loss +0.03% [-0.05, +0.11]"),
    ("20261113T081402Z", "vs_phase1b_strength_open_xg_ctx-style__phase1b_strength_open_xg.csv",
     "phase1b_strength_open_xg_ctx-style", "phase1b_strength_open_xg",
     "row 17, Phase 2 G7 style on dev, pass: total CRPS -0.12% [-0.18%, -0.05%]"),
    # D143: the C2 reports, the same row format
    ("20261126T191651Z", "compare_phase1b_strength_open_xg.csv", "phase1b_strength_open_xg",
     REFERENCE, "C2 holdout (BEYOND_LEAGUES (g), 2026-11-26), rejected: pooled 1X2 log loss "
     "-0.38% [-0.81%, +0.06%], RPS -0.50% [-1.18%, +0.18%]"),
    ("20261126T000658Z", "compare_phase1b_strength_open_xg.csv", "phase1b_strength_open_xg",
     REFERENCE, "C2 dev, Phase 1b vs 1a (BEYOND_LEAGUES C2)"),
)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import c2

    ap = argparse.ArgumentParser(prog="python -m adatta.eval.explorer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("verify")
    sub.add_parser("naive-check")
    args = ap.parse_args(argv)
    cfg = harness.load_config()
    all_bundles = [*cfg.bundles, *c2.load_config().bundles]
    st = Store(make_store(get_settings()), cfg, all_bundles, shown=all_bundles)  # D143
    if args.cmd == "list":
        for r in st.reports().values():
            print(f"{r.stamp} {r.span:8} {','.join(r.models)} {r.seasons}")
        for k, why in st.skipped().items():
            print(f"{k} not shown: {why}")
        return
    if args.cmd == "naive-check":
        from adatta.db.session import get_session

        raw = try_get(st.store, PHASE1A_KEY)
        if raw is None:  # stored once (D88: rows live in R2, not the repo)
            local = Path("reports/baseline") / PHASE1A_REPORT / "predictions.parquet"
            raw = local.read_bytes()
            st.store.put(PHASE1A_KEY, raw)
        rep = pl.read_parquet(io.BytesIO(raw))
        with get_session() as s:
            fr = frames(s, cfg)
            s.rollback()
        # the report was scored before the cap rose to 15 (2026-11-06 09:05, 1365799); every
        # report under backtest/reports is later, so the explorer's naive uses the config's
        cap = PHASE1A_MAX_GOALS
        got = naive_check(rep, fr, cfg.model_copy(update={"max_goals": cap}))
        got["max_goals"] = cap
        print(json.dumps(got))
        if got["matched"] != got["rows"] or got["max_abs_diff"] > 1e-9:
            raise SystemExit("the naive baseline differs from the Phase 1a report's base rate")
        return
    for stamp, csv, a, b, row in CHECKS:
        rec = st.recorded(stamp, csv)
        if rec is None:
            raise SystemExit(f"{stamp}/{csv} is missing")
        got = verify(st.rows(stamp), rec, a, b)
        head = recorded_rows(rec).filter((pl.col("segment_type") == "all")
                                         & pl.col("metric").is_in(["1X2:log_loss", "1X2:rps",
                                                                   "total:crps"]))  # fmt: skip
        line = "; ".join(f"{h['metric']} {h['rel']:+.2%} [{h['rel_lo']:+.2%}, {h['rel_hi']:+.2%}]"
                         for h in head.iter_rows(named=True))  # fmt: skip
        ok = got["n"] == 0 and max(got["rel"], got["rel_lo"], got["rel_hi"]) < 1e-12
        print(json.dumps({"stamp": stamp, "register": row, "explorer": line, **got,
                          "equal": ok}))  # fmt: skip
        if not ok:
            raise SystemExit(f"{stamp}: the explorer differs from the recorded verdict")
    print(f"verified at {datetime.now(UTC):%Y-%m-%dT%H:%MZ}")


if __name__ == "__main__":
    main()
