"""D159 (D158 part 6; docs/BEYOND_LEAGUES_PLAN.md "Part 6 drafted and approved"): women's
internationals served blended with base rates by experience class, `config/women_blend_gate.yml`;
and D160, men's youth internationals on the same route (`config/youth_blend_gate.yml`). Each is a
`Line`: its gate, its targets module (national_women, national_youth), its records.

P = w_c x M + (1 - w_c) x B_c: M is D118's v2 score matrix (adatta.model.national_women,
unchanged), c the (home, away) experience pair, B_c that class's score counts over the refit's
training rows smoothed toward the pooled matrix. Numpy only (and scipy for the weights): the
serving side runs inside the capture tick.

A side's experience is its matches in the women's targets before the reference time: a
training row's own kickoff, a forecast's refit (its training rows). Observable at that time,
so no leakage.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy.stats import poisson
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.db import models

Arr = NDArray[np.float64]

GATE = "config/women_blend_gate.yml"
COMPONENT = MODEL = "women_blend"
WINDOW = "live"
PROVISIONAL = "provisional"
PREFIX = "women_blend"
LEVELS = ("new", "developing", "established")
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Line:
    """One line served by this route: its gate, its weights record, its live refits and its
    targets module (`targets`, `refit_key`, `DEV`, `HOLDOUT`, `WARM_FROM`, `model_name`)."""

    name: str  # women | youth
    gate: str  # the gate file; its top key is `<name>_blend_gate`
    component: str  # the weights' model_run component and model name; the store prefix
    live_component: str  # the live refits' model_run component; the serving key
    serve_prefix: str  # the live refits' draws in R2
    module: str  # the targets module
    label: str  # in messages

    def mod(self) -> Any:
        return import_module(self.module)


WOMEN = Line("women", GATE, COMPONENT, "women", "serving/women", "adatta.model.national_women",
             "women's")  # fmt: skip
YOUTH = Line("youth", "config/youth_blend_gate.yml", "youth_blend", "youth_int",
             "serving/youth_int", "adatta.model.national_youth",
             "youth internationals'")  # fmt: skip
LINES = (WOMEN, YOUTH)


@cache
def _gate(path: str) -> dict[str, Any]:
    with open(ROOT / path) as f:
        raw = yaml.safe_load(f)
    out: dict[str, Any] = next(v for k, v in raw.items() if k.endswith("_blend_gate"))
    return out


def gate(path: str = GATE, line: Line | None = None) -> dict[str, Any]:
    return _gate(line.gate if line is not None else path)


def classes(line: Line = WOMEN) -> tuple[str, ...]:
    return tuple(gate(line=line)["classes"])


def level(n: int, cuts: tuple[int, int] | None = None, line: Line = WOMEN) -> str:
    lo, hi = cuts or tuple(gate(line=line)["cuts"])
    return LEVELS[0] if n < lo else LEVELS[1] if n < hi else LEVELS[2]


def class_of(n_home: int, n_away: int, line: Line = WOMEN) -> str:
    return f"{level(n_home, line=line)}-{level(n_away, line=line)}"


# ---------------------------------------------------------------------------- experience


def side_counts(train: pl.DataFrame) -> dict[int, int]:
    """Side -> its matches among `train` (a forecast's experience at the refit)."""
    out: dict[int, int] = defaultdict(int)
    for h, a in zip(train["home"].to_list(), train["away"].to_list(), strict=True):
        out[int(h)] += 1
        out[int(a)] += 1
    return dict(out)


def earlier(rows: pl.DataFrame) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per row, each side's matches among `rows` kicking off strictly before it (a training
    row's experience at its own kickoff)."""
    when: dict[int, list[Any]] = defaultdict(list)
    ks, hs, as_ = rows["kickoff"].to_list(), rows["home"].to_list(), rows["away"].to_list()
    for k, h, a in zip(ks, hs, as_, strict=True):
        when[int(h)].append(k)
        when[int(a)].append(k)
    for v in when.values():
        v.sort()
    nh = np.array([bisect_left(when[int(h)], k) for k, h in zip(ks, hs, strict=True)], np.int64)
    na = np.array([bisect_left(when[int(a)], k) for k, a in zip(ks, as_, strict=True)], np.int64)
    return nh, na


# --------------------------------------------------------------------------- base rates


def _counts(hg: NDArray[np.int64], ag: NDArray[np.int64], goals: int) -> Arr:
    c = np.zeros((goals + 1, goals + 1))
    np.add.at(c, (np.minimum(hg, goals), np.minimum(ag, goals)), 1.0)
    return c


def base(train: pl.DataFrame, goals: int | None = None, a: float | None = None,
         line: Line = WOMEN) -> dict[str, Arr]:  # fmt: skip
    """Class -> B_c over the training rows, and "pooled": the pooled counts smoothed toward
    the independent Poisson at their mean goals, each class's toward the pooled matrix, both
    with `a` pseudo-matches. Every cell is positive."""
    g = int(gate(line=line)["max_goals"]) if goals is None else goals
    a = float(gate(line=line)["smoothing_a"]) if a is None else a
    hg, ag = train["hg"].to_numpy().astype(np.int64), train["ag"].to_numpy().astype(np.int64)
    k = np.arange(g + 1)
    lam = float(hg.mean()) if len(hg) else 1.0
    mu = float(ag.mean()) if len(ag) else 1.0
    p0 = np.outer(poisson.pmf(k, lam), poisson.pmf(k, mu))
    p0 /= p0.sum()
    pooled = (_counts(hg, ag, g) + a * p0) / (len(hg) + a)
    pooled /= pooled.sum()
    nh, na = earlier(train)
    cls = np.array([class_of(int(x), int(y), line) for x, y in zip(nh, na, strict=True)],
                   dtype=object)  # fmt: skip
    out: dict[str, Arr] = {"pooled": pooled}
    for c in classes(line):
        own = cls == c
        b = (_counts(hg[own], ag[own], g) + a * pooled) / (float(own.sum()) + a)
        out[c] = b / b.sum()
    return out


def stack(bs: dict[str, Arr], line: Line = WOMEN) -> Arr:
    """The gate's classes in order, then pooled: (10, n, n)."""
    return np.stack([bs[c] for c in (*classes(line), "pooled")])


def unstack(arr: Arr, line: Line = WOMEN) -> dict[str, Arr]:
    names = (*classes(line), "pooled")
    if arr.shape[0] != len(names):
        raise ValueError(f"{arr.shape[0]} base matrices, the gate has {len(names)}")
    return {c: np.asarray(arr[i]) for i, c in enumerate(names)}


# --------------------------------------------------------------------------------- weights


def mix(m: Arr, b: Arr, w: float) -> Arr:
    out: Arr = w * m + (1.0 - w) * b
    return out


def best_w(m_obs: Arr, b_obs: Arr) -> float:
    from adatta.model import blend

    return blend.best_w(m_obs, b_obs)


def weights(m_obs: Arr, b_obs: Arr, cls: NDArray[Any], k: float | None = None,
            line: Line = WOMEN) -> dict[str, Any]:  # fmt: skip
    """w per class from the observed scores' probabilities under M and B_c: each class's own
    best w shrunk toward the pooled best w with k matches."""
    k = float(gate(line=line)["shrink_k"]) if k is None else k
    pooled = best_w(m_obs, b_obs)
    raw, n, w = {}, {}, {}
    for c in classes(line):
        own = cls == c
        n[c] = int(own.sum())
        raw[c] = best_w(m_obs[own], b_obs[own]) if n[c] else pooled
        w[c] = (n[c] * raw[c] + k * pooled) / (n[c] + k)
    return {"w": w, "raw": raw, "n": n, "pooled": pooled, "shrink_k": k}


# ------------------------------------------------------------------------- serving record


def provisional(session: Session, line: Line = WOMEN) -> models.ModelRun | None:
    """The latest recorded weights (the line's dev run), or None before it."""
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == line.component, MR.model_name == line.component,
                         MR.window == WINDOW, MR.status == PROVISIONAL)
        .order_by(MR.created_at.desc(), MR.model_run_id.desc())
    ).first()  # fmt: skip


def record(session: Session, dev: dict[str, Any], commit: str, now: datetime,
           line: Line = WOMEN) -> models.ModelRun:  # fmt: skip
    """The dev run's weights as the provisional serving record (once; the same weights are
    returned unchanged)."""
    have = provisional(session, line)
    if have is not None:
        if have.manifest.get("w") != dev["weights"]["w"]:
            raise SystemExit("other weights are recorded already; they are fixed after dev")
        return have
    row = models.ModelRun(
        model_name=line.component, component=line.component, status=PROVISIONAL,
        created_at=now, as_of=None,
        window=WINDOW, git_commit=commit, config_hash=dev["gate_hash"], lockfile_hash="",
        data_snapshot_hash=dev["data_hash"], seed=0,
        report_path=f"{line.component}/dev.json",
        backtest_scores={"checks": dev["checks"]},
        manifest={"w": dev["weights"]["w"], "raw": dev["weights"]["raw"],
                  "n": dev["weights"]["n"], "pooled": dev["weights"]["pooled"],
                  "cuts": list(gate(line=line)["cuts"]),
                  "smoothing_a": gate(line=line)["smoothing_a"],
                  "shrink_k": gate(line=line)["shrink_k"], "decision": dev["decision"]},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row
