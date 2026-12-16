"""D135 (docs/GATE_POLICY.md "D135"): the shared rules of a live window with planned looks,
and the safeguards that fail good models less often.

- Looks: a window fixes up to four looks in advance. Each reads its paired intervals at an
  O'Brien-Fleming boundary for that many equally spaced looks (two-sided 5% overall), so
  early looks pass only large gains and the last barely moves. A look is read once, only
  if every earlier look was read and failed; a pass closes the window.
- Segments: a segment fails only when it is credibly worse: its point estimate worse by
  more than the margin and its own paired 95% interval wholly above 0.
- Inference: after D73's redo, a refit passes on divergences if they are at most 0.1% of
  post-warm-up transitions and, once there are more than two, no chain holds more than half
  of them (R-hat, ESS, the PPC
  and identifiability unchanged); prior sensitivity passes in posterior sds (limit 1) or,
  failing that, if the forecasts move by at most 0.005.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from statistics import NormalDist
from typing import Any

from adatta.adapters.storage import RawStore, try_get

Z95 = 1.959963984540054
# O'Brien-Fleming constants for K equally spaced looks, two-sided 5% (Jennison & Turnbull,
# table 2.3): look k of K reads at z = C[K] * sqrt(K / k)
OBF_C = {1: Z95, 2: 1.977, 3: 2.004, 4: 2.024}
MAX_LOOKS = 4
DIVERGENCE_SHARE = 0.001
PRIOR_SD_LIMIT = 1.0
PRIOR_FORECAST_LIMIT = 0.005
_ONE_DAY = timedelta(days=1)  # final_by is a date: matches kicking off on it count


def obf_z(k: int, n_looks: int) -> float:
    """The two-sided critical value of look k (1-based) of n_looks."""
    if not 1 <= k <= n_looks <= MAX_LOOKS:
        raise ValueError(f"look {k} of {n_looks}: at most {MAX_LOOKS} looks")
    return OBF_C[n_looks] * math.sqrt(n_looks / k)


def interval_of(z: float) -> float:
    """The two-sided interval a critical value gives (1.96 -> 0.95)."""
    return math.erf(z / math.sqrt(2.0))


@dataclass(frozen=True)
class Look:
    name: str
    k: int  # 1-based
    n_looks: int
    opens_after: datetime
    final_by: datetime | None  # matches kicking off before then; None: the whole window
    z: float
    min_matches: int | None

    @property
    def last(self) -> bool:
        return self.k == self.n_looks

    @property
    def interval(self) -> float:
        return interval_of(self.z)


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def load_looks(gate: Mapping[str, Any]) -> list[Look]:
    """A gate's looks: its `looks` list (name, opens_after, optional final_by and
    min_matches) at O'Brien-Fleming boundaries, or one look at its `opens_after`."""
    raw = gate.get("looks")
    if not raw:
        return [Look("final", 1, 1, _utc(gate["opens_after"]), None, Z95,
                     gate.get("min_matches"))]  # fmt: skip
    n = len(raw)
    out = []
    for k, lk in enumerate(raw, start=1):
        # a look's own registered interval (D134's Bonferroni looks) wins over the boundary
        z = (NormalDist().inv_cdf((1 + float(lk["interval"])) / 2) if "interval" in lk
             else obf_z(k, n))  # fmt: skip
        fb = lk.get("final_by")
        out.append(Look(lk["name"], k, n, _utc(lk["opens_after"]),
                        _utc(fb) + _ONE_DAY if fb else None, z,
                        lk.get("min_matches", gate.get("min_matches"))))  # fmt: skip
    if any(a.opens_after >= b.opens_after for a, b in zip(out, out[1:], strict=False)):
        raise ValueError("looks must open in order")
    return out


def due(looks: Sequence[Look], store: RawStore, marker: str, now: datetime) -> Look:
    """The look to read now: the first not yet read. Refuses if the window already passed,
    every look was read, or the look is not open yet."""
    for lk in looks:
        got = try_get(store, f"{marker}/{lk.name}")
        if got is None:
            if now < lk.opens_after:
                raise SystemExit(f"look {lk.name} is read once, after "
                                 f"{lk.opens_after.date().isoformat()}")  # fmt: skip
            return lk
        if json.loads(got).get("pass"):
            raise SystemExit(f"the window passed at look {lk.name}; it is never re-judged")
    raise SystemExit("every look was read; an opened window is never re-judged")


def record(store: RawStore, marker: str, look: Look, passed: bool, now: datetime) -> None:
    body = {"read_at": now.isoformat(), "look": look.name, "pass": bool(passed)}
    store.put(f"{marker}/{look.name}", json.dumps(body).encode())


def segment_fails(rel: float, lo: float, max_rel: float) -> bool:
    """D135: worse than the comparator by more than `max_rel` on the point estimate, and
    its own paired 95% interval (lower bound `lo`, same units as `rel`) wholly above 0."""
    return rel > max_rel and lo > 0


def divergences_ok(per_chain: Sequence[int], transitions: int) -> bool:
    """D135's allowance, applied after D73's redo."""
    total = sum(per_chain)
    if total == 0:
        return True
    concentrated = total > 2 and max(per_chain) > total / 2  # one or two say nothing of where
    return total <= DIVERGENCE_SHARE * transitions and not concentrated


def prior_ok(max_sd_shift: float, max_forecast_shift: float | None) -> bool:
    """Prior sensitivity: within PRIOR_SD_LIMIT posterior sds, or the 1X2 forecasts under
    the halved and doubled priors within PRIOR_FORECAST_LIMIT."""
    if max_sd_shift <= PRIOR_SD_LIMIT:
        return True
    return max_forecast_shift is not None and max_forecast_shift <= PRIOR_FORECAST_LIMIT
