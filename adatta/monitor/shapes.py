"""P4-b (D86; spec §4.5 "schema drift"): response-shape checks on stored provider payloads.

A payload's shape is the set of key paths in its `response`, to MAX_DEPTH levels, with list
items merged under "[]" (`response[].fixture.status.short`). The request echo (`parameters`)
is left out, since its keys follow the request. A baseline (config/payload_shapes.json) holds
per endpoint the paths seen in a sample of stored payloads (`seen`) and those present in at
least REQUIRED_SHARE of the non-empty ones (`required`). A newer payload alerts when a
required path is missing (endpoints with MIN_SAMPLES or more samples) or a path never seen
appears at depth <= NEW_DEPTH. Empty responses carry no shape and are skipped. Payloads
without the API-Football envelope (Open-Meteo) are shaped from their whole body.

The baseline is built by `adatta monitor-shapes build` and committed, so a change in the
provider's shape shows as a diff. 0 API requests: payloads are read from the object store.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models

BASELINE = Path("config/payload_shapes.json")
Baseline = dict[str, dict[str, Any]]
MAX_DEPTH = 4  # response[] counts as one level
NEW_DEPTH = 3
REQUIRED_SHARE = 0.95
MIN_SAMPLES = 5  # fewer baseline samples: only new paths alert, not missing ones
SKIP = frozenset({"parameters"})


def key_paths(obj: Any, prefix: str = "", depth: int = 0) -> set[str]:
    out: set[str] = set()
    if depth >= MAX_DEPTH:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out.add(p)
            out |= key_paths(v, p, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            out |= key_paths(item, f"{prefix}[]", depth)
    return out


def shape(payload: dict[str, Any]) -> set[str] | None:
    """The payload's key paths: under `response` for API-Football (None when that is empty),
    the whole body for other providers (Open-Meteo has no envelope)."""
    if "response" not in payload:
        return key_paths(payload) or None
    resp = payload["response"]
    if not resp:
        return None
    return {f"response{p if p.startswith('[') else '.' + p}"
            for p in key_paths(resp) if p.split(".")[0] not in SKIP}  # fmt: skip


def _depth(path: str) -> int:
    return path.count(".") + 1


@dataclass(frozen=True)
class Drift:
    endpoint: str
    missing: tuple[str, ...]
    new: tuple[str, ...]

    @property
    def any(self) -> bool:
        return bool(self.missing or self.new)

    def line(self) -> str:
        parts = []
        if self.missing:
            parts.append(f"missing {', '.join(self.missing[:5])}")
        if self.new:
            parts.append(f"new {', '.join(self.new[:5])}")
        return f"shape {self.endpoint}: {'; '.join(parts)}"


def compare(endpoint: str, base: dict[str, Any], got: set[str]) -> Drift:
    enough = int(base.get("samples", 0)) >= MIN_SAMPLES
    missing = sorted(set(base["required"]) - got) if enough else []
    new = sorted(p for p in got - set(base["seen"]) if _depth(p) <= NEW_DEPTH)
    return Drift(endpoint, tuple(missing), tuple(new))


def build(shapes: dict[str, list[set[str]]]) -> Baseline:
    """The baseline from sampled shapes per endpoint."""
    out = {}
    for ep, ss in sorted(shapes.items()):
        if not ss:
            continue
        n = Counter(p for s in ss for p in s)
        out[ep] = {
            "samples": len(ss),
            "required": sorted(p for p, c in n.items() if c >= REQUIRED_SHARE * len(ss)),
            "seen": sorted(n),
        }
    return out


def load_baseline(path: Path = BASELINE) -> Baseline:
    return dict(json.loads(path.read_text())) if path.exists() else {}


def read(store: RawStore, key: str) -> dict[str, Any] | None:
    raw = try_get(store, key)
    return None if raw is None else dict(json.loads(gzip.decompress(raw)))


def sample(session: Session, endpoints: Iterable[str], since: datetime, until: datetime,
           per_day: int) -> list[tuple[str, str, datetime]]:  # fmt: skip
    """(endpoint, storage key, fetched_at): up to `per_day` payloads per endpoint and UTC day,
    the earliest of each day, so a sample spreads over the window."""
    P = models.RawPayload
    rows = session.execute(
        select(P.endpoint, P.storage_key, P.fetched_at)
        .where(P.endpoint.in_(list(endpoints)), P.fetched_at >= since, P.fetched_at < until)
        .order_by(P.fetched_at)
    ).all()
    taken: Counter[tuple[str, str]] = Counter()
    out = []
    for ep, key, at in rows:
        slot = (ep, at.strftime("%Y-%m-%d"))
        if taken[slot] < per_day:
            taken[slot] += 1
            out.append((ep, key, at))
    return out


def latest(session: Session, endpoints: Iterable[str], since: datetime) -> list[tuple[str, str]]:
    """(endpoint, storage key) of each endpoint's newest payload fetched since `since`."""
    P = models.RawPayload
    rn = func.row_number().over(partition_by=P.endpoint, order_by=P.fetched_at.desc())
    sub = (
        select(P.endpoint, P.storage_key, rn.label("rn"))
        .where(P.endpoint.in_(list(endpoints)), P.fetched_at >= since)
        .subquery()
    )
    return [(e, k) for e, k in session.execute(select(sub.c.endpoint, sub.c.storage_key)
                                               .where(sub.c.rn == 1))]  # fmt: skip


def problems(session: Session, store: RawStore, since: datetime,
             baseline: Baseline | None = None) -> list[str]:  # fmt: skip
    """The live check: each baseline endpoint's newest payload since `since` against it."""
    base = load_baseline() if baseline is None else baseline
    out = []
    for ep, key in latest(session, base, since):
        payload = read(store, key)
        got = shape(payload) if payload is not None else None
        if got is not None and (d := compare(ep, base[ep], got)).any:
            out.append(d.line())
    return out
