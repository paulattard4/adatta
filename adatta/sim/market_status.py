"""D158: how far each served market has been checked, stored on every forecast row.

- checked: the market passed its competition's test (what was served before D158);
- not_checked: served on the simplest model the competition has, never tested for it;
- failed: the competition, or this market in it, failed its test; served all the same and
  being improved (a failed league's whole matrix is blended with its base rates, D158 part 2).

A row's status is what was known when it was written, so it is stored with the row
(market_projection.status, migration 0030) rather than worked out when it is shown.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module

from adatta.sim import derived

CHECKED, NOT_CHECKED, FAILED = "checked", "not_checked", "failed"
LABELS = {
    CHECKED: "Checked: passed its test.",
    NOT_CHECKED: "Not checked: forecast on the simplest model, never tested for this market.",
    FAILED: "Failed its test: forecast all the same, and being improved.",
}
HALF = frozenset({"HT1X2", "HTFT", "HTOU"})
# family name -> its serve module, whose `withheld()` names the goals markets a holdout failed
_WITHHELD = {"p6b": "p6b_serve", "p6c": "p6c_serve", "p6d": "p6d_serve", "p6e": "p6e_serve",
             "tier2": "tier2_serve", "wclub": "wclub_serve", "youth": "youth_serve"}  # fmt: skip


@cache
def _goals() -> frozenset[tuple[str, float | None]]:
    """The goals markets every holdout judged: over/under at the served lines, and BTTS
    (imported here, not at the top: adatta.sim.serve imports this module)."""
    from adatta.sim import serve

    return frozenset({("OU", float(line)) for line in serve.OU_LINES} | {("BTTS", None)})


def _key(market: str, line: float | None) -> tuple[str, float | None]:
    return market, None if line is None else float(line)


def bundles(market: str, line: float | None, cup: bool = False) -> str:
    """The five bundles (Phase 1b): 1X2, totals and BTTS, the half markets (P3b-2) and D81's
    derived markets passed, the last on league matches only."""
    k = _key(market, line)
    if market == "1X2" or k in _goals():
        return CHECKED
    if market in HALF:
        return NOT_CHECKED if cup else CHECKED
    if not cup and k in derived.served("bundles"):
        return CHECKED
    return NOT_CHECKED


@cache
def _withheld(family: str) -> dict[int, frozenset[str]]:
    mod = _WITHHELD.get(family)
    if mod is None:
        return {}
    got: dict[int, frozenset[str]] = import_module(f"adatta.sim.{mod}").withheld()
    return got


def family(name: str, league: int, market: str, line: float | None) -> str:
    """A Phase 1a family (C2, waves A-D, women's clubs, youth, second divisions): its holdout
    judged the 1X2 and the goals markets; C2 also passed D81's derived markets."""
    k = _key(market, line)
    if market == "1X2":
        return CHECKED
    if k in _goals():
        return FAILED if market in _withheld(name).get(league, frozenset()) else CHECKED
    if name == "c2" and k in derived.served("c2"):
        return CHECKED
    return NOT_CHECKED


def retested(market: str, line: float | None, served: dict[str, bool]) -> str:
    """D169: a league whose retest passed on the fresh window, served on Phase 1a alone. Its
    1X2 is checked; over/under and BTTS are checked where the retest served them (`served`:
    "OU", "BTTS"), failed where it did not; the rest not checked."""
    k = _key(market, line)
    if market == "1X2":
        return CHECKED
    if k in _goals():
        return CHECKED if served.get("OU" if market == "OU" else "BTTS") else FAILED
    return NOT_CHECKED


def national(market: str, line: float | None) -> str:
    """Senior men's internationals (Stage D v1): the 1X2 was tested, nothing else."""
    return CHECKED if market == "1X2" else NOT_CHECKED


def women(market: str, line: float | None, verdict: dict[str, object] | None) -> str:
    """D159, women's internationals served blended: not checked until the holdout is read;
    then a fail labels every market failed, a pass labels the 1X2 checked and Over/Under 2.5
    and BTTS as the verdict's `labels` give them, the rest not checked."""
    if verdict is None:
        return NOT_CHECKED
    if not verdict.get("passed"):
        return FAILED
    labels = verdict.get("labels") or {}
    assert isinstance(labels, dict)
    k = _key(market, line)
    name = "1X2" if market == "1X2" else "OU 2.5" if k == ("OU", 2.5) else \
        "BTTS" if market == "BTTS" else None  # fmt: skip
    got = labels.get(name) if name else None
    return {"checked": CHECKED, "failed": FAILED}.get(str(got), NOT_CHECKED)


def full_model(market: str, line: float | None) -> str:
    """D170: a C2 top flight served on the full model after passing its fresh-window read. The
    1X2 passed the read; over/under and BTTS are checked (the read's segment safeguard held
    over/under 2.5, BTTS and total goals within 1% of the checked Phase 1a); the rest not
    checked."""
    if market == "1X2" or _key(market, line) in _goals():
        return CHECKED
    return NOT_CHECKED
