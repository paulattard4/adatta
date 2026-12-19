"""Youth club leagues' serving (D121 step 3; docs/BEYOND_LEAGUES_PLAN.md "Youth club leagues").

So far only the retest's fixed parts: the five leagues the holdout rejected are to be
forecast each Monday by the same model as a shadow, stored once per refit under SHADOW_PREFIX,
never projected, shown or served, and judged once after the window (gate
`config/youth_retest_gate.yml`, written 2026-12-19 before any shadow forecast). The refit, the
served markets and the shadow writer come with step 3, after Serie C's quota week.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from adatta.eval import harness

SHADOW_PREFIX = "serving/youth_shadow"  # never read by the API or the dashboard
RETEST_FILE = "config/youth_retest_gate.yml"


def retest_gate(path: str = RETEST_FILE) -> dict[str, Any]:
    """The retest's gate, written before the first shadow forecast."""
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["youth_retest"]
    return gate


def shadow_key(bundle: str, as_of: datetime) -> str:
    return f"{SHADOW_PREFIX}/{bundle}/{harness.stamp(as_of)}.json"


def retest_leagues(conf: Any, bundle: str, gate: dict[str, Any]) -> list[int]:
    return [lg for lg in conf.targets_of(bundle) if lg in gate["leagues"]]
