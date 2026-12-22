"""D155: play-off competitions stored apart from their league (`parent` in
config/playoff_rules.yml), and each side's league in a season. Config and plain queries only:
the trial forecasts (adatta/sim/playoff_trial.py) and the pages and checks that name these
competitions read them from here, never the trial's table."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import SOURCE_ID
from adatta.db import models

RULES_PATH = Path("config/playoff_rules.yml")

__all__ = ["RULES_PATH", "Apart", "apart", "regular_leagues"]


@dataclass(frozen=True)
class Apart:
    """A play-off competition stored apart from its league (D155)."""

    family: str  # the Phase 1a family that forecasts it
    bundle: str
    parent: tuple[int, ...]  # the leagues whose regular season decides who plays


@cache
def apart(path: Path = RULES_PATH) -> dict[int, Apart]:
    """Provider league id -> its family, bundle and parent leagues."""
    raw = yaml.safe_load(Path(path).read_text())["formats"]
    return {int(k): Apart(str(v["family"]), str(v["bundle"]), tuple(int(x) for x in v["parent"]))
            for k, v in raw.items() if "parent" in v}  # fmt: skip


def regular_leagues(session: Session, every: list[int], season: int,
                    regular: Callable[[int, str], bool]) -> dict[int, int]:  # fmt: skip
    """Team -> the league of `every` it plays most regular-season matches in that season."""
    M, S, C = models.Match, models.Season, models.Competition
    count: dict[tuple[int, int], int] = {}
    for h, a, ref, rnd in session.execute(
        select(M.home_team_id, M.away_team_id, C.source_ref, M.round)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in every]),
               S.year == season)
    ):  # fmt: skip
        if not regular(int(ref), rnd or ""):
            continue
        for t in (h, a):
            count[(int(t), int(ref))] = count.get((int(t), int(ref)), 0) + 1
    best: dict[int, tuple[int, int]] = {}
    for (team, lg), n in sorted(count.items()):
        if team not in best or n > best[team][1]:
            best[team] = (lg, n)
    return {t: lg for t, (lg, _) in best.items()}
