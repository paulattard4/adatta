"""P3b-6 / D74 revised: the cards model's live window, read once after the 2026/27 season by
config/cards_live_gate.yml (written 2026-11-29, before any shadow row).

Rows: `cards_shadow` at the gate's milestone (T-60m), for the bundle league matches of the
season kicking off from the first shadow row, final, with both teams' cards (yellow + red,
as the cards table counts them). Checks 1, 3 and 4 of window (i), unchanged: coherence (the
largest tail beyond the caps), better than B_clim on total-cards RPS and O/U 4.5 log loss
(paired 95% upper bound below 0), and O/U 3.5 / 4.5 / 5.5 ECE within the noise floor plus
the margin. Refuses before opens_after, under min_matches, and after a stored verdict.

    python -m adatta.eval.cards_live judge
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import cards as ec
from adatta.model import cards as mc

CONFIG = "config/cards_live_gate.yml"
MARKER = "serving/cards/verdict/read"


def load_gate(path: str = CONFIG) -> dict[str, Any]:
    with open(path) as f:
        return dict(yaml.safe_load(f)["cards_live_gate"])


def scored(rows: pl.DataFrame) -> pl.DataFrame:
    """Per match: the model's and B_clim's scores (`cards.score`), with y_home / y_away."""
    out = []
    for r in rows.iter_rows(named=True):
        yh, ya = int(r["y_home"]), int(r["y_away"])
        for model, tot in (("C", r["total"]), ("B_clim", r["clim_total"])):
            t = np.asarray(tot, dtype=np.float64)
            out.append({"match_id": r["match_id"], "league_id": r["league_id"], "model": model,
                        "y_home": yh, "y_away": ya,
                        **{k: v for k, v in mc.score(t, t[:21] * 0, t[:21] * 0, yh, ya).items()
                           if not k.startswith(("p_team", "ll_team"))}})  # fmt: skip
    return pl.DataFrame(out)


def verdict(s: pl.DataFrame, gate: dict[str, Any]) -> dict[str, Any]:
    c, b = s.filter(pl.col("model") == "C"), s.filter(pl.col("model") == "B_clim")
    c3 = {m: ec.paired(c, b, m) for m in ("rps_total", "ll_over_4.5")}
    cal = ec.calibration(c)
    tail = float(c["tail"].max() or 0.0)  # type: ignore[arg-type]
    out = {"n_matches": c.height,
           "c1": {"max_tail": tail, "passes": tail <= gate["max_tail"]},
           "c3": {**c3, "passes": all(x["hi"] < 0 for x in c3.values())},
           "c4": {"ece": cal, "passes": all(x["pass"] for x in cal.values())}}  # fmt: skip
    out["passed"] = all(out[k]["passes"] for k in ("c1", "c3", "c4"))  # type: ignore[index]
    return out


def load(session: Session, gate: dict[str, Any]) -> pl.DataFrame:
    """The milestone's shadow rows of final matches with both teams' cards."""
    S, M, T, Se = models.CardsShadow, models.Match, models.TeamMatchStat, models.Season
    first = session.scalar(select(func.min(S.generated_at)))
    if first is None:
        return pl.DataFrame()
    rows = session.execute(
        select(S.match_id, S.total, S.clim_total, M.home_team_id, M.away_team_id,
               Se.competition_id)
        .join(M, M.match_id == S.match_id).join(Se, Se.season_id == M.season_id)
        .where(S.milestone == gate["milestone"], Se.year == gate["season"],
               M.kickoff_time >= first)
    ).all()  # fmt: skip
    ids = [r[0] for r in rows]
    cards: dict[tuple[int, int], int] = {}
    for mid, tid, yl, rd in session.execute(
        select(T.match_id, T.team_id, T.yellow_cards, T.red_cards)
        .where(T.match_id.in_(ids), T.superseded_at.is_(None))
    ):  # fmt: skip
        if yl is not None and rd is not None:
            cards[(mid, tid)] = int(yl) + int(rd)
    out = []
    for mid, tot, clim, h, a, comp in rows:
        if (mid, h) in cards and (mid, a) in cards:
            out.append({"match_id": mid, "league_id": comp, "total": tot, "clim_total": clim,
                        "y_home": cards[(mid, h)], "y_away": cards[(mid, a)]})  # fmt: skip
    return pl.DataFrame(out)


def judge(session: Session, store: RawStore, now: datetime,
          gate: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    gate = gate or load_gate()
    if now < datetime.fromisoformat(gate["opens_after"]).replace(tzinfo=UTC):
        raise SystemExit(f"the live window is read once, after {gate['opens_after']}")
    if try_get(store, MARKER) is not None:
        raise SystemExit("the cards live window was already read; it is never re-judged")
    rows = load(session, gate)
    if rows.height < gate["min_matches"]:
        raise SystemExit(f"{rows.height} matches, under the {gate['min_matches']} required")
    v = verdict(scored(rows), gate)
    store.put(MARKER, json.dumps({"read_at": now.isoformat(), "passed": v["passed"]},
                                 default=str).encode())  # fmt: skip
    return v


def main() -> None:
    ap = argparse.ArgumentParser(prog="adatta.eval.cards_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("judge", help="the season-end live window, read once")
    ap.parse_args()
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    with get_session() as s:
        v = judge(s, make_store(get_settings()), datetime.now(UTC))
    print(json.dumps(v, indent=1, default=str))


if __name__ == "__main__":
    main()
