"""D160: men's youth internationals served blended, D159's route on youth results
(`config/youth_blend_gate.yml`). Made-up data only: no real score is read here."""

from __future__ import annotations

import io
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).parent))

from test_national_serve import KICK, MONDAY, World, fake_post  # noqa: E402

from adatta.adapters.storage import LocalStore  # noqa: E402
from adatta.config import load_competitions  # noqa: E402
from adatta.db import models  # noqa: E402
from adatta.eval import holdout as ho  # noqa: E402
from adatta.eval import women_blend as ewb  # noqa: E402
from adatta.eval.harness import HoldoutLocked  # noqa: E402
from adatta.model import continental as ct  # noqa: E402
from adatta.model import national as nt  # noqa: E402
from adatta.model import national_youth as ny  # noqa: E402
from adatta.model import women_blend as wb  # noqa: E402
from adatta.model import women_live as wl  # noqa: E402
from adatta.sim import complete, market_status  # noqa: E402
from adatta.sim import national_serve as ns  # noqa: E402
from adatta.sim import women_serve as ws  # noqa: E402

Y = wb.YOUTH
U19Q = "893"  # UEFA U19 Championship - Qualification


def test_the_youth_file_gate_and_line_are_d160s() -> None:
    comps = load_competitions(ny.COMPS_FILE)
    assert len(comps) == 28 and all(c.national and not c.detail for c in comps)
    assert 14 not in {c.league_id for c in comps}  # the UEFA Youth League is a club cup
    assert ny.types()[U19Q] == "qualifier" and ny.types()["490"] == "finals"
    assert {ny.BANDS[lv] for lv in ("u17", "u19", "u21")} == {"u17", "u20", "u23"}
    g = wb.gate(line=Y)
    assert g["model"] == ny.model_name() and g["holdout"]["opening"] == ny.OPENING
    assert str(g["holdout"]["to"]) == "2026-12-10" and wb.classes(Y) == wb.classes()
    assert ny.OPENING in ho.MARKERS and wl.config_hash(Y) != wl.config_hash()
    assert ewb.dev_key(Y) == "youth_blend/dev.json" and ewb.dev_key() == ewb.DEV_KEY


LISTED = [(U19Q, 22, 23, 0), (U19Q, 21, 23, 0), ("490", 21, 22, 3), ("999", 21, 23, 5)]


def test_tidy_merges_a_countrys_teams_in_one_band_and_types_from_the_file() -> None:
    k = datetime(2024, 3, 20, 15, tzinfo=UTC)
    rows = [{"match_id": i, "league_id": lg, "type": "qualifier", "comp_conf": "world",
             "kickoff": k + timedelta(days=d), "monday": ct.monday(k + timedelta(days=d)),
             "home": h, "away": a, "conf_home": "UEFA", "conf_away": "UEFA", "role": "home",
             "hg": 1, "ag": 0}
            for i, (lg, h, a, d) in enumerate(LISTED)]  # fmt: skip
    tg = pl.DataFrame(rows, schema=nt.TARGET_SCHEMA)
    out = ny.tidy(tg, {21: 21, 22: 21, 23: 23}, ny.comps())
    # 22 is 21's side: the 22-23 and 21-23 listings are one match; 21 v 22 is no match; 999 out
    assert out.height == 1 and out.row(0, named=True)["home"] == 21
    assert out["type"].to_list() == ["qualifier"]


def test_holdout_targets_need_the_youth_opening() -> None:
    ny.check_upto(ny.DEV[1], None)
    with pytest.raises(HoldoutLocked):
        ny.check_upto(ny.HOLDOUT[1], None)
    with pytest.raises(ValueError):
        ny.check_upto(ny.HOLDOUT[1] + timedelta(days=1), None)


def test_the_youth_claim_needs_its_own_dev_fit_and_leaves_the_womens_closed(
    tmp_path: Path,
) -> None:
    store = LocalStore(tmp_path / "s")
    store.put(ho.MARKER, b"{}")
    store.put(ewb.DEV_KEY, json.dumps({"passed": True}).encode())  # the women's: not youth's
    with pytest.raises(HoldoutLocked, match="D160"):
        ewb.claim(store, "R1", "sha", Y)
    store.put(ewb.dev_key(Y), json.dumps({"passed": True}).encode())
    m = ewb.claim(store, "R1", "sha", Y)
    assert m["opening"] == "youth_int" and m["models"] == sorted([Y.component, ny.model_name()])
    assert ho.unlock(store, "R1", ny.model_name(), "youth_int").opening == "youth_int"
    with pytest.raises(HoldoutLocked):
        ewb.claim(store, "R2", "sha", Y)  # once
    assert not wl.opened(store) and wl.opened(store, Y)


class YouthWorld(World):
    """World's men's sides N1-N4 and youth teams: 21 N1 U19 and 22 N1 U20 (one side, band
    u20), 23 N2 U19, 24 N3 U17; in the UEFA U19 qualifiers (893)."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        s = self.s
        c = models.Competition(source_id="api_football", source_ref=U19Q,
                               name="UEFA U19 Championship - Qualification", country="World",
                               tier="national", is_national=True)  # fmt: skip
        s.add(c)
        s.flush()
        se = models.Season(competition_id=c.competition_id, year=2027)
        s.add(se)
        s.flush()
        self.season[U19Q] = se.season_id
        for t, name, lv in ((21, "N1 U19", "u19"), (22, "N1 U20", "u20"), (23, "N2 U19", "u19"),
                            (24, "N3 U17", "u17")):  # fmt: skip
            s.add(models.Team(team_id=t, source_id="api_football", source_ref=str(t),
                              name=name, is_national=True, team_level=lv))  # fmt: skip
        s.flush()

    def weights(self, w: float = 0.7) -> None:
        self.s.add(models.ModelRun(
            model_name=Y.component, component=Y.component, status=wb.PROVISIONAL,
            created_at=MONDAY - timedelta(days=60), window=wb.WINDOW, git_commit="x",
            config_hash="g", lockfile_hash="", data_snapshot_hash="d", seed=0,
            manifest={"w": {c: w for c in wb.classes(Y)}}))  # fmt: skip
        self.s.flush()

    def youth_refit(self, as_of: datetime, status: str = "ok") -> int:
        key = wl.refit_key(as_of, Y)
        buf = io.BytesIO()
        np.savez_compressed(buf, **fake_post([21, 23, 24]))
        self.store.put(key, buf.getvalue())
        rng = np.random.default_rng(6)
        base = np.stack([rng.dirichlet(np.ones(441)).reshape(21, 21) for _ in range(10)])
        buf = io.BytesIO()
        np.savez_compressed(buf, base=base, sides=np.array([21, 23]), counts=np.array([30, 5]))
        self.store.put(wl.base_key(key), buf.getvalue())
        r = models.ModelRun(
            model_name=ny.model_name(), component=Y.live_component, status=status,
            created_at=as_of, as_of=as_of, window=wl.WINDOW, git_commit="x",
            config_hash=wl.config_hash(Y), lockfile_hash="x", data_snapshot_hash="d",
            seed=nt.SEED, trace_path=key, manifest={"n_months": 150, "n_train": 3000},
        )  # fmt: skip
        self.s.add(r)
        self.s.flush()
        return r.model_run_id

    def youth_tick(self, now: datetime) -> Any:
        rep = ws.run_projection(self.s, self.store, {"git_commit": "a", "lockfile_hash": "l"},
                                now=now, line=Y)  # fmt: skip
        self.s.commit()
        return rep


def test_youth_sides_are_one_per_country_and_band(tmp_path: Path) -> None:
    w = YouthWorld(tmp_path)
    conf, side = ny.sides(w.s, w.store)
    assert side == {21: 21, 22: 21, 23: 23, 24: 24} and set(conf) == {21, 22, 23, 24}
    assert ny.bands(w.s, [21, 24]) == {21: "u20", 24: "u17"}


def test_youth_are_served_blended_with_every_market_once_ready(tmp_path: Path) -> None:
    w = YouthWorld(tmp_path)
    m = w.match(KICK, 22, 23, lg=U19Q)  # N1 U20 is N1's u20 side (21)
    now = MONDAY + timedelta(hours=6)
    assert w.youth_tick(now).written == {}  # no weights, no refit
    assert ws.reason(w.s, w.store, m, KICK, now, Y) == ws.MESSAGES["youth"][0]
    assert ns.reason(w.s, w.store, [m], now)[m] == ws.MESSAGES["youth"][0]  # routed to D160
    w.weights(0.7)
    assert ws.reason(w.s, w.store, m, KICK, now, Y) == ws.MESSAGES["youth"][1]
    rid = w.youth_refit(MONDAY)
    rep = w.youth_tick(now)
    every = len(complete.point(np.full((21, 21), 1 / 441), complete.DEFAULT))
    assert rep.written == {"initial": 1} and w.written(m) == {"initial": every}
    MP = models.MarketProjection
    rows = w.s.scalars(select(MP).where(MP.match_id == m)).all()
    assert {r.status for r in rows} == {market_status.NOT_CHECKED}
    pr = w.s.get(models.ProjectionRun, rows[0].projection_run_id)
    assert pr is not None and set(pr.component_versions) == {ws.YOUTH_KEY}
    used = pr.component_versions[ws.YOUTH_KEY]
    assert used["decision"] == "D160" and used["model_run_id"] == rid
    assert used["matches"][str(m)] == {"cls": "established-developing", "w": 0.7}
    one = {r.selection: r.probability for r in rows if r.market_type == "1X2"}
    post, extra = wl.load(w.store, w.s.get(models.ModelRun, rid), Y)  # type: ignore[arg-type]
    r0 = wl.upcoming(w.s, w.store, now, line=Y).row(0, named=True)
    assert (r0["home"], r0["away"]) == (21, 23)
    md = ns.matrix_draws(post, r0, MONDAY, 150)
    want = nt.one_x_two(0.7 * md + 0.3 * extra["base"]["established-developing"][None])
    assert [one[s] for s in ("home", "draw", "away")] == pytest.approx(
        want.mean(axis=0).tolist(), abs=1e-12)  # fmt: skip
    # the women's line sees none of it
    assert ws.run_projection(w.s, w.store, {"git_commit": "a", "lockfile_hash": "l"},
                             now=now).written == {}  # fmt: skip
    assert w.youth_tick(now + timedelta(hours=1)).written == {}  # idempotent


def test_youth_labels_follow_their_own_verdict(tmp_path: Path) -> None:
    w = YouthWorld(tmp_path)
    m = w.match(KICK, 21, 23, lg=U19Q)
    w.weights()
    w.youth_refit(MONDAY)
    w.store.put(ws.HOLDOUT_KEY, json.dumps({"passed": False}).encode())  # the women's verdict
    w.store.put("youth_blend/holdout.json", json.dumps(
        {"passed": True, "labels": {"1X2": "checked", "OU 2.5": "not_checked",
                                    "BTTS": "not_checked"}}).encode())  # fmt: skip
    w.youth_tick(MONDAY + timedelta(hours=6))
    MP = models.MarketProjection
    got = {(r.market_type, r.status) for r in w.s.scalars(select(MP).where(MP.match_id == m))}
    assert ("1X2", "checked") in got and ("BTTS", "not_checked") in got
    assert market_status.FAILED not in {s for _, s in got}
