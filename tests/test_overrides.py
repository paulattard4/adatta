"""Override interface (D95, spec §8.5, §16.4): overrides apply at simulation time only as
§8.1's log-space term, never touch the draws, the stored forecasts or any evaluation input,
are logged and reversible, lock at kickoff, and are refused (never approximated) where the
served model has no term for them."""

from __future__ import annotations

import ast
import hashlib
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import test_serve
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from test_dashboard_api import NOW, ctx, published
from test_serve import K, World

from adatta.api import overrides as aov
from adatta.api import schemas as sc
from adatta.api import views
from adatta.api.app import create_app
from adatta.db import models
from adatta.model.team_strength import rates_from_draws
from adatta.sim import derived, serve
from adatta.sim import overrides as ov

HOME, AWAY = 1, 2  # the published fixture's sides


def param(attribute: str, value: float, team: int = HOME, mode: str = ov.MULTIPLICATIVE,
          why: str = "test") -> sc.OverrideIn:  # fmt: skip
    return sc.OverrideIn(kind="parametric", entity_type="team", entity_id=team,
                         attribute=attribute, mode=mode, value=value, why=why)  # fmt: skip


NEUTRAL = sc.OverrideIn(kind="structural", entity_type="venue", field="neutral", value=True,
                        why="moved to a neutral ground")  # fmt: skip


def stored(w: World) -> list[tuple[object, ...]]:
    MP, PR = models.MarketProjection, models.ProjectionRun
    rows = [tuple(getattr(r, c.name) for c in MP.__table__.columns)
            for r in w.s.scalars(select(MP).order_by(MP.projection_id))]  # fmt: skip
    rows += [tuple(getattr(r, c.name) for c in PR.__table__.columns)
             for r in w.s.scalars(select(PR))]  # fmt: skip
    return rows


def blobs(w: World) -> str:
    h = hashlib.sha256()
    for f in sorted(w.store.root.rglob("*")):
        if f.is_file():
            h.update(f.read_bytes())
    return h.hexdigest()


def test_the_overridden_forecast_is_the_draws_plus_the_term(tmp_path: Path) -> None:
    w, mid, _ = published(tmp_path)
    c = ctx(w)
    before, blob = stored(w), blobs(w)
    view_before = views.match_view(w.s, c, mid, NOW)
    for body in (param(ov.ATTACK, 0.8), param(ov.DEFENCE, 0.1, AWAY, ov.ADDITIVE),
                 param(ov.TOTAL, 1.1), NEUTRAL):  # fmt: skip
        aov.add(w.s, c, mid, body, NOW, "owner", "sha")
    w.s.commit()
    # nothing the model wrote, and no draw, changed
    assert stored(w) == before and blobs(w) == blob
    after = views.match_view(w.s, c, mid, NOW)
    assert after.milestones == view_before.milestones and after.matrix == view_before.matrix
    # independent recomputation: §8.1 with the override term added to log lambda
    row = w.s.scalars(select(models.OverrideProjection)).all()[-1]
    run = w.s.get(models.ModelRun, row.model_run_id)
    assert run is not None
    r = serve.load_refit(w.store, run)
    d, fd = r.draws, r.fd
    lam, mu_ = rates_from_draws(d, fd, np.array([0]), np.array([1]), np.array([0]),
                                horizon=np.array([views.horizon_weeks(fd, K)]))  # fmt: skip
    h_adv = d["h_league"][0] + d["h_team"][0] * d["sigma_home"]
    lam_o = lam[0] * 0.8 * np.exp(0.1) * 1.1 * np.exp(-h_adv)
    mu_o = mu_[0] * 1.1
    m = serve.score_matrices(lam_o, mu_o, np.asarray(d["rho"])[0], np.asarray(d["kappa"])[0]
                             if "kappa" in d else np.zeros_like(lam_o), 10)  # fmt: skip
    every = {**serve.market_draws(m), **derived.probs(m)}
    assert len(row.markets) > 10
    for market, line, sel, p, lo, hi in row.markets:
        x = every[(market, line, sel)]
        assert abs(float(x.mean()) - p) < 1e-12
        q = np.quantile(x, serve.INTERVAL)
        assert abs(q[0] - lo) < 1e-12 and abs(q[1] - hi) < 1e-12
    terms = {k: v[0] for k, v in row.terms.items()}
    assert abs(terms["home"] - float(np.mean(np.log(0.8) + 0.1 + np.log(1.1) - h_adv))) < 1e-12
    assert abs(terms["away"] - np.log(1.1)) < 1e-12
    # the panel shows both, the model's equal to the stored rows
    p = aov.panel(w.s, c, mid, NOW)
    assert p.available and len(p.active) == 4 and p.compare and p.note == aov.HALF_NOTE
    by_ms = views._projections(w.s, [mid])[mid]
    first = {(x.market_type, x.line, x.selection): x.probability for x in by_ms["initial"]}
    for x in p.compare:
        assert x.model.p == first[(x.market, x.line, x.selection)]
        assert x.overridden.lo is not None  # intervals kept


def test_revoking_everything_gives_the_model_back(tmp_path: Path) -> None:
    w, mid, _ = published(tmp_path)
    c = ctx(w)
    oid = aov.add(w.s, c, mid, param(ov.ATTACK, 1.5), NOW, "owner", "sha")
    sid = aov.add(w.s, c, mid, NEUTRAL, NOW + timedelta(minutes=1), "owner", "sha")
    t = NOW + timedelta(minutes=2)
    aov.revoke(w.s, c, mid, ov.PARAMETRIC, oid, "injury news was wrong", t, "owner", "sha")
    aov.revoke(w.s, c, mid, ov.STRUCTURAL, sid, "venue confirmed", t, "owner", "sha")
    w.s.commit()
    p = aov.panel(w.s, c, mid, t)
    assert p.active == [] and p.compare == [] and len(p.log) == 2
    # an empty set re-simulates to the stored forecast exactly
    m = aov.match_row(w.s, c, mid)
    assert m is not None
    b = aov.base(w.s, c, m)
    assert b is not None
    sels, terms = aov.resimulate(b, ov.active(w.s, mid, t), 10)
    assert max(abs(v[0] - b.stored[k].probability) for k, v in sels.items()) < 1e-12
    assert terms["home"] == [0.0, 0.0, 0.0]
    # logged: who, when, what and why; nothing deleted; revoked_at set
    E = models.OverrideEvent
    ev = w.s.scalars(select(E).order_by(E.override_event_id)).all()
    assert [(e.kind, e.action) for e in ev] == [
        (ov.PARAMETRIC, "add"), (ov.STRUCTURAL, "add"),
        (ov.PARAMETRIC, "revoke"), (ov.STRUCTURAL, "revoke")]  # fmt: skip
    assert ev[2].why == "injury news was wrong" and ev[2].who == "owner"
    assert w.s.get(models.OverrideParametric, oid).revoked_at is not None  # type: ignore[union-attr]
    # the projections written along the way carry their set and refit
    rows = w.s.scalars(select(models.OverrideProjection)).all()
    assert [r.override_ids for r in rows] == [
        {ov.PARAMETRIC: [oid], ov.STRUCTURAL: []},
        {ov.PARAMETRIC: [oid], ov.STRUCTURAL: [sid]},
        {ov.PARAMETRIC: [], ov.STRUCTURAL: [sid]},
    ]  # fmt: skip
    assert len({r.override_set_hash for r in rows}) == 3
    assert all(r.override_set_hash != serve.NO_OVERRIDES for r in rows)
    with pytest.raises(ov.Refused, match="already revoked"):
        aov.revoke(w.s, c, mid, ov.PARAMETRIC, oid, "again", t, "owner", "sha")


def test_locked_at_kickoff_and_only_earlier_overrides_count(tmp_path: Path) -> None:
    w, mid, _ = published(tmp_path)
    c = ctx(w)
    oid = aov.add(w.s, c, mid, param(ov.ATTACK, 0.9), NOW, "owner", "sha")
    with pytest.raises(ov.Refused, match="lock at kickoff"):
        aov.add(w.s, c, mid, param(ov.ATTACK, 0.9), K, "owner", "sha")
    with pytest.raises(ov.Refused, match="lock at kickoff"):
        aov.revoke(w.s, c, mid, ov.PARAMETRIC, oid, "late", K + timedelta(hours=1), "o", "s")
    assert not ov.active(w.s, mid, NOW - timedelta(seconds=1))  # not yet applied then
    assert aov.panel(w.s, c, mid, K).locked
    assert not aov.panel(w.s, c, mid, K).available


def test_refused_never_approximated(tmp_path: Path) -> None:
    w, mid, later = published(tmp_path)
    c = ctx(w)
    bad = [
        (sc.OverrideIn(kind="parametric", entity_type="player", entity_id=7, attribute="attack",
                       mode=ov.MULTIPLICATIVE, value=0.9, why="x"), "no player term"),
        (param("minutes", 0.9), "Unknown attribute"),
        (param(ov.ATTACK, 2.5), "between 0.5 and 2.0"),
        (param(ov.ATTACK, 0.6, mode=ov.ADDITIVE), "within ±0.5"),
        (param(ov.ATTACK, 0.9, team=5), "does not play"),
        (param(ov.TOTAL, 1.1, team=AWAY), "against the home side"),
        (sc.OverrideIn(kind="structural", entity_type="referee", field="name", value=1.0,
                       why="x"), "does not read this field"),
        (sc.OverrideIn(kind="structural", entity_type="venue", field="neutral", value=1.0,
                       why="x"), "true or false"),
    ]  # fmt: skip
    for body, why in bad:
        with pytest.raises(ov.Refused, match=why):
            aov.add(w.s, c, mid, body, NOW, "owner", "sha")
    with pytest.raises(ov.Refused, match="no served forecast"):
        aov.add(w.s, c, later, param(ov.ATTACK, 0.9), NOW, "owner", "sha")
    with pytest.raises(ov.Refused, match="C1 bundle leagues"):
        aov.add(w.s, c, 99999, param(ov.ATTACK, 0.9), NOW, "owner", "sha")
    assert not w.s.scalars(select(models.OverrideEvent)).all()  # nothing logged on refusal
    p = aov.panel(w.s, c, mid, NOW)
    assert {u.panel for u in p.not_available} >= {"Referee", "Weather", "Player availability"}


def test_carried_onto_a_later_milestone_by_the_tick(tmp_path: Path) -> None:
    w, mid, _ = published(tmp_path)
    c = ctx(w)
    assert aov.refresh_all(w.s, c, NOW, "sha") == (0, [])
    aov.add(w.s, c, mid, param(ov.ATTACK, 0.9), NOW, "owner", "sha")
    w.s.commit()
    assert aov.refresh_all(w.s, c, NOW, "sha") == (0, [])  # already written
    later = K - timedelta(days=6, hours=12)  # inside T-7d's window
    w.tick(later)  # writes T-7d
    assert aov.refresh_all(w.s, c, later, "sha") == (1, [])
    rows = w.s.scalars(select(models.OverrideProjection)).all()
    assert [r.milestone for r in rows] == ["initial", "T-7d"]
    p = aov.panel(w.s, c, mid, later)
    assert p.overridden_milestone == "T-7d" == p.milestone


def test_no_model_evaluation_or_edge_code_reads_overrides() -> None:
    names = {"overrides", "OverrideProjection", "OverrideParametric", "OverrideStructural",
             "OverrideEvent"}  # fmt: skip
    for d in ("adatta/model", "adatta/eval", "adatta/edge", "adatta/monitor", "adatta/capture"):
        for f in Path(d).rglob("*.py"):
            tree = ast.parse(f.read_text())
            used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            used |= {a.name.split(".")[-1] for n in ast.walk(tree)
                     if isinstance(n, ast.Import | ast.ImportFrom) for a in n.names}  # fmt: skip
            used |= {n.module.split(".")[-1] for n in ast.walk(tree)
                     if isinstance(n, ast.ImportFrom) and n.module}  # fmt: skip
            assert not used & names, f
    # in the API only the drawer reads the overridden forecasts; views reads the badge only
    for f in Path("adatta/api").glob("*.py"):
        if f.name not in ("overrides.py", "schemas.py"):
            assert "OverrideProjection" not in f.read_text(), f


def test_http_writes_are_local_and_need_the_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_serve, "create_engine", lambda url: create_engine(
        url, poolclass=StaticPool, connect_args={"check_same_thread": False}))  # fmt: skip
    w, mid, _ = published(tmp_path)
    client = TestClient(create_app(lambda: Session(w.engine), ctx(w), clock=lambda: NOW,
                                   operator="tester", git_commit="sha"))  # fmt: skip
    body = param(ov.ATTACK, 0.85).model_dump()
    url = f"/api/matches/{mid}/overrides"
    assert client.post(url, json=body).status_code == 403  # no header
    h = {"x-adatta-override": "1"}
    assert client.post(url, json=body, headers=h | {"origin": "https://evil.example"}
                       ).status_code == 403  # fmt: skip
    r = client.post(url, json=body, headers=h | {"origin": "http://127.0.0.1:3000"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["active"][0]["applied_by"] == "tester" and j["compare"]
    assert client.post(url, json=param(ov.ATTACK, 3.0).model_dump(), headers=h).status_code == 422
    fl = client.get("/api/fixtures").json()
    rows = {f["match_id"]: f for g in fl["competitions"] for f in g["fixtures"]}
    assert rows[mid]["overridden"] is True
    oid = j["active"][0]["override_id"]
    r = client.post(f"{url}/parametric/{oid}/revoke", json={"why": "done"}, headers=h)
    assert r.status_code == 200 and r.json()["active"] == []
    assert client.post(f"{url}/parametric/{oid + 9}/revoke", json={"why": "x"},
                       headers=h).status_code == 404  # fmt: skip
    assert client.get(url).json()["log"][0]["revoke_why"] == "done"
    m = client.get(f"/api/matches/{mid}").json()
    assert "Override" not in {u["panel"] for u in m["unavailable"]}
