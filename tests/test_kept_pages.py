"""The dashboard's slow default pages are kept (adatta.api.app, keep_warm): built once at
start-up, then served as built; a filtered or refreshed edge view is always built afresh."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import test_serve
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from test_dashboard_api import NOW, ctx, published
from test_warm_views import _settle

from adatta.api import coverage, knockouts, ops, teams, views
from adatta.api import schemas as sc
from adatta.api.app import create_app

KEPT = {"/api/edge": (views, "edge"), "/api/ops": (ops, "ops_view"),
        "/api/coverage": (coverage, "overview"), "/api/teams": (teams, "listing"),
        "/api/knockouts": (knockouts, "overview")}  # fmt: skip


@pytest.fixture(autouse=True)
def _shared(monkeypatch: pytest.MonkeyPatch) -> None:
    """One in-memory database across the client's and the kept views' threads."""
    monkeypatch.setattr(test_serve, "create_engine", lambda url: create_engine(
        url, poolclass=StaticPool, connect_args={"check_same_thread": False}))  # fmt: skip


def test_kept_pages_are_built_once_and_filters_are_not_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    w, *_ = published(tmp_path)
    calls: Counter[str] = Counter()
    # the listing reads stored team tables, which the test world does not have
    monkeypatch.setattr(teams, "listing", lambda *a: sc.TeamList(teams=[], scope="test"))
    for path, (mod, name) in KEPT.items():
        real = getattr(mod, name)

        def counted(*a: Any, _real: Any = real, _path: str = path, **k: Any) -> Any:
            calls[_path] += 1
            return _real(*a, **k)

        monkeypatch.setattr(mod, name, counted)
    app = create_app(lambda: Session(w.engine), ctx(w), clock=lambda: NOW, keep_warm=True)
    _settle()  # the start-up build
    client = TestClient(app)
    assert calls["/api/edge"] == 1  # the page's default: T-24h, consensus
    for path in KEPT:
        for _ in range(2):
            assert client.get(path).status_code == 200, path
        assert calls[path] == 1, path  # built at start-up, served as built since
    q = {"milestone": "T-24h", "source": "consensus"}
    assert client.get("/api/edge", params=q).status_code == 200
    client.get("/api/edge", params={**q, "competition_id": 1})
    client.get("/api/edge", params={**q, "refresh": "true"})
    assert calls["/api/edge"] == 3
    client.get("/api/edge", params={"milestone": "close", "source": "best"})
    client.get("/api/edge", params={"milestone": "close", "source": "best"})
    assert calls["/api/edge"] == 4  # another default, kept under its own key
    w.s.close()


def test_without_keep_warm_every_call_is_built(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    w, *_ = published(tmp_path)
    n = Counter[str]()
    real = ops.ops_view
    monkeypatch.setattr(ops, "ops_view", lambda *a, **k: n.update(["ops"]) or real(*a, **k))
    client = TestClient(create_app(lambda: Session(w.engine), ctx(w), clock=lambda: NOW))
    client.get("/api/ops")
    client.get("/api/ops")
    assert n["ops"] == 2
    w.s.close()
