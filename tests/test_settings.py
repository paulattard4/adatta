"""Settings, notifications and audit (D96, spec §16.8, §18.1): the footer on every page, a
complete and correctly filtered audit log, routing and thresholds from one source, a daily
digest that is reproducible and says nothing about edge before the edge test is read."""

from __future__ import annotations

import ast
import importlib
import itertools
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
import test_serve
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from test_dashboard_api import NOW, ctx, published
from test_serve import AS_OF, PROD, K, World

from adatta.api import discord, views
from adatta.api import overrides as aov
from adatta.api import schemas as sc
from adatta.api import settings as st
from adatta.api.app import create_app
from adatta.db import models
from adatta.sim import overrides as ov
from adatta.sim import serve

TEAMS = {f"T{i}" for i in range(1, 7)}


def param(value: float, team: int = 1, why: str = "news") -> sc.OverrideIn:
    return sc.OverrideIn(kind="parametric", entity_type="team", entity_id=team,
                         attribute=ov.ATTACK, mode=ov.MULTIPLICATIVE, value=value,
                         why=why)  # fmt: skip


def run(w: World, status: str, at: datetime, manifest: dict[str, object],
        component: str = "c2", name: str = "m") -> int:  # fmt: skip
    r = models.ModelRun(model_name=name, component=component, status=status, created_at=at,
                        window="holdout", git_commit="x", config_hash="x", lockfile_hash="x",
                        data_snapshot_hash="x", seed=1, manifest=manifest)  # fmt: skip
    w.s.add(r)
    w.s.flush()
    return r.model_run_id


# --------------------------------------------------------------------------- footer


def test_the_footer_is_on_every_page() -> None:
    layout = Path("web/app/layout.tsx").read_text()
    assert re.search(r"<footer[^>]*>\{FOOTER\}</footer>", layout)
    assert 'import { FOOTER } from "@/lib/site"' in layout
    site = Path("web/lib/site.ts").read_text()
    assert f'export const FOOTER = "{st.FOOTER}";' in site
    assert st.FOOTER == "Informational projections, not betting advice."
    # the root layout is the only one, so no page can render without it
    assert [p.as_posix() for p in Path("web/app").rglob("layout.tsx")] == ["web/app/layout.tsx"]
    assert not any("<html" in p.read_text() for p in Path("web/app").rglob("page.tsx"))
    assert "read-only" not in layout  # D95's drawer writes: the top bar no longer says so
    assert ".site-footer" in Path("web/app/globals.css").read_text()


# --------------------------------------------------------------------------- audit log


def audit_world(tmp_path: Path) -> tuple[World, int, list[int]]:
    w, mid, later = published(tmp_path)
    c = ctx(w)
    a = aov.add(w.s, c, mid, param(1.2), NOW - timedelta(hours=30), "owner", "sha")
    aov.add(w.s, c, mid, param(0.9, team=2, why="keeper out"), NOW - timedelta(hours=3),
            "analyst", "sha")  # fmt: skip
    aov.revoke(w.s, c, mid, ov.PARAMETRIC, a, "news was wrong", NOW - timedelta(hours=2),
               "owner", "sha")  # fmt: skip
    lg = w.s.scalar(select(models.Competition.competition_id)
                    .where(models.Competition.source_ref == "39"))  # fmt: skip
    assert lg is not None
    runs = [
        run(w, "rejected", AS_OF - timedelta(days=3), {"league_id": "39", "verdict": "rejected",
                                                       "reasons": ["pooled log loss"]}),
        run(w, "champion", AS_OF - timedelta(days=2), {"league_id": "40", "decision": "D54"}),
        run(w, "retired", AS_OF - timedelta(days=1), {}, component="phase1b"),
        run(w, "champion", NOW + timedelta(days=1), {"decision": "D99"}),  # after now: unseen
        run(w, "ok", AS_OF, {}),  # not a decision
    ]  # fmt: skip
    w.s.commit()
    return w, lg, runs


def test_the_audit_log_is_complete_and_filters_like_an_independent_filter(
    tmp_path: Path,
) -> None:
    w, lg, _ = audit_world(tmp_path)
    log = st.audit(w.s, NOW)
    # every override event once, every decision made by now once (World's champion included)
    n_events = len(w.s.scalars(select(models.OverrideEvent)).all())
    MR = models.ModelRun
    decided = w.s.scalars(select(MR).where(MR.status.in_(("champion", "rejected", "retired")),
                                           MR.created_at <= NOW)).all()  # fmt: skip
    assert log.total == len(log.entries) == n_events + len(decided) == 3 + 4
    assert [e.at for e in log.entries] == sorted((e.at for e in log.entries), reverse=True)
    kinds = [e.kind for e in log.entries]
    assert kinds.count("override added") == 2 and kinds.count("override revoked") == 1
    assert sorted(k for k in kinds if not k.startswith("override")) == [
        "promoted", "promoted", "rejected", "retired"]  # fmt: skip
    by_kind = {e.kind: e for e in log.entries}
    rev = by_kind["override revoked"]
    assert rev.why == "news was wrong" and rev.who == "owner" and rev.match_id is not None
    assert rev.what.startswith("T1 v T2: T1 goals scored ×1.2") and rev.competition == "L39"
    rej = by_kind["rejected"]
    assert rej.who == "holdout gate" and rej.why == "Failed: pooled log loss."
    assert rej.competition_id == lg
    d54 = next(e for e in log.entries if e.ref == "D54")
    assert d54.who == "owner" and d54.why == "Owner decision D54." and d54.competition == "L40"
    assert log.whos == sorted({e.who for e in log.entries})
    assert "D99" not in {e.ref for e in log.entries}
    # every filter combination equals filtering the full list independently
    comps = [None] + [int(c.value) for c in log.competitions]
    for kind, comp, who, (start, end) in itertools.product(
        [None, *log.kinds],
        comps,
        [None, *log.whos],
        [(None, None), (NOW - timedelta(hours=24), None), (None, AS_OF)],
    ):
        got = st.audit(w.s, NOW, kind, comp, who, start, end)
        want = [e for e in log.entries
                if (kind is None or e.kind == kind) and (comp is None or e.competition_id == comp)
                and (who is None or e.who == who) and (start is None or e.at >= start)
                and (end is None or e.at <= end)]  # fmt: skip
        assert got.entries == want and got.total == log.total


# --------------------------------------------------------------------------- routing


def test_thresholds_are_the_code_constants_and_routes_name_no_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for t in st.thresholds():
        area, mod, const, _ = next(x for x in st.THRESHOLDS if x[2] == t.name.split(".")[1]
                                   and x[1].endswith("." + t.name.split(".")[0]))  # fmt: skip
        assert t.value == st._value(getattr(importlib.import_module(mod), const)), t
    names = {t.name for t in st.thresholds()}
    assert {"drift.ABS_P", "drift.REL_MU", "trend.MIN_ALERT_N", "serve.STALE_AFTER",
            "data_quality.RESULT_OVERDUE", "shapes.REQUIRED_SHARE"} <= names  # fmt: skip
    vals = {t.name: t.value for t in st.thresholds()}
    assert vals["serve.STALE_AFTER"] == "9 days" and vals["jobs.MONITOR_EVERY"] == "6 h"
    # the workflows say who sends what
    wfs = {w.name: w for w in st.workflows()}
    assert wfs["capture"].alert and wfs["capture"].on_change and wfs["discord"].dashboard
    assert "0 6 * * *" in wfs["discord"].crons
    assert "discord digest" in Path(".github/workflows/discord.yml").read_text()
    # over HTTP: no webhook URL ever reaches the browser
    secret = "https://discord.example/api/webhooks/123/secret-token"
    from adatta import config

    real = config.get_settings()
    monkeypatch.setattr(config, "get_settings", lambda: real.model_copy(
        update={"alert_webhook_url": secret, "dashboard_webhook_url": secret}))  # fmt: skip
    monkeypatch.setattr(test_serve, "create_engine", lambda url: create_engine(
        url, poolclass=StaticPool, connect_args={"check_same_thread": False}))  # fmt: skip
    w, _, _ = audit_world(tmp_path)
    client = TestClient(create_app(lambda: Session(w.engine), ctx(w), clock=lambda: NOW))
    r = client.get("/api/settings")
    assert r.status_code == 200 and secret not in r.text and "secret-token" not in r.text
    j = r.json()
    assert all(x["set_here"] for x in j["routes"]) and j["footer"] == st.FOOTER
    assert {x["destination"] for x in j["routes"]} == {"alert webhook", "dashboard webhook"}
    a = client.get("/api/audit", params={"kind": "override added"}).json()
    assert len(a["entries"]) == 2 and a["total"] == 7
    d = client.get("/api/digest")
    assert d.status_code == 200 and secret not in d.text


# --------------------------------------------------------------------------- digest


def stale_world(tmp_path: Path) -> tuple[World, datetime]:
    """A refit fresh 24 hours ago and stale now, a newer one failed since, and a fixture in
    the next 7 days."""
    w = World(tmp_path)
    w.refit(AS_OF)
    now = AS_OF + serve.STALE_AFTER + timedelta(hours=12)
    failed = w.refit(AS_OF + timedelta(days=8))
    r = w.s.get(models.ModelRun, failed)
    assert r is not None
    r.status = "failed"
    r.created_at = now - timedelta(hours=2)  # made after yesterday's digest
    w.fixture(K)
    w.s.commit()
    assert now < K < now + st.AHEAD
    return w, now


def test_downgrades_are_recomputed_at_both_ends(tmp_path: Path) -> None:
    w, now = stale_world(tmp_path)
    down = st.downgrades(w.s, ctx(w), now)
    assert len(down) == 2
    assert down[0].startswith("- england bundle: freshness ok → stale (refit as of 9 Nov, "
                              "10 days old)")  # fmt: skip
    assert down[1].startswith("- england bundle: stability ok → limited (latest refit")
    assert all("1 match in the next 7 days" in x for x in down)
    # 24 hours later nothing new got worse
    assert st.downgrades(w.s, ctx(w), now + timedelta(hours=24)) == []
    # a capability that was available yesterday and is not now
    CSC = models.CompetitionSourceCapability
    lg = w.s.scalar(select(models.Competition.competition_id)
                    .where(models.Competition.source_ref == "39"))  # fmt: skip
    assert lg is not None
    season = w.season[39]
    w.s.add(CSC(competition_id=lg, season_id=season, source_id="api_football",
                capability="has_xg", status="available", coverage_ratio=1.0,
                valid_from=AS_OF, valid_to=now - timedelta(hours=1),
                last_audited_at=AS_OF))  # fmt: skip
    w.s.add(CSC(competition_id=lg, season_id=season, source_id="api_football",
                capability="has_xg", status="partial", coverage_ratio=0.5,
                valid_from=now - timedelta(hours=1), last_audited_at=now))  # fmt: skip
    w.s.commit()
    down = st.downgrades(w.s, ctx(w), now)
    assert down[-1] == "- L39: source capability ok → limited; 1 match in the next 7 days."


def test_the_digest_is_reproducible_and_counts_only_before_the_edge_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, now = stale_world(tmp_path)
    c = ctx(w)
    mid = w.s.scalars(select(models.Match.match_id)).first()
    assert mid is not None
    w.tick(now)  # a forecast to override
    aov.add(w.s, c, mid, param(1.1, why="striker back"), now - timedelta(hours=1), "owner",
            "sha")  # fmt: skip
    w.s.commit()
    d = st.digest(w.s, c, now)
    assert d == st.digest(w.s, c, now)  # the same text as of the same time
    text = "\n".join(d.posts)
    assert all(len(p) <= st.TEXT_LIMIT for p in d.posts)
    assert "**Overrides:** 1 added, 0 revoked in the last 24 h; in force on 1 match in" in text
    assert "- added: T1 v T2: T1 goals scored ×1.1 (L39, " in text and "striker back" in text
    assert "**Confidence downgrades** in the last 24 h: 2." in text
    assert d.counts == {"overrides": 1, "in_force": 1, "downgrades": 2, "posts": 1}
    assert d.posts[-1].endswith(f"_{st.FOOTER}_")
    edge = next(x for x in text.splitlines() if x.startswith("**Edge:**"))
    assert "%" not in edge and not any(t in edge for t in TEAMS) and "A count, not a claim" in edge
    # what the edge part says in each state of the test
    priced = [("T1 v T2", "home", 0.6, 2.0), ("T1 v T2", "away", 0.2, 3.0)]
    monkeypatch.setattr(st, "_priced", lambda fx: priced)

    def status(s: Any) -> sc.EdgeTest:
        return sc.EdgeTest(rule="r", milestone="T-24h", markets=["1X2"],
                           window_from=datetime(2026, 12, 7, tzinfo=UTC),
                           window_to=datetime(2027, 3, 1, tzinfo=UTC),
                           opens_after=datetime(2027, 3, 2, tzinfo=UTC), selections=5,
                           matches=2, status=s)  # fmt: skip

    z = ZoneInfo("UTC")
    for s in ("not started", "open", "ready to read"):
        monkeypatch.setattr(views, "edge_test_status", lambda *_, s=s: status(s))
        lines = st.edge_lines(w.s, c, now, z)
        assert len(lines) == 1 and "%" not in lines[0] and "T1" not in lines[0]
        assert "1 of 2 priced selections, on 1 match," in lines[0]
    monkeypatch.setattr(views, "edge_test_status", lambda *_: status("failed"))
    lines = st.edge_lines(w.s, c, now, z)
    assert len(lines) == 1 and "no selection is called edge" in lines[0] and "T1" not in lines[0]
    monkeypatch.setattr(views, "edge_test_status", lambda *_: status("passed"))
    lines = st.edge_lines(w.s, c, now, z)
    assert lines[1] == "- T1 v T2: home, ours 60%, odds 2.00, EV +20%"


def test_a_quiet_day_still_posts(tmp_path: Path) -> None:
    w, _, _ = published(tmp_path)
    d = st.digest(w.s, ctx(w), NOW)
    assert "Nothing to report on overrides or confidence in the last 24 h." in d.posts[0]
    assert d.counts["posts"] == 1


def test_long_digests_split_on_lines() -> None:
    lines = [f"line {i} " + "x" * 300 for i in range(20)]
    posts = st.split(lines)
    assert len(posts) > 1 and all(len(p) <= st.TEXT_LIMIT for p in posts)
    assert "\n".join(posts).splitlines() == lines
    assert st.split(["y" * 5000]) == ["y" * st.TEXT_LIMIT]


def test_the_digest_posts_as_text_and_logs_counts_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sent: list[dict[str, object]] = []

    def handle(req: httpx.Request) -> httpx.Response:
        import json

        sent.append(json.loads(req.content))
        return httpx.Response(204)

    http = httpx.Client(transport=httpx.MockTransport(handle))
    counts = discord.post_texts("https://hook.example", ["one", "two"], http=http)
    assert counts == {"posts": 2, "chars": 6}
    assert [s["content"] for s in sent] == ["one", "two"]
    assert all(s["allowed_mentions"] == {"parse": []} for s in sent)
    discord.log("digest", counts)
    assert capsys.readouterr().out == "discord digest: posts 2, chars 6\n"


# --------------------------------------------------------------------------- isolation


def test_nothing_downstream_reads_settings_or_the_digest() -> None:
    for d in ("adatta/model", "adatta/eval", "adatta/edge", "adatta/sim", "adatta/monitor",
              "adatta/capture"):  # fmt: skip
        for f in Path(d).rglob("*.py"):
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.ImportFrom) and n.module:
                    assert n.module != "adatta.api.settings", f
                    assert not (n.module == "adatta.api"
                                and any(a.name == "settings" for a in n.names)), f  # fmt: skip
                if isinstance(n, ast.Import):
                    assert all(a.name != "adatta.api.settings" for a in n.names), f
    # odds stay behind views: the settings module never names an odds table or market.py
    tree = ast.parse(Path("adatta/api/settings.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {x for x in names if "Odds" in x}
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom | ast.Import)
                for a in n.names}  # fmt: skip
    assert "adatta.api.market" not in mods and "market" not in imported


def test_the_world_champion_is_listed(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.s.commit()
    log = st.audit(w.s, AS_OF + timedelta(days=1))
    assert [(e.kind, e.what, e.who) for e in log.entries] == [
        ("promoted", f"{PROD} (phase1b)", "not recorded")]  # fmt: skip
    assert log.entries[0].competition == "five bundles"
