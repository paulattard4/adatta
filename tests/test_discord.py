"""Dashboard pages on Discord (D90): stale and unforecast competitions are said, never
posted as current; one message per image within Discord's limits; a 429 waits as told; the
public log names no team."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from adatta.api import discord as dc

URL = "https://discord.test/api/webhooks/1/x"
DAY = date(2026, 12, 5)


def fixture(mid: int, milestone: str | None, reason: str | None = None) -> dict[str, Any]:
    head = {"milestone": milestone} if milestone else None
    return {"match_id": mid, "home": "Arsenal", "away": "Chelsea", "headline": head,
            "no_projection_reason": reason}  # fmt: skip


def group(cid: int, rows: list[dict[str, Any]], stale: bool = False) -> dict[str, Any]:
    fresh = {"stale": stale, "age_days": 12.0 if stale else 4.0,
             "refit_as_of": "2026-11-30T00:00:00+00:00"}  # fmt: skip
    return {"competition_id": cid, "name": f"League {cid}", "country": "England",
            "freshness": fresh, "fixtures": rows}  # fmt: skip


def test_the_day_plan_says_stale_and_missing_in_place_of_an_image() -> None:
    fx = {"competitions": [
        group(39, [fixture(1, "T-24h"), fixture(2, "T-24h"), fixture(3, "initial"),
                   fixture(4, None, "no refit")]),
        group(40, [fixture(5, "T-24h")], stale=True),
        group(41, [fixture(6, None, "lineups pending")]),
        group(42, []),
    ]}  # fmt: skip
    header, items = dc.matchday(fx, DAY)
    assert "Saturday 5 December" in header and "6 matches in 3 competitions" in header
    shot, stale, none = items
    assert isinstance(shot, dc.Shot)
    assert shot.path == "/?from=2026-12-05&to=2026-12-05&competition=39"
    assert shot.selector == 'section[data-competition="39"]' and shot.expect_rows == 4
    assert "forecasts from T-24h (2), initial (1)" in shot.caption
    assert shot.caption.endswith("· 1 without one")
    assert isinstance(stale, dc.Note) and "12 days old (stale)" in stale.text
    assert isinstance(none, dc.Note) and "lineups pending" in none.text


def test_the_day_is_the_readers_and_pre_match_only() -> None:
    now = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)
    start, end = dc.day_bounds(DAY, "Europe/Malta", now)
    assert start == now  # nothing already kicked off
    assert end == datetime(2026, 12, 5, 22, 59, 59, tzinfo=UTC)
    early = datetime(2026, 12, 4, 20, 0, tzinfo=UTC)
    assert dc.day_bounds(DAY, "Europe/Malta", early)[0] == datetime(2026, 12, 4, 23, 0,
                                                                    tzinfo=UTC)  # fmt: skip


def test_a_tall_panel_is_cut_between_rows() -> None:
    rows = [100 + 300 * k for k in range(1, 9)]  # a panel from 100 to 2,500, rows of 300
    got = dc.slices(100, 2400, rows, limit=1000)
    assert got == [(100, 1000), (1000, 1900), (1900, 2500)]
    assert all(b - a <= 1000 for a, b in got) and all(b in rows for _, b in got)
    assert dc.slices(0, 2500, [], limit=1000) == [(0, 1000), (1000, 2000), (2000, 2500)]
    assert dc.slices(0, 800, [300], limit=1000) == [(0, 800)]


def test_weekly_is_three_pages_and_last_week() -> None:
    _, items = dc.weekly(date(2026, 12, 8))
    paths = [i.path for i in items if isinstance(i, dc.Shot)]
    assert paths == ["/ops", "/played?from=2026-12-01&to=2026-12-07", "/edge"]


def images(tmp_path: Path, sizes: list[int]) -> list[dc.Posted]:
    out: list[dc.Posted] = []
    for i, n in enumerate(sizes):
        f = tmp_path / f"{i:03d}.png"
        f.write_bytes(b"\x89PNG" + b"0" * n)
        out.append(dc.Image(f"**England · League {i}** Arsenal v Chelsea", f))
    return out


@respx.mock
def test_one_message_per_image_and_a_429_waits(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def answer(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        if len(calls) == 2:
            return httpx.Response(429, json={"retry_after": 1.5})
        return httpx.Response(204)

    respx.post(URL).mock(side_effect=answer)
    waits: list[float] = []
    done = [*images(tmp_path, [100, 200]), dc.Note("**League 9**: stale")]
    got = dc.post(URL, "**Fixtures**", done, httpx.Client(), sleep=waits.append)
    assert got == {"images": 2, "notes": 1, "bytes": 308, "oversize": 0}
    assert waits == [1.5] and len(calls) == 5  # header, 429, image, image, note
    assert json.loads(calls[0].content)["allowed_mentions"] == {"parse": []}
    body = calls[2].content
    assert b'name="files[0]"' in body and b"payload_json" in body and b"League 0" in body


@respx.mock
def test_too_large_is_said_not_sent(tmp_path: Path) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(204))
    big = images(tmp_path, [dc.MAX_BYTES + 1])
    got = dc.post(URL, "h", big, httpx.Client(), sleep=lambda _: None)
    assert got["oversize"] == 1 and got["images"] == 0
    assert b"too large" in route.calls[-1].request.content


@respx.mock
def test_rate_limited_for_good_fails(tmp_path: Path) -> None:
    respx.post(URL).mock(return_value=httpx.Response(429, json={"retry_after": 0}))
    with pytest.raises(RuntimeError):
        dc.post(URL, "h", [], httpx.Client(), sleep=lambda _: None)


@respx.mock
def test_the_public_log_names_no_team(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    respx.post(URL).mock(return_value=httpx.Response(204))
    fx = {"competitions": [group(39, [fixture(1, "T-24h")]), group(40, [fixture(2, "T-24h")],
                                                                    stale=True)]}  # fmt: skip
    monkeypatch.setattr(dc, "plan", lambda kind, day, *_: dc.matchday(fx, day))
    monkeypatch.setattr(dc, "render", lambda items, *_: [
        *images(tmp_path, [10]), *[i for i in items if isinstance(i, dc.Note)]])  # fmt: skip
    monkeypatch.setenv("DASHBOARD_WEBHOOK_URL", URL)
    assert dc.main(["matchday", "--day", "2026-12-05"]) == 0
    got = capsys.readouterr()
    assert got.out == "discord matchday: images 1, notes 1, bytes 14, oversize 0\n"
    assert got.err == "" and "Arsenal" not in got.out and "League" not in got.out
