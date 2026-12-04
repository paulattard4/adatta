"""Dashboard pages on Discord (D90; docs/DASHBOARD_TASKS.md "Dashboard pages on Discord").

The dashboard stays local-only (owner, 2026-11-11). A scheduled workflow (`discord.yml`)
starts the read-only API and the web app on its runner, opens pages in headless Chromium at
phone width and posts screenshots of their panels to a private channel's incoming webhook
(`DASHBOARD_WEBHOOK_URL`). What is posted is the page itself; nothing is drawn a second way.

- matchday: the day's fixture list, one image per competition. A competition whose refit
  is stale (the page's own rule, `serve.STALE_AFTER`) or that has no forecast yet gets a
  line saying so in place of its image (principle 8).
- weekly (Tuesday): the operations page, last week's played page and the edge page, one
  image per panel (filters left out).
- digest (D96): the daily digest's text (`/api/digest`: override activity, confidence
  downgrades, the edge test's counts), posted in the matchday run before its images.

The repo is public, so its Actions logs are too: they carry counts only, never a team, a
number, an image or the webhook. 0 API-Football requests.

    uv run --group post python -m adatta.api.discord matchday [--day 2026-12-05] [--dry-run DIR]
    uv run --group post python -m adatta.api.discord digest [--dry-run DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from adatta.config import Settings

API = "http://127.0.0.1:8000"
WEB = "http://127.0.0.1:3000"
PHONE = {"width": 390, "height": 844}
WIDEST = 1200  # a page whose tables scroll sideways at phone width is widened up to this
PIXEL_RATIO = 2  # sharp when zoomed on a phone
SLICE = 2000  # CSS px per image of a tall panel
MAX_SLICES = 4  # beyond this a panel's rest is named, not posted
MAX_BYTES = 10 * 1024 * 1024  # Discord's attachment limit without a boost
TEXT_LIMIT = 2000
RETRIES = 5
WAIT = 300_000  # ms; a cold API on the runner answers its first queries slowly
# the page's top-level panels, the filters left out
PANELS = "main .panel:not(.filters), main section.panel"
WEEKLY = (("Operations", "/ops"), ("Played, last 7 days", "/played?from={a}&to={b}"),
          ("Edge", "/edge"))  # fmt: skip


@dataclass(frozen=True)
class Shot:
    """A page to open and the panels of it to post, each with this caption."""

    path: str
    selector: str
    caption: str
    expect_rows: int | None = None  # fixture rows the panel shows once the right day loaded


@dataclass(frozen=True)
class Note:
    text: str


@dataclass(frozen=True)
class Image:
    caption: str
    file: Path


Item = Shot | Note
Posted = Image | Note


# --------------------------------------------------------------------------- planning


def day_bounds(day: date, tz: str, now: datetime) -> tuple[datetime, datetime]:
    """The day in the reader's time zone, from now (pre-match only) to its end, in UTC."""
    z = ZoneInfo(tz)
    start = datetime(day.year, day.month, day.day, tzinfo=z)
    end = start + timedelta(days=1) - timedelta(seconds=1)
    return max(start.astimezone(UTC), now), end.astimezone(UTC)


def _as_of(fresh: dict[str, Any]) -> str:
    t = fresh.get("refit_as_of")
    return datetime.fromisoformat(t).strftime("%-d %b") if t else "none"


def _n(k: int) -> str:
    return f"{k} match" + ("" if k == 1 else "es")


def matchday(fx: dict[str, Any], day: date) -> tuple[str, list[Item]]:
    """The header and one item per competition of an /api/fixtures answer for the day."""
    items: list[Item] = []
    groups = [g for g in fx["competitions"] if g["fixtures"]]
    n = sum(len(g["fixtures"]) for g in groups)
    for g in groups:
        name = f"{g['country']} · {g['name']}"
        rows, fresh = g["fixtures"], g["freshness"]
        if fresh["stale"]:
            age = fresh.get("age_days")
            old = f"{age:.0f} days old" if age is not None else "missing"
            items.append(Note(f"**{name}**: {_n(len(rows))}, not posted: the latest refit "
                              f"({_as_of(fresh)}) is {old} (stale)."))  # fmt: skip
            continue
        made = Counter(r["headline"]["milestone"] for r in rows if r["headline"])
        if not made:
            why = (rows[0]["no_projection_reason"] or "no reason given").rstrip(".")
            items.append(Note(f"**{name}**: {_n(len(rows))}, no forecast yet ({why})."))
            continue
        at = ", ".join(f"{k} ({v})" for k, v in sorted(made.items()))
        missing = len(rows) - sum(made.values())
        caption = f"**{name}** · {_n(len(rows))} · forecasts from {at}"
        if missing:
            caption += f" · {missing} without one"
        cid = g["competition_id"]
        items.append(Shot(path=f"/?from={day}&to={day}",  # one load, every panel
                          selector=f'section[data-competition="{cid}"]', caption=caption,
                          expect_rows=len(rows)))  # fmt: skip
    header = (f"**Fixtures, {day:%A %-d %B}** · {_n(n)} in {len(groups)} competitions · "
              "posterior means with 90% intervals; kickoffs in local time")  # fmt: skip
    return header, items


def weekly(today: date) -> tuple[str, list[Item]]:
    a, b = today - timedelta(days=7), today - timedelta(days=1)
    items: list[Item] = [Shot(path=p.format(a=a, b=b), selector=PANELS, caption=f"**{t}**")
                         for t, p in WEEKLY]  # fmt: skip
    return f"**Weekly pages, {today:%A %-d %B}**", items


# --------------------------------------------------------------------------- rendering


def slices(top: float, height: float, cuts: Sequence[float],
           limit: float = SLICE) -> list[tuple[float, float]]:  # fmt: skip
    """A tall panel cut into pieces of at most `limit`, each ending where a row or block of
    it ends (a match is never split across two images) unless none ends in reach."""
    end, start, out = top + height, top, []
    while end - start > limit:
        ok = [c for c in cuts if start + limit / 4 < c <= start + limit]
        stop = max(ok) if ok else start + limit
        out.append((start, stop))
        start = stop
    return [*out, (start, end)]


_TOP = """(els) => els.filter(e => !e.parentElement.closest('.panel, section')).map(e => {
  const r = e.getBoundingClientRect(), h = e.querySelector('h1,h2,h3');
  const cuts = [...e.querySelectorAll(':scope > *, .fx-row, tr')]
    .map(c => c.getBoundingClientRect().bottom + scrollY);
  return [r.left + scrollX, r.top + scrollY, r.width, r.height, h ? h.textContent : '', cuts];
})"""
_ROWS = "([sel, n]) => document.querySelectorAll(sel + ' .fx-row').length === n"
_OVERFLOW = """() => Math.max(0, ...[...document.querySelectorAll('main *')]
  .filter(e => getComputedStyle(e).overflowX !== 'visible')
  .map(e => e.scrollWidth - e.clientWidth))"""
_LOADED = """() => ![...document.querySelectorAll('.panel')]
  .some(e => /^(Loading|Could not load)/.test(e.textContent.trim()))"""


def render(items: Sequence[Item], out: Path, tz: str, web: str = WEB) -> list[Posted]:
    """Screenshot each Shot's panels (tall ones in slices); Notes pass through."""
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    done: list[Posted] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=PHONE, device_scale_factor=PIXEL_RATIO,  # type: ignore[arg-type]
                                  timezone_id=tz, locale="en-GB")  # fmt: skip
        page = ctx.new_page()
        page.set_default_timeout(WAIT)
        opened: str | None = None
        shots = 0
        for item in items:
            if isinstance(item, Note):
                done.append(item)
                continue
            t0 = time.monotonic()
            if item.path != opened:  # a page loads once for all the panels shot from it
                page.set_viewport_size(PHONE)  # type: ignore[arg-type]
                page.goto(web + item.path, wait_until="domcontentloaded")
                opened = item.path
            if item.expect_rows is not None:  # the address's day, not the default range
                page.wait_for_function(_ROWS, arg=[item.selector, item.expect_rows])
            page.wait_for_selector(item.selector)
            page.wait_for_function(_LOADED)
            page.wait_for_load_state("networkidle")
            for _ in range(3):  # a table cut off at phone width is shown whole, wider
                extra = int(page.evaluate(_OVERFLOW))
                width = page.viewport_size["width"] if page.viewport_size else PHONE["width"]
                if extra <= 0 or width >= WIDEST:
                    break
                page.set_viewport_size({"width": min(width + extra + 8, WIDEST),
                                        "height": PHONE["height"]})  # fmt: skip
                page.wait_for_timeout(300)
            boxes = page.eval_on_selector_all(item.selector, _TOP)
            for x, y, w, h, head, cuts in boxes:
                title = item.caption + (f" · {head.strip()}" if head.strip() and
                                        item.expect_rows is None else "")  # fmt: skip
                pieces = slices(y, h, cuts)
                parts = len(pieces)
                for i, (top, stop) in enumerate(pieces[:MAX_SLICES]):
                    f = out / f"{len(done):03d}.png"
                    clip = {"x": x, "y": top, "width": w, "height": stop - top}
                    page.screenshot(path=str(f), full_page=True, clip=clip)  # type: ignore[arg-type]
                    part = f" ({i + 1}/{parts})" if parts > 1 else ""
                    done.append(Image(title + part, f))
                if parts > MAX_SLICES:
                    done.append(Note(f"{title}: {parts - MAX_SLICES} more screens not posted; "
                                     "the rest is on the dashboard."))  # fmt: skip
            shots += 1
            print(f"discord shot {shots}: {time.monotonic() - t0:.0f}s")  # counts only
        browser.close()
    return done


# --------------------------------------------------------------------------- posting


def _send(http: httpx.Client, url: str, sleep: Callable[[float], None],
          **kw: Any) -> None:  # fmt: skip
    for _ in range(RETRIES):
        r = http.post(url, **kw)
        if r.status_code == 429:  # Discord says how long to wait
            try:
                wait = float(r.json().get("retry_after", 1.0))
            except ValueError:
                wait = float(r.headers.get("retry-after", 1.0))
            sleep(wait)
            continue
        r.raise_for_status()
        return
    raise RuntimeError(f"rate-limited {RETRIES} times")


def post(url: str, header: str, done: Sequence[Posted], http: httpx.Client | None = None,
         sleep: Callable[[float], None] = time.sleep) -> dict[str, int]:  # fmt: skip
    """One message for the header, then one per image or note, in order. Returns counts."""
    client = http or httpx.Client(timeout=60)
    quiet: dict[str, Any] = {"allowed_mentions": {"parse": []}}
    counts = {"images": 0, "notes": 0, "bytes": 0, "oversize": 0}

    def text(t: str) -> None:
        _send(client, url, sleep, json={"content": t[:TEXT_LIMIT], **quiet})

    text(header)
    for d in done:
        if isinstance(d, Note):
            text(d.text)
            counts["notes"] += 1
            continue
        data = d.file.read_bytes()
        if len(data) > MAX_BYTES:
            text(f"{d.caption}: image too large for Discord, not posted.")
            counts["oversize"] += 1
            continue
        _send(client, url, sleep,
              data={"payload_json": json.dumps({"content": d.caption[:TEXT_LIMIT], **quiet})},
              files={"files[0]": (d.file.name, data, "image/png")})  # fmt: skip
        counts["images"] += 1
        counts["bytes"] += len(data)
    return counts


def post_texts(url: str, texts: Sequence[str], http: httpx.Client | None = None,
               sleep: Callable[[float], None] = time.sleep) -> dict[str, int]:  # fmt: skip
    """One message per text (each already at most TEXT_LIMIT). Returns counts."""
    client = http or httpx.Client(timeout=60)
    for t in texts:
        _send(client, url, sleep, json={"content": t[:TEXT_LIMIT],
                                        "allowed_mentions": {"parse": []}})  # fmt: skip
    return {"posts": len(texts), "chars": sum(len(t) for t in texts)}


def digest(a: argparse.Namespace, settings: Settings) -> int:
    """The daily digest (D96): built by the API, posted as text; the log gets counts."""
    r = httpx.get(f"{a.api}/api/digest", timeout=WAIT / 1000)
    r.raise_for_status()
    posts = [str(x) for x in r.json()["posts"]]
    if a.dry_run is not None:
        a.dry_run.mkdir(parents=True, exist_ok=True)
        (a.dry_run / "digest.txt").write_text("\n\n".join(posts) + "\n")
        log("digest", {"posts": len(posts), "posted": 0})
        return 0
    if not settings.dashboard_webhook_url:
        print("discord: DASHBOARD_WEBHOOK_URL is not set", file=sys.stderr)
        return 1
    log("digest", post_texts(settings.dashboard_webhook_url, posts))
    return 0


def log(kind: str, counts: dict[str, int]) -> None:
    """The one line the public log gets: counts only."""
    print(f"discord {kind}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


# --------------------------------------------------------------------------- CLI


def plan(kind: str, day: date, tz: str, now: datetime,
         api: str = API) -> tuple[str, list[Item]]:  # fmt: skip
    if kind == "weekly":
        return weekly(day)
    start, end = day_bounds(day, tz, now)
    r = httpx.get(f"{api}/api/fixtures", params={"start": start.isoformat(),
                                                 "end": end.isoformat()}, timeout=120)  # fmt: skip
    r.raise_for_status()
    return matchday(r.json(), day)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adatta.api.discord")
    ap.add_argument("kind", choices=["matchday", "weekly", "digest"])
    ap.add_argument("--day", type=date.fromisoformat, default=None)
    ap.add_argument(
        "--check",
        action="store_true",
        help="print has=1 when there is anything to post, has=0 otherwise",
    )
    ap.add_argument("--api", default=API)
    ap.add_argument("--web", default=WEB)
    ap.add_argument(
        "--dry-run",
        type=Path,
        default=None,
        help="render into this folder and write the captions; post nothing",
    )
    a = ap.parse_args(argv)
    settings = Settings()
    if a.kind == "digest":
        return digest(a, settings)
    tz = settings.dashboard_tz or "UTC"
    now = datetime.now(UTC)
    day = a.day or now.astimezone(ZoneInfo(tz)).date()
    header, items = plan(a.kind, day, tz, now, a.api)
    if a.check:
        print(f"has={int(bool(items))}")
        return 0
    if not items:
        log(a.kind, {"items": 0})
        return 0
    if a.dry_run is None and not settings.dashboard_webhook_url:
        print("discord: DASHBOARD_WEBHOOK_URL is not set", file=sys.stderr)
        return 1
    out = a.dry_run or Path(".discord")
    done = render(items, out, tz, a.web)
    if a.dry_run is not None:
        lines = [header] + [d.text if isinstance(d, Note) else f"{d.file.name}: {d.caption}"
                            for d in done]  # fmt: skip
        (out / "captions.txt").write_text("\n".join(lines) + "\n")
        log(a.kind, {"images": sum(isinstance(d, Image) for d in done),
                     "notes": sum(isinstance(d, Note) for d in done), "posted": 0})  # fmt: skip
        return 0
    log(a.kind, post(settings.dashboard_webhook_url, header, done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
