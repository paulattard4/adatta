"""The bets results channel on Discord (D168; owner, 2026-12-29): every selection the bets page
counts with its defaults (decision at the last forecast before kickoff, every competition, 1X2,
O/U 2.5 and BTTS, every selection above the market, 1 unit at the bookmakers' average odds as
quoted, settled on the 90-minute score), from the bets view itself, so the channel and the page
agree.

    python -m adatta.api.bets_post settled   # results.yml, every 5 minutes: each new result
    python -m adatta.api.bets_post daily     # discord.yml, each morning: yesterday and to date

Posts are Discord embeds in the odds alerts' style (`adatta.capture.odds_alert`): one per league,
titled with the country's flag, the country and the league, in the same order (countries
alphabetical, regions last, then tier and kickoff); each match a field with its score and
profit over a small table of its bets; the colour green, red or grey by the league's profit.
`settled` posts each match's bets once, a few minutes after its result is stored; what was
posted is kept in the store (POSTED, a week of keys), saved after every message, so a rerun
never posts twice. `daily` posts yesterday's totals (the reader's day, DASHBOARD_TZ) and every
bet's to date with the page's 95% interval. Posts go to BETS_WEBHOOK_URL only; off when unset.
The repo is public: logs carry counts only. Evaluation only: odds never reach a model
(principle 1). 0 API-Football requests."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from adatta.adapters.storage import RawStore, try_get
from adatta.api import schemas as sc
from adatta.capture import odds_alert as oa

POSTED = "discord/bets_posted.json"
LOOKBACK = timedelta(hours=36)  # results the 15-minute backstop stored late still post
KEEP = timedelta(days=7)
SELECTIONS = {("1X2", "home"): "Home", ("1X2", "draw"): "Draw", ("1X2", "away"): "Away",
              ("OU2.5", "over"): "Over 2.5", ("OU2.5", "under"): "Under 2.5",
              ("BTTS", "yes"): "BTTS Yes", ("BTTS", "no"): "BTTS No"}  # fmt: skip
ORDER = {k: i for i, k in enumerate(SELECTIONS)}  # a match's bets: 1X2, O/U 2.5, BTTS
MARKETS = (("1X2", "1X2"), ("OU2.5", "O/U 2.5"), ("BTTS", "BTTS"))
GREEN, RED, GREY = 0x2ECC71, 0xE74C3C, 0x95A5A6
FOOTER = ("1 unit a bet at the bookmakers' average odds · decided at our last forecast before "
          "kickoff · ours and mkt: probability %, the market's margin removed")  # fmt: skip
HEAD = f"{'Bet':<10}{'':2}{'Odds':>5}{'P/L':>7}{'Ours':>6}{'Mkt':>6}"

Payload = dict[str, Any]
Send = Callable[[Payload], None]


def key(b: sc.Bet) -> str:
    return f"{b.match_id}:{b.market}:{b.selection}"


def pl(b: sc.Bet) -> float:
    """1 unit at the average odds as quoted; a void returns the stake (the page's `pl`)."""
    return 0.0 if b.won is None else (b.odds_mean - 1.0 if b.won else -1.0)


def totals(bets: Sequence[sc.Bet]) -> dict[str, Any]:
    """The bets page's totals: profit, ROI with mean ± 1.96 sd/√n, wins."""
    xs = [pl(b) for b in bets]
    n = len(xs)
    mean = sum(xs) / n if n else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else None
    half = None if sd is None else 1.96 * sd / math.sqrt(n)
    return {"n": n, "won": sum(b.won is True for b in bets), "pl": sum(xs), "roi": mean,
            "lo": None if half is None else mean - half,
            "hi": None if half is None else mean + half}  # fmt: skip


def _u(v: float, d: int = 2, minus: str = "−") -> str:
    return f"{'+' if v > 0 else minus if v < 0 else ''}{abs(v):.{d}f}"


def _pct(v: float) -> str:
    return f"{_u(100 * v, 1)}%"


def colour(v: float) -> int:
    return GREEN if v > 1e-9 else RED if v < -1e-9 else GREY


def sel_name(b: sc.Bet) -> str:
    return b.label or SELECTIONS.get((b.market, b.selection), f"{b.market} {b.selection}")


def row(b: sc.Bet) -> str:
    """A bet in the match's table: ✓ won, ✗ lost, – void (stake returned)."""
    mark = "–" if b.won is None else "✓" if b.won else "✗"
    return (f"{sel_name(b)[:10]:<10}{mark:>2}{b.odds_mean:>5.2f}{_u(pl(b), minus='-'):>7}"
            f"{100 * b.ours:>6.1f}{100 * b.market_p:>6.1f}")  # fmt: skip


def order(x: sc.Bet) -> tuple[Any, ...]:
    return (x.country in oa._REGION, x.country, oa._tier_rank(x.tier), x.competition,
            x.kickoff, x.match_id, ORDER.get((x.market, x.selection), 99), x.market,
            x.selection)  # fmt: skip


def field(bets: Sequence[sc.Bet], zone: ZoneInfo) -> Payload:
    b = bets[0]
    when = b.kickoff.astimezone(zone).strftime("%a %d %b · %H:%M")
    net = sum(pl(x) for x in bets)
    table = "\n".join([HEAD, *(row(x) for x in bets)])
    return {"name": f"{b.home} {b.home_goals}–{b.away_goals} {b.away} · {_u(net)}"[:256],
            "value": f"🕒 {when}\n```\n{table}\n```"[:1024], "inline": False}  # fmt: skip


def embeds(bets: Sequence[sc.Bet], tz: str) -> list[tuple[Payload, list[str]]]:
    """One embed per league (a long league continues in another), with the keys it carries."""
    zone = ZoneInfo(tz)
    leagues: dict[tuple[str, str], dict[int, list[sc.Bet]]] = defaultdict(dict)
    for b in sorted(bets, key=order):
        leagues[(b.country, b.competition)].setdefault(b.match_id, []).append(b)
    out: list[tuple[Payload, list[str]]] = []
    for (country, comp), matches in leagues.items():
        groups = list(matches.values())
        for i in range(0, len(groups), oa.FIELDS):
            part = groups[i : i + oa.FIELDS]
            flat = [x for g in part for x in g]
            net = sum(pl(x) for x in flat)
            t = totals(flat)
            title = f"{oa.flag(country)}  {country.replace('-', ' ')} · {comp}"
            tier = oa.tier_label(flat[0].tier, flat[0].team_level)
            out.append(({
                "title": (title + (" (cont.)" if i else ""))[:256],
                "description": f"**{tier}** · {t['n']} bet{'s' * (t['n'] != 1)}, "
                               f"{t['won']} won · **{_u(net)}** units",
                "color": colour(net),
                "fields": [field(g, zone) for g in part],
            }, [key(x) for x in flat]))  # fmt: skip
    return out


def payloads(items: Sequence[tuple[Payload, list[str]]]) -> list[tuple[Payload, list[str]]]:
    """Embeds packed into webhook messages within Discord's limits (10 embeds, 6,000
    characters); the footer on each message's last embed."""
    out: list[tuple[Payload, list[str]]] = []
    cur: list[Payload] = []
    keys: list[str] = []
    room = oa.CHARS - len(FOOTER)
    for e, ks in items:
        if cur and (len(cur) == oa.EMBEDS or sum(map(oa._size, cur)) + oa._size(e) > room):
            out.append(({"embeds": cur}, keys))
            cur, keys = [], []
        cur.append(e)
        keys = keys + ks
    if cur:
        out.append(({"embeds": cur}, keys))
    for p, _ in out:
        p["embeds"][-1] = {**p["embeds"][-1], "footer": {"text": FOOTER}}
        p["allowed_mentions"] = {"parse": []}
    return out


def _posted(store: RawStore) -> dict[str, str]:
    raw = try_get(store, POSTED)
    return dict(json.loads(raw)["keys"]) if raw else {}


def _save(store: RawStore, keys: dict[str, str], now: datetime) -> None:
    cut = (now - KEEP).isoformat()
    keep = {k: t for k, t in keys.items() if t >= cut}
    store.put(POSTED, json.dumps({"keys": keep}, sort_keys=True).encode())


def settled(bets: Sequence[sc.Bet], store: RawStore, now: datetime, tz: str, send: Send
            ) -> dict[str, int]:  # fmt: skip
    """The new settled bets, one embed a league, each posted once. The ledger is saved after
    every message, so a failure part way never posts a bet twice."""
    seen = _posted(store)
    new = [b for b in bets if key(b) not in seen]
    msgs = payloads(embeds(new, tz))
    stamp = now.isoformat()
    for p, ks in msgs:
        send(p)
        seen.update({k: stamp for k in ks})
        _save(store, seen, now)
    if not msgs:
        _save(store, seen, now)
    return {"bets": len(new), "matches": len({b.match_id for b in new}), "posts": len(msgs)}


def _table(rows: Sequence[tuple[str, dict[str, Any]]], roi: bool, width: int = 8) -> str:
    head = f"{'':<{width}}{'Bets':>7}{'Won':>7}{'P/L':>9}" + (f"{'ROI':>8}" if roi else "")
    lines = [head]
    for name, t in rows:
        line = f"{name:<{width}}{t['n']:>7,}{t['won']:>7,}{_u(t['pl'], minus='-'):>9}"
        if roi:
            line += f"{_u(100 * t['roi'], 1, minus='-') + '%':>8}"
        lines.append(line)
    return "```\n" + "\n".join(lines) + "\n```"


def _by_market(bets: Sequence[sc.Bet]) -> list[tuple[str, dict[str, Any]]]:
    rows = [("All", totals(bets))]
    rows += [(name, totals([b for b in bets if b.market == mk])) for mk, name in MARKETS]
    return [(n, t) for n, t in rows if t["n"] or n == "All"]


DRAW_GAPS = ((0.0, 0.02, "Gap < 2"), (0.02, 0.05, "Gap 2-5"), (0.05, 2.0, "Gap 5+"))


def draws(yesterday: Sequence[sc.Bet], every: Sequence[sc.Bet]) -> Payload:
    """The draws on their own (owner, 2026-12-29): yesterday, to date with the page's 95%
    interval, and to date by how far we were above the market (percentage points)."""
    y = [b for b in yesterday if (b.market, b.selection) == ("1X2", "draw")]
    a = [b for b in every if (b.market, b.selection) == ("1X2", "draw")]
    rows = [("Yesterday", totals(y)), ("To date", totals(a))]
    rows += [(name, totals([b for b in a if lo <= b.gap < hi])) for lo, hi, name in DRAW_GAPS]
    t = totals(a)
    ci = (f"To date ROI **{_pct(t['roi'])}**, 95% interval {_pct(t['lo'])} to {_pct(t['hi'])}"
          if t["lo"] is not None else f"To date ROI **{_pct(t['roi'])}**")  # fmt: skip
    rate = (f" · won {100 * t['won'] / t['n']:.1f}% against our "
            f"{100 * sum(b.ours for b in a) / t['n']:.1f}% and the market's "
            f"{100 * sum(b.market_p for b in a) / t['n']:.1f}%" if t["n"] else "")  # fmt: skip
    return {"name": "🎯 Draws", "value": _table(rows, True, 10) + "\n" + ci + rate,
            "inline": False}  # fmt: skip


def daily(yesterday: Sequence[sc.Bet], every: Sequence[sc.Bet], day: date,
          since: datetime | None, caution: bool) -> Payload:  # fmt: skip
    """Yesterday's bets and every bet to date, as the bets page totals them: one embed."""
    y, a = totals(yesterday), totals(every)
    fields: list[Payload] = []
    if y["n"]:
        fields.append({"name": "Yesterday", "value": _table(_by_market(yesterday), True),
                       "inline": False})  # fmt: skip
        comp: dict[tuple[str, str], list[sc.Bet]] = defaultdict(list)
        for b in yesterday:
            comp[(b.country, b.competition)].append(b)
        ranked = sorted(comp.items(), key=lambda kv: sum(pl(b) for b in kv[1]), reverse=True)
        if len(ranked) > 1:

            def name(kv: tuple[tuple[str, str], list[sc.Bet]]) -> str:
                (c, lg), bs = kv
                return f"{oa.flag(c)} {lg} {_u(sum(pl(b) for b in bs))}"

            best = f"▲ {name(ranked[0])}\n▼ {name(ranked[-1])}"
            fields.append({"name": "Best and worst", "value": best, "inline": False})
    else:
        fields.append({"name": "Yesterday", "value": "No settled bets.", "inline": False})
    fields.append(draws(yesterday, every))
    start = f" (since {since.strftime('%-d %b %Y')})" if since else ""
    ci = (f"ROI **{_pct(a['roi'])}**, 95% interval {_pct(a['lo'])} to {_pct(a['hi'])}"
          if a["lo"] is not None else f"ROI **{_pct(a['roi'])}**")  # fmt: skip
    fields.append({"name": f"To date{start}", "value": _table(_by_market(every), True) + "\n" + ci,
                   "inline": False})  # fmt: skip
    desc = (f"{y['n']} bet{'s' * (y['n'] != 1)} · {y['won']} won · **{_u(y['pl'])}** units"
            if y["n"] else "No bets settled yesterday")  # fmt: skip
    if caution:
        desc += ("\n⚠️ Our forecasts expect too few goals this season, which flatters draws, "
                 "under 2.5 and BTTS no; the fix's live test (O17) is unread.")  # fmt: skip
    return {"embeds": [{"title": f"📊  Bets · {day.strftime('%a %-d %b %Y')}",
                        "description": desc, "color": colour(y["pl"]), "fields": fields,
                        "footer": {"text": FOOTER}}],
            "allowed_mentions": {"parse": []}}  # fmt: skip


def day_range(day: date, tz: str) -> tuple[datetime, datetime]:
    z = ZoneInfo(tz)
    start = datetime(day.year, day.month, day.day, tzinfo=z)
    return start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC)


def _webhook_send(url: str, http: httpx.Client | None = None) -> Send:
    from adatta.api import discord

    client = http or httpx.Client(timeout=60)

    def send(p: Payload) -> None:
        discord._send(client, url, time.sleep, json=p)  # waits out Discord's rate limit

    return send


def main(argv: list[str] | None = None) -> int:
    from adatta.adapters.storage import LocalStore, make_store
    from adatta.api import views
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import harness
    from adatta.model.backtest import production_spec

    ap = argparse.ArgumentParser(prog="python -m adatta.api.bets_post")
    ap.add_argument("kind", choices=["settled", "daily"])
    ap.add_argument("--dry-run", type=Path, help="write the posts to this folder, post nothing")
    a = ap.parse_args(argv)
    settings = get_settings()
    tz = settings.dashboard_tz or "UTC"
    if not settings.bets_webhook_url and a.dry_run is None:
        print("bets: BETS_WEBHOOK_URL is not set; nothing posted", file=sys.stderr)
        return 0
    store = make_store(settings)
    cfg = harness.load_config()
    ctx = views.Context(bundles=cfg.bundles, model_name=production_spec(cfg).model_name,
                        max_goals=cfg.max_goals, store=store)  # fmt: skip
    now = datetime.now(UTC)
    out: list[Payload] = []
    send: Send = out.append if a.dry_run is not None else _webhook_send(settings.bets_webhook_url)
    with get_session() as s:
        if a.kind == "settled":
            got = views.bets(s, ctx, now, start=now - LOOKBACK, end=now)
            s.rollback()
            ledger: RawStore = store
            if a.dry_run is not None:  # a dry run reads the ledger, never writes it
                ledger = LocalStore(a.dry_run / "ledger")
                ledger.put(POSTED, json.dumps({"keys": _posted(store)}).encode())
            counts = settled(got.bets, ledger, now, tz, send)
        else:
            day = now.astimezone(ZoneInfo(tz)).date() - timedelta(days=1)
            lo, hi = day_range(day, tz)
            every = views.bets(s, ctx, now)
            s.rollback()
            yesterday = [b for b in every.bets if lo <= b.kickoff < hi]
            send(daily(yesterday, every.bets, day, every.forecasts_since, every.goals_caution))
            counts = {"yesterday": len(yesterday), "to_date": len(every.bets), "posts": 1}
    if a.dry_run is not None:
        a.dry_run.mkdir(parents=True, exist_ok=True)
        (a.dry_run / f"{a.kind}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"bets {a.kind}: " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + (" (dry run)" if a.dry_run is not None else ""))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
