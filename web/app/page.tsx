"use client";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { CapabilityBadge, FreshnessBadge, TrialBadge } from "@/components/Badges";
import { ConfidenceBadge } from "@/components/Confidence";
import { InPlay, LIVE_REFRESH_MS, LIVE_SELECTIONS, NO_GAP_FILTER, type LiveGapFilter, type LiveOrder } from "@/components/Live";
import { GROUP_KEYS, GROUPS, GroupCells, MarketSwitch } from "@/components/MarketGroup";
import { ProbCell, TwoWayCell } from "@/components/Prob";
import { useJson } from "@/lib/fetch";
import { countryName, kickoffLocal, localDay, mktOf, pct, positiveGaps, tierLabel } from "@/lib/format";
import { CompLabel } from "@/components/CompLabel";
import type { CompetitionGroup, FixtureList, FixtureRow as Fixture, LiveList, TournamentList } from "@/lib/types";

type Order = "competition" | "kickoff";

/** Forecast fixtures first, then those without a projection, each by kickoff (owner,
 * 2026-12-22). */
const unforecastLast = (a: Fixture, b: Fixture) =>
  Number(a.headline === null) - Number(b.headline === null)
  || a.kickoff.localeCompare(b.kickoff) || a.match_id - b.match_id;

/** Competitions with any forecast fixture first, in the API's order; the rest after them. */
const forecastFirst = (gs: CompetitionGroup[]) => {
  const has = (g: CompetitionGroup) => g.fixtures.some((f) => f.headline !== null);
  return [...gs.filter(has), ...gs.filter((g) => !has(g))];
};

/** Fixture and competition browser (§16.2): grouped by competition, not a flat calendar. */
export default function Browser() {
  const today = useMemo(() => new Date(), []);
  // default: today (owner, 2026-12-20); the date pickers widen it
  const [from, setFrom] = useState(localDay(today));
  const [to, setTo] = useState(localDay(today));
  // grouped by competition, or one list by kickoff (owner, 2026-12-20); in play by kickoff or
  // by time played; both kept in the page address
  const [order, setOrder] = useState<Order>("competition");
  const [liveOrder, setLiveOrder] = useState<LiveOrder>("kickoff");
  const [liveGap, setLiveGap] = useState<LiveGapFilter>(NO_GAP_FILTER);
  const [comp, setComp] = useState("");
  const [level, setLevel] = useState("");
  // D81 Part 2: the market switcher, kept in the page address
  const [group, setGroup] = useState("main");
  useEffect(() => {
    const sp = new URLSearchParams(window.location.search);
    const g = sp.get("markets");
    if (g && GROUP_KEYS.includes(g)) setGroup(g);
    // D90: the Discord posts open one day and one competition by address
    const day = /^\d{4}-\d{2}-\d{2}$/;
    const f = sp.get("from"), t = sp.get("to"), c = sp.get("competition");
    if (f && day.test(f)) setFrom(f);
    if (t && day.test(t)) setTo(t);
    if (c && /^\d+$/.test(c)) setComp(c);
    if (sp.get("order") === "kickoff") setOrder("kickoff");
    if (sp.get("live_order") === "played") setLiveOrder("played");
    if (sp.has("live_gap")) {
      const keys = LIVE_SELECTIONS.map(([k]) => k);
      const n = (k: string) => { const v = sp.get(k) ?? ""; return /^\d+(\.\d+)?$/.test(v) ? v : ""; };
      setLiveGap({ on: true, sels: (sp.get("live_sel") ?? "").split(",").filter((x) => keys.includes(x)),
                   min: n("live_min"), max: n("live_max") });
    }
  }, []);
  const keep = (k: string, v: string | null) => {
    const q = new URLSearchParams(window.location.search);
    if (v) q.set(k, v); else q.delete(k);
    const qs = q.toString();
    window.history.replaceState(null, "", qs ? `?${qs}` : window.location.pathname);
  };
  const pickOrder = (o: Order) => { setOrder(o); keep("order", o === "kickoff" ? o : null); };
  const pickLiveOrder = (o: LiveOrder) => { setLiveOrder(o); keep("live_order", o === "played" ? o : null); };
  const pickLiveGap = (g: LiveGapFilter) => {
    setLiveGap(g);
    keep("live_gap", g.on ? "1" : null);
    keep("live_sel", g.on && g.sels.length ? g.sels.join(",") : null);
    keep("live_min", g.on && g.min ? g.min : null);
    keep("live_max", g.on && g.max ? g.max : null);
  };
  const pickGroup = (g: string) => {
    setGroup(g);
    const q = new URLSearchParams(window.location.search);
    if (g === "main") q.delete("markets"); else q.set("markets", g);
    const qs = q.toString();
    window.history.replaceState(null, "", qs ? `?${qs}` : window.location.pathname);
  };
  const all = useJson<FixtureList>("/api/fixtures");
  const q = new URLSearchParams();
  const start = new Date(`${from}T00:00:00`);
  q.set("start", (start < today ? today : start).toISOString());
  q.set("end", new Date(`${to}T23:59:59`).toISOString());
  if (comp) q.set("competition_id", comp);
  if (level) q.set("team_level", level);
  if (group !== "main") q.set("markets", group);
  const { data, error, loading } = useJson<FixtureList>(`/api/fixtures?${q}`);
  const live = useJson<LiveList>(group === "main" ? "/api/live" : `/api/live?markets=${group}`, LIVE_REFRESH_MS);
  const tours = useJson<TournamentList>("/api/tournaments");
  const comps = all.data?.competitions ?? [];
  const levels = [...new Set(comps.flatMap((c) => c.fixtures.map((f) => f.team_level)))];

  return (
    <div className="browser">
      <div className="filters panel">
        <label>Competition
          <select value={comp} onChange={(e) => setComp(e.target.value)}>
            <option value="">All</option>
            {comps.map((c) => <option key={c.competition_id} value={c.competition_id}>{countryName(c.country)} · {c.name} ({tierLabel(c.tier)})</option>)}
          </select>
        </label>
        <label>From <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></label>
        <label>To <input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></label>
        <label>Team level
          <select value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="">All</option>
            {levels.map((l) => <option key={l} value={l}>{l}</option>)}
          </select>
        </label>
        <label>Markets <MarketSwitch value={group} onChange={pickGroup} /></label>
        <label>Order
          <span className="seg seg-inline" role="group" aria-label="Order of the fixtures">
            <button type="button" aria-pressed={order === "competition"} onClick={() => pickOrder("competition")}>By competition</button>
            <button type="button" aria-pressed={order === "kickoff"} onClick={() => pickOrder("kickoff")}>By start time</button>
          </span>
        </label>
      </div>
      {live.data && <InPlay live={live.data} group={group} order={liveOrder} onOrder={pickLiveOrder}
                                   filter={liveGap} onFilter={pickLiveGap} />}
      {tours.data && tours.data.tournaments.length > 0 && (
        <div className="panel">
          Tournaments: {tours.data.tournaments.map((x, i) => (
            <span key={x.edition}>{i > 0 && " · "}<Link href={`/tournament/${x.edition}`}>{x.name}</Link></span>
          ))}
        </div>
      )}
      {error && <div className="panel error">Could not load fixtures: {error}. Is the API running on 127.0.0.1:8000?</div>}
      {loading && !data && <div className="panel dim">Loading fixtures…</div>}
      {data && data.competitions.length === 0 && <div className="panel dim">No fixtures in this range{comp || level ? " for these filters" : ""}. Widen the dates to see more.</div>}
      {order === "kickoff" && data && data.competitions.length > 0 && (
        <section className="panel comp">
          <div className="comp-head"><h2>All competitions <span className="dim">by start time</span></h2></div>
          <FixtureHead group={group} />
          {data.competitions
            .flatMap((g) => g.fixtures.map((f) => ({ f, g })))
            .sort((a, b) => unforecastLast(a.f, b.f))
            .map(({ f, g }) => <FixtureRow key={f.match_id} f={f} group={group} comp={g} />)}
        </section>
      )}
      {order === "competition" && data && forecastFirst(data.competitions).map((g) => (
        <section key={g.competition_id} className="panel comp" data-competition={g.competition_id}>
          <div className="comp-head">
            <h2>{g.name} <span className="dim">{countryName(g.country)}</span> <span className="tier">{tierLabel(g.tier)}</span></h2>
            {/* tagged by its forecasts: a league with none yet says why in each row */}
            {g.fixtures.some((f) => f.headline && f.confidence.some((c) => c.key === "model" && c.value.startsWith("baseline"))) &&
              <span className="tag" style={{ ["--c" as string]: "var(--limited)" }}
                title="Phase 1a, results-only Dixon-Coles: point forecasts, no interval. The Model dot says why this league is served by it.">baseline model</span>}
            {g.fixtures[0]?.trial && <><TrialBadge note={g.fixtures[0].trial} /><span className="dim small">{g.fixtures[0].trial}</span></>}
            <FreshnessBadge f={g.freshness} />
            <CapabilityBadge caps={g.capabilities} />
          </div>
          <FixtureHead group={group} />
          {[...g.fixtures].sort(unforecastLast).map((f) => <FixtureRow key={f.match_id} f={f} group={group} />)}
        </section>
      ))}
      <ul className="note note-list">
        <li>Probabilities are posterior means with 90% credible intervals (small numbers, and the band in each bar).
          Leagues tagged baseline model show point forecasts, without an interval.</li>
        <li>Competitions tagged Trial show a model that has not passed its test: no ▲ is marked, and they are in no bet, edge or record.</li>
        <li>The @ figure is the fair decimal price 1/p, with no margin; hover for its interval. Kickoffs in your local time.</li>
        <li>Each dot is one named confidence component; hover for its value.</li>
        <li>Market is the bookmakers&apos; latest price with the margin removed: it is not a model input.
          mkt @ is the bookmakers&apos; average decimal odds for that selection, margin included; hover for the best price.</li>
        <li>▲ marks every selection we rate above the market (ours minus the market, in percentage points); in 1X2 that can be two.
          Goals 2.5 and BTTS show the selection above the market; without a market price they show Over 2.5 and BTTS Yes.</li>
        <li>In Correct score, Top gap is the score we rate furthest above the market, out of every score to 5–5;
          it can be one of the three likeliest, and is missing when none is above the market or none is priced yet.</li>
        <li>It is a comparison, not a betting signal: whether a gap is an edge is the edge test&apos;s question, and it has not passed (the Edge page).</li>
      </ul>
    </div>
  );
}

/** One fixture row; `comp` names its competition when the list is not grouped by one. */
function FixtureRow({ f, group, comp }: { f: Fixture; group: string; comp?: CompetitionGroup }) {
  return (
    <Link href={`/match/${f.match_id}`} className="fx-row fx-wide">
      <span className="num kickoff">{kickoffLocal(f.kickoff)}</span>
      <span className="teams">{f.home} <span className="dim">v</span> {f.away}
        {comp && <span className="dim played-comp"><CompLabel country={comp.country} name={comp.name} tier={comp.tier} /></span>}
        {f.overridden && <span className="tag fx-override" style={{ ["--c" as string]: "var(--limited)" }}
          title="An override is in force: the forecast shown is still the model's; the match page shows both (D95)">overridden</span>}
        {f.market && <span className="dim market-line" title={`Bookmakers' latest prices, margin removed, averaged over ${f.market.bookmakers}: not a model input`}>
          <span className="nw">Market <span className="num">{pct(f.market.home)}% · {pct(f.market.draw)}% · {pct(f.market.away)}%</span></span>
          {f.market.over25 !== null && <> · <span className="nw">over 2.5 <span className="num">{pct(f.market.over25)}%</span></span></>}
          {f.market.btts !== null && <> · <span className="nw">BTTS <span className="num">{pct(f.market.btts)}%</span></span></>}</span>}
      </span>
      {f.headline && group !== "main" ? (
        <GroupCells group={group} sels={f.headline.extra ?? []} pick={f.headline.pick} noGap={!!f.trial} />
      ) : f.headline ? (() => {
        const h = f.headline;
        // D111: no gap is marked on a trial forecast
        const g = f.trial ? {} : positiveGaps({ home: h.home.p, draw: h.draw.p, away: h.away.p }, f.market);
        return (
          <>
            <ProbCell prob={h.home} label="Home" compact odds gap={g.home} mkt={mktOf(f.market, "home")} />
            <ProbCell prob={h.draw} label="Draw" compact odds gap={g.draw} mkt={mktOf(f.market, "draw")} />
            <ProbCell prob={h.away} label="Away" compact odds gap={g.away} mkt={mktOf(f.market, "away")} />
            <TwoWayCell prob={h.over25} market={f.market} kind="ou" noGap={!!f.trial} />
            <TwoWayCell prob={h.btts} market={f.market} kind="btts" noGap={!!f.trial} />
          </>
        );
      })() : (
        <span className="no-proj dim">{f.no_projection_reason}</span>
      )}
      {/* the confidence components describe a forecast: none without one */}
      {f.headline ? <ConfidenceBadge components={f.confidence} /> : <span />}
    </Link>
  );
}

/** The column heads above fixture rows. */
function FixtureHead({ group }: { group: string }) {
  return (
    <div className="fx-head fx-wide">
      <span>Kickoff</span><span>Match</span>
      {group === "main" ? <><span className="c">Home</span><span className="c">Draw</span>
        <span className="c">Away</span><span className="c">Goals 2.5</span><span className="c">BTTS</span></>
        : <span className="group-head">{GROUPS.find(([k]) => k === group)?.[1]}</span>}
      <span>Confidence</span>
    </div>
  );
}
