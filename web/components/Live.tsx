import Link from "next/link";
import { GROUPS, GroupCells } from "@/components/MarketGroup";
import { ProbCell, TwoWayCell } from "@/components/Prob";
import { liveClock, mktOf, pct, positiveGaps, timeLocal } from "@/lib/format";
import type { LiveList, LiveMatch } from "@/lib/types";
import { CompLabel } from "@/components/CompLabel";
import { MultiSelect } from "@/components/MultiSelect";

export const LIVE_REFRESH_MS = 60_000; // the API asks the provider at most once a minute anyway

export type LiveOrder = "kickoff" | "played";

/** Minutes played so far, for ordering: the clock plus stoppage; a break counts as its minute. */
export const minutesPlayed = (m: LiveMatch) => {
  const at: Record<string, number> = { HT: 45, BT: 90, P: 120 };
  return (m.elapsed ?? at[m.status] ?? 0) + (m.extra ?? 0);
};

export const score = (m: LiveMatch) =>
  m.home_goals == null || m.away_goals == null ? "–" : `${m.home_goals}–${m.away_goals}`;

/** The in-play "above the market" filter (owner, 2026-12-26): off shows every match; on keeps
 * matches with a chosen selection (none chosen: any) above the market at kickoff by a gap, in
 * percentage points, within min and max (blank: any). Display only (principle 1). */
export type LiveGapFilter = { on: boolean; sels: string[]; min: string; max: string };
export const NO_GAP_FILTER: LiveGapFilter = { on: false, sels: [], min: "", max: "" };

/** The main markets' selections, as the bets page names them. */
export const LIVE_SELECTIONS: [string, string, string][] = [
  ["home", "Home", "1X2"], ["draw", "Draw", "1X2"], ["away", "Away", "1X2"],
  ["over", "Over 2.5", "Goals 2.5"], ["under", "Under 2.5", "Goals 2.5"],
  ["yes", "BTTS Yes", "Both teams score"], ["no", "BTTS No", "Both teams score"],
];

/** Every selection a row shows for `group` with its gap (ours minus the market at kickoff,
 * margin removed), above the market or not: keyed by LIVE_SELECTIONS on Main, else the
 * group's own selections under "". */
export function liveGaps(m: LiveMatch, group: string): [string, number][] {
  const f = m.forecast, k = m.market;
  if (!f) return [];
  if (group !== "main") return (f.extra ?? []).flatMap((s) => (s.mkt ? [["", s.prob.p - s.mkt.p] as [string, number]] : []));
  if (!k) return [];
  const out: [string, number][] = [["home", f.home.p - k.home], ["draw", f.draw.p - k.draw], ["away", f.away.p - k.away]];
  if (f.over25 && k.over25 != null) out.push(["over", f.over25.p - k.over25], ["under", k.over25 - f.over25.p]);
  if (f.btts && k.btts != null) out.push(["yes", f.btts.p - k.btts], ["no", k.btts - f.btts.p]);
  return out;
}

const num = (x: string) => { const v = parseFloat(x); return Number.isFinite(v) ? v : null; };

/** Whether a match passes the filter. */
export function passes(m: LiveMatch, group: string, f: LiveGapFilter): boolean {
  if (!f.on) return true;
  const lo = num(f.min), hi = num(f.max);
  const sels = group === "main" ? f.sels : [];
  return liveGaps(m, group).some(([key, d]) => d > 0 && (!sels.length || sels.includes(key))
    && (lo == null || 100 * d >= lo) && (hi == null || 100 * d <= hi));
}

/** "In play" at the top of the fixture browser: live score beside the pre-match projection
 * and its fair odds, both labelled pre-match: neither is updated in play. Only matches with
 * a pre-match projection are listed; the others are counted (owner, 2026-12-22). */
export function InPlay({ live, group = "main", order = "kickoff", onOrder, filter = NO_GAP_FILTER, onFilter }: {
  live: LiveList; group?: string; order?: LiveOrder; onOrder?: (o: LiveOrder) => void;
  filter?: LiveGapFilter; onFilter?: (f: LiveGapFilter) => void;
}) {
  const projected = live.matches.filter((m) => m.forecast);
  const without = live.matches.length - projected.length;
  if (projected.length === 0 && !live.note) return null;
  const shown = projected.filter((m) => passes(m, group, filter));
  const hidden = projected.length - shown.length;
  const byKickoff = (a: LiveMatch, b: LiveMatch) => a.kickoff.localeCompare(b.kickoff) || a.match_id - b.match_id;
  const matches = [...shown].sort(order === "played"
    ? (a, b) => minutesPlayed(b) - minutesPlayed(a) || byKickoff(a, b) : byKickoff);
  return (
    <section className="panel comp in-play">
      <div className="comp-head">
        <h2><span className="live-dot" aria-hidden /> In play</h2>
        <span className="dim small">
          Pre-match projection and fair odds, not updated in play; ▲ marks each selection above the market at kickoff, and mkt @ is its average bookmaker odds then.
          {live.fetched_at && <> Scores as of <span className="num">{timeLocal(live.fetched_at)}</span>.</>}
          {without > 0 && <> <span className="num">{without}</span> more in play without a pre-match projection, not listed.</>}
        </span>
        {live.note && <span className="live-note">{live.note}</span>}
        {filter.on && hidden > 0 && <span className="dim small"><span className="num">{hidden}</span> more in play not matching the filter, not listed.</span>}
        {onOrder && shown.length > 1 && (
          <span className="seg seg-inline" role="group" aria-label="Order of the matches in play">
            <button type="button" aria-pressed={order === "kickoff"} onClick={() => onOrder("kickoff")}>By start time</button>
            <button type="button" aria-pressed={order === "played"} onClick={() => onOrder("played")}
                    title="Most of the match played first">By time played</button>
          </span>
        )}
      </div>
      {onFilter && projected.length > 0 && <GapFilter group={group} filter={filter} onFilter={onFilter} />}
      {shown.length > 0 && (
        <div className="fx-head fx-wide">
          <span>Minute</span><span>Match</span>
          {group === "main" ? <><span className="c">Home</span><span className="c">Draw</span>
            <span className="c">Away</span><span className="c">Goals 2.5</span><span className="c">BTTS</span></>
            : <span className="group-head">{GROUPS.find(([k]) => k === group)?.[1]}</span>}
          <span>Projection</span>
        </div>
      )}
      {matches.map((m) => (
        <Link key={m.match_id} href={`/match/${m.match_id}`} className="fx-row fx-wide">
          <span className="num live-clock">{liveClock(m.status, m.elapsed, m.extra)}</span>
          <span className="teams">
            {m.home} <span className="num live-score">{score(m)}</span> {m.away}
            <span className="dim played-comp"><CompLabel country={m.country} name={m.competition} tier={m.competition_tier} /></span>
            {m.market && <MarketAtKickoff m={m} />}
          </span>
          {m.forecast && group !== "main" ? (
            <>
              <GroupCells group={group} sels={m.forecast.extra ?? []} />
              <span className="dim small" title={`published ${timeLocal(m.forecast.generated_at)}`}>pre-match · {m.forecast.milestone}</span>
            </>
          ) : m.forecast ? (
            <>
              <Outcome m={m} />
              <TwoWayCell prob={m.forecast.over25} market={m.market} kind="ou" />
              <TwoWayCell prob={m.forecast.btts} market={m.market} kind="btts" />
              <span className="dim small" title={`published ${timeLocal(m.forecast.generated_at)}`}>pre-match · {m.forecast.milestone}</span>
            </>
          ) : null}
        </Link>
      ))}
    </section>
  );
}

/** The filter row: above the market or every match; then which selections and the gap range. */
function GapFilter({ group, filter, onFilter }: { group: string; filter: LiveGapFilter; onFilter: (f: LiveGapFilter) => void }) {
  const set = (x: Partial<LiveGapFilter>) => onFilter({ ...filter, ...x });
  return (
    <div className="filters live-filters">
      <label>Above market
        <span className="seg seg-inline" role="group" aria-label="Matches with a selection above the market">
          <button type="button" aria-pressed={!filter.on} onClick={() => set({ on: false })}>All matches</button>
          <button type="button" aria-pressed={filter.on} onClick={() => set({ on: true })}
                  title="Only matches with a selection we rated above the market at kickoff">▲ Only</button>
        </span>
      </label>
      {filter.on && group === "main" && (
        <MultiSelect label="Selection" value={filter.sels} onChange={(sels) => set({ sels })}
          title="Nothing ticked: any selection"
          options={LIVE_SELECTIONS.map(([value, label, g]) => ({ value, label, group: g }))} />
      )}
      {filter.on && (
        <label title="Our probability minus the market's at kickoff (margin removed), in percentage points">Gap pts
          <span className="range">
            <input type="number" inputMode="decimal" min={0} step={0.5} placeholder="min" value={filter.min} onChange={(e) => set({ min: e.target.value })} />
            <input type="number" inputMode="decimal" min={0} step={0.5} placeholder="max" value={filter.max} onChange={(e) => set({ max: e.target.value })} />
          </span>
        </label>
      )}
      {filter.on && group !== "main" && <span className="filter-note">Any selection of this market group</span>}
    </div>
  );
}

/** The pre-match 1X2, every selection above the market at kickoff marked. */
function Outcome({ m }: { m: LiveMatch }) {
  const f = m.forecast!;
  const g = positiveGaps({ home: f.home.p, draw: f.draw.p, away: f.away.p }, m.market);
  return (
    <>
      <ProbCell prob={f.home} label="Home" compact odds gap={g.home} mkt={mktOf(m.market, "home")} />
      <ProbCell prob={f.draw} label="Draw" compact odds gap={g.draw} mkt={mktOf(m.market, "draw")} />
      <ProbCell prob={f.away} label="Away" compact odds gap={g.away} mkt={mktOf(m.market, "away")} />
    </>
  );
}

/** The bookmakers' last price before kickoff, margin removed (not a model input). */
function MarketAtKickoff({ m }: { m: LiveMatch }) {
  const k = m.market!;
  return (
    <span className="dim market-line" title={`Bookmakers' last price before kickoff, margin removed, averaged over ${k.bookmakers}: not a model input`}>
      <span className="nw">Market at kickoff <span className="num">{pct(k.home)}% · {pct(k.draw)}% · {pct(k.away)}%</span></span>
      {k.over25 !== null && <> · <span className="nw">over 2.5 <span className="num">{pct(k.over25)}%</span></span></>}
      {k.btts !== null && <> · <span className="nw">BTTS <span className="num">{pct(k.btts)}%</span></span></>}
    </span>
  );
}
