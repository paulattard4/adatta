import Link from "next/link";
import { GROUPS, GroupCells } from "@/components/MarketGroup";
import { ProbCell, TwoWayCell } from "@/components/Prob";
import { liveClock, mktOf, pct, positiveGaps, timeLocal, twoWaySide } from "@/lib/format";
import type { LiveList, LiveMatch } from "@/lib/types";
import { CompLabel } from "@/components/CompLabel";

export const LIVE_REFRESH_MS = 60_000; // the API asks the provider at most once a minute anyway

export type LiveOrder = "kickoff" | "played";

/** Minutes played so far, for ordering: the clock plus stoppage; a break counts as its minute. */
export const minutesPlayed = (m: LiveMatch) => {
  const at: Record<string, number> = { HT: 45, BT: 90, P: 120 };
  return (m.elapsed ?? at[m.status] ?? 0) + (m.extra ?? 0);
};

export const score = (m: LiveMatch) =>
  m.home_goals == null || m.away_goals == null ? "–" : `${m.home_goals}–${m.away_goals}`;

/** The biggest gap (ours minus the market at kickoff, margin removed) among the selections a
 * row shows for `group`: the main markets' 1X2, over/under 2.5 and BTTS, or the group's own
 * selections. null when none is above the market. Display only (principle 1). */
export function bestGap(m: LiveMatch, group: string): number | null {
  const f = m.forecast;
  if (!f) return null;
  const gaps: number[] = [];
  if (group === "main") {
    const g = positiveGaps({ home: f.home.p, draw: f.draw.p, away: f.away.p }, m.market);
    for (const x of Object.values(g)) if (x) gaps.push(x.diff);
    if (f.over25) { const s = twoWaySide("ou", f.over25, m.market); if (s.gap) gaps.push(s.gap.diff); }
    if (f.btts) { const s = twoWaySide("btts", f.btts, m.market); if (s.gap) gaps.push(s.gap.diff); }
  } else {
    for (const s of f.extra ?? []) if (s.mkt && s.prob.p - s.mkt.p > 0) gaps.push(s.prob.p - s.mkt.p);
  }
  return gaps.length ? Math.max(...gaps) : null;
}

/** "In play" at the top of the fixture browser: live score beside the pre-match projection
 * and its fair odds, both labelled pre-match: neither is updated in play. Only matches with
 * a pre-match projection are listed; the others are counted (owner, 2026-12-22). */
export function InPlay({ live, group = "main", order = "kickoff", onOrder, gapMin = null, onGapMin }: {
  live: LiveList; group?: string; order?: LiveOrder; onOrder?: (o: LiveOrder) => void;
  // above the market only (owner, 2026-12-26): null shows every match; 0 any ▲; else at least
  // that many percentage points
  gapMin?: number | null; onGapMin?: (g: number | null) => void;
}) {
  const projected = live.matches.filter((m) => m.forecast);
  const without = live.matches.length - projected.length;
  if (projected.length === 0 && !live.note) return null;
  const shown = gapMin == null ? projected
    : projected.filter((m) => { const g = bestGap(m, group); return g != null && g >= gapMin / 100; });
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
        {onGapMin && projected.length > 0 && (
          <span className="seg seg-inline" role="group" aria-label="Matches with a selection above the market">
            <button type="button" aria-pressed={gapMin == null} onClick={() => onGapMin(null)}>All</button>
            <button type="button" aria-pressed={gapMin != null} onClick={() => onGapMin(gapMin ?? 0)}
                    title="Only matches with a selection we rated above the market at kickoff">▲ Above market</button>
            {gapMin != null && (
              <label className="nw" title="Our probability minus the market's at kickoff (margin removed), in percentage points">
                {" "}min pts <input type="number" inputMode="decimal" min={0} step={0.5} className="gap-min"
                  value={gapMin || ""} placeholder="any"
                  onChange={(e) => { const v = parseFloat(e.target.value); onGapMin(Number.isFinite(v) && v > 0 ? v : 0); }} />
              </label>
            )}
          </span>
        )}
        {gapMin != null && hidden > 0 && <span className="dim small"><span className="num">{hidden}</span> more in play with no selection above the market{gapMin > 0 && <> by <span className="num">{gapMin}</span> pts</>}, not listed.</span>}
        {onOrder && shown.length > 1 && (
          <span className="seg seg-inline" role="group" aria-label="Order of the matches in play">
            <button type="button" aria-pressed={order === "kickoff"} onClick={() => onOrder("kickoff")}>By start time</button>
            <button type="button" aria-pressed={order === "played"} onClick={() => onOrder("played")}
                    title="Most of the match played first">By time played</button>
          </span>
        )}
      </div>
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
