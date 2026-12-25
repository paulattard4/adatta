"use client";
import { useParams } from "next/navigation";
import { CapabilityBadge, FreshnessBadge, TrialBadge } from "@/components/Badges";
import { ConfidencePanel } from "@/components/Confidence";
import { Heatmap } from "@/components/Heatmap";
import { LIVE_REFRESH_MS, score } from "@/components/Live";
import { MatchNav } from "@/components/MatchNav";
import { OverrideDrawer } from "@/components/Overrides";
import { GoingThrough } from "@/components/GoingThrough";
import { ProbCell, STATUS } from "@/components/Prob";
import { SquadPanel } from "@/components/Squad";
import { Waterfall } from "@/components/Waterfall";
import { useJson, useNow } from "@/lib/fetch";
import Link from "next/link";
import { useEffect, useState } from "react";

/** A side's name, linked to its team profile (D89; the page says when a team has none). */
function TeamName({ id, name }: { id?: number | null; name: string }) {
  return id ? <Link href={`/teams/${id}`} className="team team-link">{name}</Link> : <span className="team">{name}</span>;
}
import { cameIn, countdown, dateLocal, fairOdds, HALF_MARKETS, interval, kickoffLocal, lineLabel, liveClock, MAIN_MARKETS, MARKET_LABEL, oddsInterval, pct } from "@/lib/format";
import type { EdgeStrip, LiveList, MatchView, Milestone, Result, Selection } from "@/lib/types";
import { CompLabel } from "@/components/CompLabel";

const SEL_LABEL: Record<string, string> = { home: "Home", draw: "Draw", away: "Away", over: "Over", under: "Under", yes: "Yes", no: "No" };

function MarketBox({ k, sels, odds, result }: { k: string; sels: Selection[]; odds: boolean; result: Result | null }) {
  return (
    <div key={k} className={sels.length > 2 ? "market wide" : "market"}>
      <div className="market-name">{MARKET_LABEL[sels[0].market] ?? sels[0].market}
        {sels[0].line != null && <span className="num">{lineLabel(sels[0].market, sels[0].line)}</span>}</div>
      <div className="market-sels">
        {sels.map((s) => <ProbCell key={s.selection} prob={s.prob} label={SEL_LABEL[s.selection] ?? s.selection} odds={odds}
                                cameIn={result !== null && cameIn(s, result.home_goals, result.away_goals)} status={s.status} />)}
      </div>
    </div>
  );
}

/** The 90-minute markets: `main` the five every fixture has, otherwise D81's derived markets
 * (correct score as its six likeliest scores: the heatmap below has them all). */
function Markets({ m, odds, result, main = true }: { m: Milestone; odds: boolean; result: Result | null; main?: boolean }) {
  const groups = new Map<string, Selection[]>();
  for (const s of m.selections) {
    if (HALF_MARKETS.includes(s.market)) continue; // the Half time panel
    const k = s.line == null ? s.market : `${s.market} ${s.line}`;
    if (MAIN_MARKETS.includes(k) !== main) continue;
    groups.set(k, [...(groups.get(k) ?? []), s]);
  }
  const score = groups.get("SCORE");
  if (score) groups.set("SCORE", [...score].filter((s) => s.selection !== "other").sort((a, b) => b.prob.p - a.prob.p).slice(0, 6));
  const order = main ? MAIN_MARKETS : ["DC", "DNB", "AH -0.5", "AH 0.5", "AH -1.5", "AH 1.5", "AH 2.5", "EH 1",
    "OU 0.5", "OU 4.5", "TTH 0.5", "TTH 1.5", "TTH 2.5", "TTA 0.5", "TTA 1.5", "TTA 2.5", "CLEANH", "CLEANA", "SCORE"];
  const rank = (k: string) => (order.indexOf(k) < 0 ? 99 : order.indexOf(k));
  if (groups.size === 0) return null;
  return (
    <div className="markets">
      {[...groups.entries()].sort((a, b) => rank(a[0]) - rank(b[0])).map(([k, sels]) => (
        <MarketBox key={k} k={k} sels={sels} odds={odds} result={result} />
      ))}
    </div>
  );
}

const RES = [["1", "Home"], ["X", "Draw"], ["2", "Away"]];

/** P3b-2: half-time 1X2, the HT/FT grid (rows half time, columns full time) and half-time
 *  O/U 1.5 of the latest milestone, posterior mean and 90% interval. */
function HalfTime({ m, odds }: { m: Milestone; odds: boolean }) {
  const get = (market: string, sel: string) => m.selections.find((s) => s.market === market && s.selection === sel);
  const ht = RES.map(([c, l]) => [get("HT1X2", c), l] as const);
  const ou = ["over", "under"].map((c) => [get("HTOU", c), SEL_LABEL[c]] as const);
  return (
    <div className="markets">
      <div className="market wide">
        <div className="market-name">{MARKET_LABEL.HT1X2}</div>
        <div className="market-sels">{ht.map(([s, l]) => s && <ProbCell key={l} prob={s.prob} label={l} odds={odds} status={s.status} />)}</div>
      </div>
      <div className="market">
        <div className="market-name">{MARKET_LABEL.HTOU}<span className="num"> 1.5</span></div>
        <div className="market-sels">{ou.map(([s, l]) => s && <ProbCell key={l} prob={s.prob} label={l} odds={odds} status={s.status} />)}</div>
      </div>
      <div className="market wide">
        <div className="market-name">{MARKET_LABEL.HTFT} <span className="dim">· rows half time, columns full time</span></div>
        <table className="history htft">
          <thead><tr><th></th>{RES.map(([c, l]) => <th key={c} className="r">FT {l}</th>)}</tr></thead>
          <tbody>
            {RES.map(([a, la]) => (
              <tr key={a}>
                <td>HT {la}</td>
                {RES.map(([b]) => {
                  const s = get("HTFT", `${a}/${b}`);
                  return <td key={b} className="num r" title={s && odds ? `fair odds ${fairOdds(s.prob.p)} (${oddsInterval(s.prob.lo, s.prob.hi)})` : undefined}>
                    {s ? <>{pct(s.prob.p)} <span className="dim">{interval(s.prob.lo, s.prob.hi)}</span></> : "–"}
                  </td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function History({ ms, odds }: { ms: Milestone[]; odds: boolean }) {
  const p = (m: Milestone, sel: string) => m.selections.find((s) => s.market === "1X2" && s.selection === sel)!.prob;
  return (
    <table className="history">
      <thead><tr><th>Milestone</th><th>Written</th><th>Refit</th><th className="r">Home</th><th className="r">Draw</th><th className="r">Away</th></tr></thead>
      <tbody>
        {ms.map((m) => (
          <tr key={m.milestone}>
            <td>{m.milestone}</td>
            <td className="num">{kickoffLocal(m.generated_at)}</td>
            <td className="num">{m.refit_as_of ? `${dateLocal(m.refit_as_of)} · run ${m.model_run_id}` : "—"}{m.model && <span className="dim"> · {m.model}</span>}</td>
            {["home", "draw", "away"].map((s) => (
              <td key={s} className="num r" title={odds ? `fair odds ${fairOdds(p(m, s).p)} (${oddsInterval(p(m, s).lo, p(m, s).hi)})` : undefined}>
                {pct(p(m, s).p)} <span className="dim">{interval(p(m, s).lo, p(m, s).hi)}</span>
                {odds && <span className="hist-odds"><span className="prob-odds-at">@</span>{fairOdds(p(m, s).p)}</span>}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const EDGE_SEL: Record<string, string> = {
  home: "Home", draw: "Draw", away: "Away", over: "Over 2.5", under: "Under 2.5", yes: "BTTS Yes", no: "BTTS No",
};
const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(100 * v).toFixed(1)}%`;

/** §16.3's collapsed edge strip (D80): every selection of the last forecast before kickoff
 * against the bookmakers' consensus at that forecast (EV, probability edge) and, once the
 * match has kicked off, its close (CLV). A comparison until the edge test passes. */
function EdgePanel({ e }: { e: EdgeStrip }) {
  const closed = e.rows.some((r) => r.clv !== null);
  return (
    <details className="panel edge-strip">
      <summary>
        <h3>Edge <span className="dim">· the {e.milestone} forecast against the bookmakers&apos; consensus when it was published{closed && ", and the close"}; a comparison, not a betting signal</span></h3>
      </summary>
      <div className="table-wrap">
        <table className="scores edge-strip-table">
          <thead>
            <tr>
              <th>Selection</th>
              <th title="Our probability · the consensus's, margin removed">Ours · market</th>
              <th title="The bookmakers' average odds as quoted then (never de-margined)">Odds</th>
              <th title="Expected value at those odds: ours × odds − 1">EV</th>
              <th title="Ours minus the market's probability, in points">Edge</th>
              {closed && <th title="The closing consensus, margin removed">Close</th>}
              {closed && <th title="Closing-line value: those odds × the closing probability − 1">CLV</th>}
            </tr>
          </thead>
          <tbody>
            {e.rows.map((r) => (
              <tr key={`${r.market}-${r.selection}`}>
                <td className={r.won ? "won-cell" : ""}>{EDGE_SEL[r.selection] ?? r.selection}{r.won && " ✓"}
                  {r.status && STATUS[r.status] && <sup className={`prob-status ${r.status}`} title={STATUS[r.status].text}>{STATUS[r.status].tag}</sup>}</td>
                <td className="num">{pct(r.ours)}% · {pct(r.market_p)}%</td>
                <td className="num" title={`${r.books} bookmaker${r.books === 1 ? "" : "s"}`}>{r.odds.toFixed(2)}</td>
                <td className={`num ${r.ev > 0 ? "better" : ""}`}>{signed(r.ev)}</td>
                <td className="num">{r.edge >= 0 ? "+" : "−"}{Math.abs(100 * r.edge).toFixed(1)}</td>
                {closed && <td className="num">{r.close_p === null ? "—" : `${pct(r.close_p)}%`}</td>}
                {closed && <td className={`num ${r.clv === null ? "" : r.clv > 0 ? "better" : "worse"}`}>{r.clv === null ? "—" : signed(r.clv)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="dim small">
        Whether any of this is an edge is the edge test&apos;s job (the Edge page): until it passes, no selection is flagged.
      </p>
    </details>
  );
}

/** Match projection dashboard (§16.3), in the spec's order. */
export default function MatchPage() {
  const { id } = useParams<{ id: string }>();
  const { data: v, error } = useJson<MatchView>(`/api/matches/${id}`);
  const now = useNow();
  const started = v ? new Date(v.header.kickoff).getTime() <= now : false;
  const live = useJson<LiveList>(started ? "/api/live" : null, LIVE_REFRESH_MS);
  const inPlay = live.data?.matches.find((m) => String(m.match_id) === id) ?? null;
  const [ovOpen, setOvOpen] = useState(false);
  useEffect(() => { if (window.location.hash === "#overrides") setOvOpen(true); }, []);
  if (error) return <div className="panel error">Could not load match {id}: {error}. <Link href="/" className="team-link">Fixtures</Link> · <Link href="/played" className="team-link">Played</Link></div>;
  if (!v) return <div className="panel dim">Loading match…</div>;
  const h = v.header;
  const last = v.milestones.at(-1);
  const w = h.weather;
  return (
    <div className="match">
      <MatchNav id={h.match_id} competitionId={h.competition_id} kickoff={h.kickoff}
                title={`${kickoffLocal(h.kickoff)} · ${h.home} v ${h.away}`} />

      <section className="panel strip">
        <div className="strip-teams">
          <TeamName id={h.home_id} name={h.home} /><span className="dim">v</span><TeamName id={h.away_id} name={h.away} />
        </div>
        <div className="strip-meta">
          <span><CompLabel country={h.country} name={h.competition} tier={h.competition_tier} />{h.round && <span className="dim"> · {h.round}</span>}</span>
          <span className="num">{kickoffLocal(h.kickoff)}</span>
          {h.result ? (
            <span className="num final-score" title="90-minute score">FT {h.result.home_goals}–{h.result.away_goals}</span>
          ) : inPlay ? (
            <span className="live-state"><span className="live-dot" aria-hidden />
              <span className="num live-clock">{liveClock(inPlay.status, inPlay.elapsed, inPlay.extra)}</span>
              <span className="num live-score">{score(inPlay)}</span></span>
          ) : <span className="num countdown">{countdown(h.kickoff, now)}</span>}
          <span>{h.venue ?? <span className="dim">venue not listed</span>}</span>
          <span>{w ? (
            <span title={`Open-Meteo forecast issued ${kickoffLocal(w.observed_at)}, ${w.lead_hours.toFixed(0)} h before kickoff`}>
              <span className="num">{w.temperature_c?.toFixed(0) ?? "–"}°C · {w.precipitation_mm?.toFixed(1) ?? "–"} mm · {w.wind_speed_kmh?.toFixed(0) ?? "–"} km/h</span>
            </span>) : <span className="dim">no weather forecast yet</span>}</span>
          <span>Referee: {h.referee ?? <span className="dim">not announced</span>}</span>
          <CapabilityBadge caps={h.capabilities} />
          {/* the refit's age and the model's confidence describe a forecast: none without one */}
          {last && <FreshnessBadge f={v.freshness} />}
          {v.trial && <span><TrialBadge note={v.trial} /> <span className="dim">{v.trial}</span></span>}
        </div>
        {v.tie && (
          <div className="strip-meta tie-strip">
            <span><strong>{v.tie.leg}</strong>{v.tie.rule && <span className="dim"> · {v.tie.rule}</span>}</span>
            <span>{v.tie.state_text}</span>
            <Link href={`/knockouts?competition=${v.tie.competition_id}&season=${v.tie.season}&round=${encodeURIComponent(v.tie.round)}#tie-${v.tie.key}`} className="team-link">Tie card</Link>
          </div>
        )}
        {/* no button where overrides are not built: the "Not available yet" list says why */}
        {!v.unavailable.some((u) => u.panel === "Override") && <button className="override" aria-expanded={ovOpen} aria-controls="overrides" onClick={() => setOvOpen((o) => !o)}
          title="Change one thing about this match and see the forecast with and without it (D95)">{ovOpen ? "Close overrides" : "Override…"}</button>}
      </section>

      {ovOpen && <OverrideDrawer matchId={h.match_id} />}

      {v.market && last && !h.result && (
        <section className="panel">
          <h3>Market <span className="dim">· bookmakers&apos; latest prices, margin removed, averaged over {v.market.bookmakers}; for information only, not a model input and not an edge signal</span></h3>
          <div className="market-cmp">
            {([["Home", "home"], ["Draw", "draw"], ["Away", "away"]] as const).map(([label, k]) => {
              const ours = last.selections.find((x) => x.market === "1X2" && x.selection === k);
              return (
                <span key={k}>{label}: market <span className="num">{pct(v.market![k])}%</span>
                  {ours && <> · ours <span className="num">{pct(ours.prob.p)}%</span></>}</span>
              );
            })}
            {([["Over 2.5", "OU", 2.5, "over", v.market.over25], ["Both teams score", "BTTS", null, "yes", v.market.btts]] as const).map(([label, market, line, sel, mk]) => {
              if (mk === null) return null;
              const ours = last.selections.find((x) => x.market === market && x.line === line && x.selection === sel);
              return (
                <span key={label}>{label}: market <span className="num">{pct(mk)}%</span>
                  {ours && <> · ours <span className="num">{pct(ours.prob.p)}%</span></>}</span>
              );
            })}
          </div>
        </section>
      )}

      {v.edge && <EdgePanel e={v.edge} />}

      {last && (
        <section className="panel">
          <h3>Confidence</h3>
          <ConfidencePanel components={v.confidence} />
        </section>
      )}

      {last ? (
        <section className="panel">
          <h3>Markets <span className="dim">· {last.milestone} projection, {last.selections.every((x) => x.prob.point) ? "point forecast" : last.selections.some((x) => x.prob.drift) ? "point forecast; home, draw and away with a 90% range, checked on past seasons, live check July 2027" : "posterior mean and 90% interval"}, @ fair decimal odds 1/p{inPlay && !h.result && " · pre-match, not updated in play"}{h.result && !v.trial && " · outlined: came in"}</span></h3>
          {/* D111: what came in is not marked on a trial forecast */}
          <Markets m={last} odds result={v.trial ? null : h.result} />
          {last.selections.some((x) => !MAIN_MARKETS.includes(x.line == null ? x.market : `${x.market} ${x.line}`) && !HALF_MARKETS.includes(x.market)) && (
            <>
              <h4>More markets <span className="dim">· from the same score matrix; {v.trial ? "on trial, not checked" : "each passed its calibration check for this competition (D81)"}</span></h4>
              <Markets m={last} odds result={v.trial ? null : h.result} main={false} />
            </>
          )}
          <h4>Milestone history</h4>
          <div className="history-wrap"><History ms={v.milestones} odds /></div>
        </section>
      ) : (
        <section className="panel dim">{v.no_projection_reason}</section>
      )}

      {last && v.half_coherence?.coherent && (
        <section className="panel">
          <h3>Half time <span className="dim">· {last.milestone} projection, the 90-minute score split by each side&apos;s first-half share; posterior mean and 90% interval</span></h3>
          <HalfTime m={last} odds />
        </section>
      )}
      {last && v.half_coherence && !v.half_coherence.coherent && (
        <section className="panel error">
          The half-time markets recomputed from the stored draws do not reproduce the published {v.half_coherence.milestone}{" "}
          projection (max difference {v.half_coherence.max_abs_diff.toExponential(2)}), so they are not shown (§11.2).
        </section>
      )}
      {last && !v.half_coherence && v.half_reason && (
        <section className="panel dim">Half time: {v.half_reason}</section>
      )}

      {v.qualify && (
        <section className="panel">
          <h3>Going through</h3>
          <GoingThrough q={v.qualify} home={h.home} away={h.away} odds={!v.qualify.trial} />
        </section>
      )}

      {v.coherence && !v.coherence.coherent && (
        <section className="panel error">
          The correct-score matrix recomputed from the stored draws does not reproduce the published {v.coherence.milestone}{" "}
          projection (max difference {v.coherence.max_abs_diff.toExponential(2)}), so it is not shown (§11.2).
        </section>
      )}

      {v.matrix && (
        <section className="panel">
          <h3>Correct score</h3>
          <Heatmap m={v.matrix} home={h.home} away={h.away} odds />
        </section>
      )}

      {v.decomposition.length > 0 && (
        <section className="panel">
          <h3>Decomposition <span className="dim">· log expected goals, posterior mean and 90% interval per term</span></h3>
          <div className="waterfalls">{v.decomposition.map((d) => <Waterfall key={d.side} dec={d} />)}</div>
        </section>
      )}

      {v.squad && (
        <section className="panel">
          <h3>Squad and availability <span className="dim">· feed and lineups as captured; the projected lineup is from P3-b</span></h3>
          <SquadPanel s={v.squad} />
        </section>
      )}

      <section className="panel">
        <h3>Not available yet</h3>
        <ul className="unavail">
          {v.unavailable.map((u) => <li key={u.panel}><span className="unavail-panel">{u.panel}</span> <span className="dim">{u.reason}</span></li>)}
        </ul>
      </section>
    </div>
  );
}
