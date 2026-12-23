"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { CapCell, CovLegend } from "@/components/Coverage";
import { useJson } from "@/lib/fetch";
import { countryName, dateLocal, tierLabel } from "@/lib/format";
import type { CoverageDetail } from "@/lib/types";

/** One competition's coverage (D92): the onboarding checklist, the capability grid by season
 * from the audit, and what is stored, season by season. Read-only: each step names the command
 * or config line that changes it. */

const share = (n: number, of: number) => (of ? `${Math.round((100 * n) / of)}%` : "—");

export default function CoverageOne() {
  const { id } = useParams<{ id: string }>();
  const { data: d, error } = useJson<CoverageDetail>(`/api/coverage/${id}`);
  if (error) return <div className="panel error">No such competition. ({error}) <Link href="/coverage" className="team-link">All competitions</Link></div>;
  if (!d) return <p className="note">Loading…</p>;
  const r = d.row;
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>{r.name}</h2>
        <span className="note">{countryName(r.country)} · {tierLabel(r.tier)} · {r.level} · {r.group} · <Link href="/coverage" className="team-link">all competitions</Link></span>
      </div>

      <div className="charts">
        <section className="panel">
          <h3>Onboarding checklist</h3>
          <table className="scores"><tbody>
            {d.checklist.map((s) => (
              <tr key={s.step}>
                <td>{s.done || s.needed ? <span className={`cdot cdot-${s.done ? "ok" : "not-modelled"}`} aria-label={s.done ? "done" : "not done"} /> : <span className="dim" aria-label="not needed">–</span>} {s.step}</td>
                <td className="small">{s.state}<div className="dim"><code>{s.how}</code></div></td>
              </tr>
            ))}
          </tbody></table>
        </section>
        <section className="panel">
          <h3>What serves it</h3>
          <p>{r.serves}</p>
          {r.champion && r.champion.model !== "not served" && (
            <p className="note">Latest refit {r.champion.refit_as_of ? dateLocal(r.champion.refit_as_of) : "—"} ({r.champion.refit_age_days ?? "—"} days, {r.champion.refit_status ?? "no status"}); champion since {r.champion.champion_since ? dateLocal(r.champion.champion_since) : "—"}.</p>
          )}
          {r.bridge && (
            <>
              <h3>Q_league</h3>
              <p className="note">{r.bridge.q_league}</p>
              <p><span className="num">{r.bridge.matches}</span> UEFA matches against clubs of another league in {r.bridge.seasons.join(", ")} ({r.bridge.label}).</p>
            </>
          )}
        </section>
      </div>

      <section className="panel" style={{ overflowX: "auto" }}>
        <h3>Capabilities by season <span className="small"><CovLegend /></span></h3>
        <table className="scores cov-table">
          <thead><tr><th>Season</th>{d.seasons[0]?.cells.map((c) => <th key={c.capability} className="c small">{c.label}</th>)}</tr></thead>
          <tbody>
            {d.seasons.map((s) => (
              <tr key={s.year}><td className="num">{s.year}</td>{s.cells.map((c) => <td key={c.capability} className="c"><CapCell c={c} ratio /></td>)}</tr>
            ))}
          </tbody>
        </table>
        <p className="note">The provider&apos;s coverage, from the capability audit (a sample of finished matches per season); partial cells show the share. A season with no audit row says so.</p>
      </section>

      <section className="panel" style={{ overflowX: "auto" }}>
        <h3>What is stored</h3>
        <table className="scores">
          <thead>
            <tr><th colSpan={6}></th><th colSpan={3} className="c small dim">Live captures (from November 2026)</th><th></th></tr>
            <tr><th>Season</th><th>Matches</th><th>Finished</th><th>Results</th><th>Team stats</th><th>xG</th><th title="Matches with at least one stored price">Odds</th><th title="Matches whose referee was seen in a live fixture snapshot">Referee</th><th title="Lineup snapshots captured before kickoff">Lineups</th><th title="Player appearances stored (R2)">Players</th></tr>
          </thead>
          <tbody>
            {d.seasons.map((s) => (
              <tr key={s.year}>
                <td className="num">{s.year}</td><td className="num">{s.matches}</td><td className="num">{s.finished}</td>
                <td className="num">{share(s.results, s.finished)}</td><td className="num">{share(s.team_stats, s.finished)}</td>
                <td className="num">{share(s.xg, s.finished)}</td><td className="num">{s.odds ? share(s.odds, s.finished) : <span className="dim">—</span>}</td>
                <td className="num">{share(s.referee, s.matches)}</td><td className="num">{s.lineups || <span className="dim">—</span>}</td>
                <td className="c">{s.appearances ? "yes" : <span className="dim">no</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="note">Shares of finished matches (referee: of all matches) with the row stored. These are our rows, beside the audit&apos;s view of the provider. Odds, referees and lineups before November 2026 were not captured live; past referees are read from the stored fixture-list payloads (R2) and past lineups from the stored match details, which this table does not count.</p>
      </section>
    </>
  );
}
