"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { RateTable } from "@/components/PlayerRates";
import { useJson } from "@/lib/fetch";
import { dateLocal, kickoffLocal, pct } from "@/lib/format";
import type { PlayerProfile } from "@/lib/types";

/** Player profile (spec §16.9; D91): the current rates against the cold-start prior with the
 * data weight, the season record, slot codes by season, the ramp of the next appearance, the
 * next match's selection projection and the status history; what isn't built is said. */

const STATUS = { missing: "out", questionable: "doubtful" } as Record<string, string>;
const LINES = ["G", "D", "M", "F"];

export default function PlayerPage() {
  const { id } = useParams<{ id: string }>();
  const { data: p, error } = useJson<PlayerProfile>(`/api/players/${id}`);
  if (error) {
    return (
      <div className="panel">
        <h3>No profile</h3>
        <p className="note">No stored player with this id. ({error})</p>
        <Link href="/players" className="team-link">Search players</Link>
      </div>
    );
  }
  if (!p) return <p className="note">Loading…</p>;
  const r = p.rates;
  // the club's current season: a national team's competitions can carry a later year (an
  // AFCON 2027 qualifier played in 2026), which would hide the club season behind them
  const season = p.seasons.find((s) => s.team_id === p.team_id)?.season ?? p.seasons[0]?.season ?? null;
  const now = p.seasons.filter((s) => s.season === season);
  const sum = (k: "apps" | "starts" | "minutes" | "goals" | "assists") => now.reduce((a, s) => a + s[k], 0);
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>{p.name}</h2>
        <span className="note">
          {p.team_id ? <Link href={`/teams/${p.team_id}`} className="team-link">{p.team}</Link> : "No club appearance stored"}
          {p.line && <> · {p.line}</>}
          {p.age !== null && <> · {p.age} years old</>}
          {" "}· <Link href="/players" className="team-link">search players</Link>
        </span>
      </div>

      {season !== null && (
        <div className="tiles">
          <div className="tile"><span className="tile-label">Season {season}</span><span className="tile-value num">{sum("apps")}</span><span className="small dim">appearances, {sum("starts")} starts</span></div>
          <div className="tile"><span className="tile-label">Minutes</span><span className="tile-value num">{sum("minutes")}</span><span className="small dim">90&apos; scale, every competition</span></div>
          <div className="tile"><span className="tile-label">Goals</span><span className="tile-value num">{sum("goals")}</span><span className="small dim">{sum("assists")} assists</span></div>
          {p.ramp && (
            <div className="tile" title="The rate model's ramps for the next appearance at the current club (P3-d0): the first 5 for a new club, the first 3 after 3 or more league matches out of the squad">
              <span className="tile-label">Ramp</span>
              <span className="tile-value" style={{ fontSize: 15 }}>
                {p.ramp.new_club ? `New club, ${p.ramp.new_n} of ${p.ramp.new_of}` : p.ramp.ret ? `Returning, ${p.ramp.ret_n} of ${p.ramp.ret_of}` : "None"}
              </span>
              <span className="small dim">next appearance for {p.ramp.team}</span>
            </div>
          )}
        </div>
      )}

      <section className="panel">
        <h3>Rates against the prior</h3>
        {r.rates.length > 0 ? (
          <>
            <p className="note">{r.line} in {r.league}; fit of {r.as_of ? dateLocal(r.as_of) : "—"}.</p>
            <RateTable rates={r.rates} />
            <p className="note">{r.note}</p>
          </>
        ) : <p className="note">{r.reason}</p>}
      </section>

      <div className="charts">
        <section className="panel">
          <h3>Next matches</h3>
          {p.next.length > 0 ? (
            <table className="scores"><tbody>
              {p.next.map((n) => (
                <tr key={n.match_id}>
                  <td className="num dim">{kickoffLocal(n.kickoff)}</td>
                  <td>
                    <Link href={`/match/${n.match_id}`} className="team-link">{n.home} v {n.away}</Link>
                    <div className="small" style={{ whiteSpace: "normal" }} title="P3-b's chance to start, be on the bench, or be out of the squad, and expected minutes">
                      start {pct(n.p_start, 0)}% · bench {pct(n.p_bench, 0)}% · out {pct(n.p_out, 0)}% · <span className="dim">{n.emin.toFixed(0)}&apos; expected</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody></table>
          ) : <p className="note">No upcoming match with a selection projection (projected for the five bundles&apos; and C2 league matches).</p>}
          <p className="note">The selection model (P3-b) does not use the injury feed; the status column on the match page does.</p>
        </section>

        <section className="panel">
          <h3>Status history</h3>
          {p.status.length > 0 ? (
            <table className="scores"><tbody>
              {p.status.map((s, i) => (
                <tr key={`${s.seen}-${i}`}>
                  <td className="num dim">{dateLocal(s.seen)}</td>
                  <td>{STATUS[s.status] ?? s.status}</td>
                  <td className="small">{s.reason ?? ""}</td>
                  <td className="small dim">{s.team}</td>
                </tr>
              ))}
            </tbody></table>
          ) : <p className="note">Not listed by the injury feed since its capture began (5 November 2026).</p>}
        </section>

        <section className="panel">
          <h3>Last matchday squads</h3>
          <div style={{ overflowX: "auto" }}>
          <table className="scores"><tbody>
            {p.recent.map((a) => (
              <tr key={a.match_id}>
                <td className="num dim">{a.kickoff.slice(0, 10)}</td>
                <td><Link href={`/match/${a.match_id}`} className="team-link">{a.team}</Link><div className="small dim">{a.competition}</div></td>
                <td className="num">{a.minutes > 0 ? `${a.minutes}'` : <span className="dim">unused</span>}{a.started ? "" : a.minutes > 0 ? " (sub)" : ""}</td>
                <td className="num small">{a.goals ? `${a.goals} G ` : ""}{a.assists ? `${a.assists} A ` : ""}{a.yellow ? "🟨" : ""}{a.red ? "🟥" : ""}</td>
              </tr>
            ))}
          </tbody></table>
          </div>
        </section>
      </div>

      <section className="panel">
        <h3>Career record</h3>
        <div style={{ overflowX: "auto" }}>
        <table className="scores">
          <thead><tr><th>Season</th><th>Team</th><th>Competition</th><th>Apps</th><th>Starts</th><th title="Named on the bench, unused">Unused</th><th>Minutes</th><th>G</th><th>A</th><th>Y</th><th>R</th><th title="Appearances by the provider's position code">Position</th></tr></thead>
          <tbody>
            {p.seasons.map((s, i) => (
              <tr key={`${s.season}-${s.team_id}-${s.competition}-${i}`}>
                <td className="num dim">{s.season}</td>
                <td><Link href={`/teams/${s.team_id}`} className="team-link">{s.team}</Link></td>
                <td className="small dim">{s.competition}</td>
                <td className="num">{s.apps}</td><td className="num">{s.starts}</td><td className="num dim">{s.bench}</td>
                <td className="num">{s.minutes}</td><td className="num">{s.goals}</td><td className="num">{s.assists}</td>
                <td className="num">{s.yellow}</td><td className="num">{s.red}</td>
                <td className="small">{LINES.filter((l) => s.lines[l]).map((l) => `${l} ${s.lines[l]}`).join(" · ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
        </div>
      </section>

      <div className="charts">
        <section className="panel">
          <h3>Positions by season (starts)</h3>
          {p.slots.length > 0 ? (
            <table className="scores"><tbody>
              {[...p.slots].sort((a, b) => b.season - a.season).map((s) => (
                <tr key={s.season}>
                  <td className="num dim">{s.season}</td>
                  <td className="small">{Object.entries(s.slots).map(([c, n]) => `${c} ${n}`).join(" · ")}</td>
                  <td className="small dim">{s.positional ? "" : "line only"}</td>
                </tr>
              ))}
            </tbody></table>
          ) : <p className="note">No start with a recorded grid position.</p>}
          <p className="note">Slot codes by P3-c&apos;s rule from the provider&apos;s formation grid, where the league-season passes the grid test (from 2022/23); elsewhere the line only.</p>
        </section>
        <section className="panel">
          <h3>Not available</h3>
          <ul className="small">{p.not_available.map((n) => <li key={n.term}><strong>{n.term}:</strong> {n.reason}</li>)}</ul>
          {p.built_at && <p className="note">Record built {dateLocal(p.built_at)} from the stored appearances.</p>}
        </section>
      </div>
    </>
  );
}
