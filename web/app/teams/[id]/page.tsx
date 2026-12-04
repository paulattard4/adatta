"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { TeamTrajectory, type TermKey } from "@/components/TeamChart";
import { useJson } from "@/lib/fetch";
import { dateLocal } from "@/lib/format";
import type { TeamProfile } from "@/lib/types";

/** Team profile (spec §16.9; D89): the champion's strength trajectory, refit by refit with
 * no hindsight, the current parameters with intervals and ranks, recent 90' results, the
 * manager and his formations; what the production model lacks is said, not invented. */

const NATIONAL_TERMS: { key: TermKey; label: string; help: string }[] = [
  { key: "strength", label: "Strength", help: "The national model's strength margin on the log-rate scale: how many more goals than an average national side, on the log scale" },
  { key: "openness", label: "Openness", help: "How open this side's matches are: higher means more goals at both ends (log-rate scale)" },
];
const TERMS: { key: TermKey; label: string; help: string }[] = [
  { key: "strength", label: "Strength", help: "Attack plus defence: the log-rate goal margin against a league-average side" },
  { key: "attack", label: "Attack", help: "Log-rate scoring term, relative to the league baseline (as on the match page)" },
  { key: "defence", label: "Defence", help: "Higher concedes less: the opponent's rate falls by this much on the log scale" },
  { key: "home", label: "Home advantage", help: "The league's home advantage plus the team's own, on the log-rate scale" },
];
const num = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(3)}`;

export default function TeamPage() {
  const { id } = useParams<{ id: string }>();
  const { data: p, error } = useJson<TeamProfile>(`/api/teams/${id}`);
  const [term, setTerm] = useState<TermKey>("strength");
  if (error) {
    return (
      <div className="panel">
        <h3>No profile</h3>
        <p className="note">No model history for this team: profiles cover the five bundles&apos; teams (D89), the C2 top flights&apos; and the national teams (D93). Cup-only, third-tier and second-tier C2 sides are not modelled. ({error})</p>
        <Link href="/teams" className="team-link">All teams</Link>
      </div>
    );
  }
  if (!p) return <p className="note">Loading…</p>;
  const c = p.current;
  const national = p.kind === "national";
  const terms = national ? NATIONAL_TERMS : TERMS;
  const rank = (r: number | null) => (r === null ? "—" : `${r} of ${c.n_league}`);
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>{p.name}</h2>
        <span className="note">{p.league} · {p.country ?? ""} · {p.team_level} · <Link href="/teams" className="team-link">all teams</Link>{!national && <> · <Link href={`/congestion?team=${id}`} className="team-link">fixture congestion</Link></>}</span>
      </div>

      <div className="tiles">
        {terms.map((t) => {
          const v = c[t.key];
          if (!v) return null;
          return (
            <div key={t.key} className="tile" title={t.help}>
              <span className="tile-label">{t.label}</span>
              <span className="tile-value num">{num(v.mean)}</span>
              <span className="small dim">{v.lo != null && v.hi != null ? `90% [${num(v.lo)}, ${num(v.hi)}]` : "point fit: no interval (D54)"}
                {t.key === "strength" && (national ? `; rank ${rank(c.rank_strength)} in ${p.league.replace("National teams · ", "")}, ${c.rank_world} of ${c.n_world} overall` : `; rank ${rank(c.rank_strength)}`)}
                {t.key === "attack" && `; rank ${rank(c.rank_attack)}`}
                {t.key === "defence" && `; rank ${rank(c.rank_defence)}`}</span>
            </div>
          );
        })}
      </div>
      <p className="note">
        As of the {c.source === "live" ? "live" : ""} refit of {dateLocal(c.as_of)}, model {p.model}
        {c.n_train != null && <>; {c.n_train} training matches</>}
        {c.prior_dominated ? " (fewer than 10: the prior speaks more than the data)" : ""}. These are the terms {p.kind === "five" || !p.kind ? "the match page's decomposition uses" : "the served forecasts are projected from"}.
      </p>

      <section className="panel">
        <h3>Trajectory</h3>
        <div className="seg seg-inline" role="group" aria-label="Term">
          {terms.map((t) => <button key={t.key} aria-pressed={term === t.key} onClick={() => setTerm(t.key)} title={t.help}>{t.label}</button>)}
        </div>
        <TeamTrajectory points={p.trajectory} markers={p.markers} term={term} />
        <p className="note">{p.history_note} {p.trajectory.length} refits from {p.trajectory[0].as_of.slice(0, 10)}.</p>
      </section>

      <div className="charts">
        <section className="panel">
          <h3>Recent results (90 minutes)</h3>
          <table className="scores">
            <tbody>
              {p.recent.map((r) => (
                <tr key={r.match_id}>
                  <td className="num dim">{r.kickoff.slice(0, 10)}</td>
                  <td><span className={`form-chip form-${r.result}`}>{r.result}</span></td>
                  <td>{r.venue === "home" ? "v" : "at"} {r.opponent}</td>
                  <td className="num">{r.goals_for}–{r.goals_against}</td>
                  <td className="small dim"><Link href={`/match/${r.match_id}`} className="team-link">{r.competition}</Link></td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        <section className="panel">
          <h3>Manager</h3>
          {p.manager ? (
            <>
              <p><strong>{p.manager.name ?? "Unknown"}</strong> <span className="dim">since {p.manager.since ? dateLocal(p.manager.since) : "—"}, {p.manager.matches} matches</span></p>
              {p.manager.formations.length > 0 ? (
                <>
                  <p className="note">Formations in this spell&apos;s recorded lineups ({p.manager.formations.reduce((s, [, n]) => s + n, 0)} of {p.manager.matches} matches have one):</p>
                  <table className="scores"><tbody>
                    {p.manager.formations.map(([f, n]) => <tr key={f}><td className="num">{f}</td><td className="num">{n}</td></tr>)}
                  </tbody></table>
                </>
              ) : <p className="note">No recorded lineup with a formation in this spell.</p>}
            </>
          ) : <p className="note">No manager spell recorded for this team.</p>}
        </section>
        {p.squad && p.squad.length > 0 && (
          <section className="panel">
            <h3>Squad this season</h3>
            <table className="scores">
              <thead><tr><th>Player</th><th>Position</th><th title="Appearances with minutes, every competition">Apps</th><th>Minutes</th></tr></thead>
              <tbody>
                {p.squad.map((x) => (
                  <tr key={x.player_id}>
                    <td><Link href={`/players/${x.player_id}`} className="team-link">{x.name}</Link></td>
                    <td className="small dim">{x.line ?? "—"}</td>
                    <td className="num">{x.apps}</td>
                    <td className="num">{x.minutes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
        <section className="panel">
          <h3>Not in the production model</h3>
          <ul className="small">{p.not_available.map((n) => <li key={n.term}><strong>{n.term}:</strong> {n.reason}</li>)}</ul>
        </section>
      </div>
    </>
  );
}
