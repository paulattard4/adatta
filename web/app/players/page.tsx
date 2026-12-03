"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { useJson } from "@/lib/fetch";
import type { PlayerList } from "@/lib/types";

/** Players (D91): search every stored player by name, most recently active first. */
export default function PlayersPage() {
  const [q, setQ] = useState("");
  const [term, setTerm] = useState("");
  useEffect(() => {
    const t = setTimeout(() => setTerm(q.trim()), 300);
    return () => clearTimeout(t);
  }, [q]);
  const { data, error, loading } = useJson<PlayerList>(`/api/players?q=${encodeURIComponent(term)}`);
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>Players</h2>
        <label>Search <input autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Player name" /></label>
        <span className="note">{data?.note}{loading && " …"}</span>
      </div>
      {error && <div className="panel error">Players unavailable: {error}</div>}
      {data && data.players.length > 0 && (
        <section className="panel" style={{ marginTop: 12 }}>
          <table className="scores">
            <thead><tr><th>Player</th><th>Latest team</th><th>Competition</th><th>Season</th><th title="Appearances with minutes, and minutes, in that team and competition that season">Apps</th><th>Minutes</th><th>Position</th></tr></thead>
            <tbody>
              {data.players.map((p) => (
                <tr key={p.player_id}>
                  <td><Link href={`/players/${p.player_id}`} className="team-link">{p.name}</Link></td>
                  <td>{p.team_id ? <Link href={`/teams/${p.team_id}`} className="team-link">{p.team}</Link> : <span className="dim">—</span>}</td>
                  <td className="small dim">{p.competition ?? "—"}</td>
                  <td className="num dim">{p.season ?? "—"}</td>
                  <td className="num">{p.apps}</td>
                  <td className="num">{p.minutes}</td>
                  <td className="small">{p.line ?? <span className="dim">—</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  );
}
