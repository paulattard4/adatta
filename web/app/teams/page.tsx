"use client";
import Link from "next/link";
import { useMemo, useState } from "react";
import { useJson } from "@/lib/fetch";
import type { TeamList } from "@/lib/types";

/** Teams (D89): the five bundles' teams at the champion's latest refit, by league and
 * strength rank, each linking to its profile. */
export default function TeamsPage() {
  const { data, error } = useJson<TeamList>("/api/teams");
  const [q, setQ] = useState("");
  const leagues = useMemo(() => {
    const out = new Map<string, TeamList["teams"]>();
    for (const t of data?.teams ?? []) {
      if (q && !t.name.toLowerCase().includes(q.toLowerCase())) continue;
      out.set(t.league, [...(out.get(t.league) ?? []), t]);
    }
    return [...out.entries()];
  }, [data, q]);
  if (error) return <div className="panel error">Teams unavailable: {error}</div>;
  if (!data) return <p className="note">Loading…</p>;
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>Teams</h2>
        <label>Search <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Team name" /></label>
        <span className="note">{data.scope}</span>
      </div>
      <div className="charts" style={{ marginTop: 12 }}>
        {leagues.map(([league, teams]) => (
          <section key={league} className="panel">
            <h3>{league}</h3>
            <table className="scores">
              <thead><tr><th>#</th><th>Team</th><th title="Attack plus defence on the log-rate scale, relative to the league baseline, with its 90% interval">Strength</th></tr></thead>
              <tbody>
                {teams.map((t) => (
                  <tr key={t.team_id}>
                    <td className="num dim">{t.rank_strength ?? "—"}</td>
                    <td><Link href={`/teams/${t.team_id}`} className="team-link">{t.name}</Link></td>
                    <td className="num">{t.strength.mean >= 0 ? "+" : ""}{t.strength.mean.toFixed(2)} {t.strength.lo != null && t.strength.hi != null
                      ? <span className="dim">[{t.strength.lo.toFixed(2)}, {t.strength.hi.toFixed(2)}]</span>
                      : <span className="dim small" title="Phase 1a point fit (D54): no interval">point fit</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ))}
      </div>
    </>
  );
}
