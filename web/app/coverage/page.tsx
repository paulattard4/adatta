"use client";
import Link from "next/link";
import { useMemo, useState } from "react";
import { CapCell, CovLegend } from "@/components/Coverage";
import { useJson } from "@/lib/fetch";
import { countryName, dateLocal, listJoin } from "@/lib/format";
import type { CoverageList, CoverageRow } from "@/lib/types";

/** Competition coverage (spec §16.7, the §16.6 view; D92): every stored competition, grouped by
 * the config that loads it, with the latest audited season's capabilities, what serves it, its
 * refit and its bridges to other leagues. Read-only. */

const span = (ys: number[]) => (ys.length ? `${ys[0]}–${ys[ys.length - 1]}` : "—");

/** The audit cell's hover: seasons audited with no stored matches are counted apart. */
function auditTitle(r: CoverageRow) {
  const extra = r.audited_seasons.filter((y) => !r.seasons.includes(y));
  return `Stored seasons audited, of the stored ones${extra.length ? `; also audited with none stored: ${extra.join(", ")}` : ""}`;
}

function Refit({ r }: { r: CoverageRow }) {
  const c = r.champion;
  if (!c || c.model === "not served") return <span className="dim small">{r.serves}</span>;
  const age = c.refit_age_days;
  const cls = c.refit_status !== "ok" ? "missing" : age !== null && age > 9 ? "stale" : "ok";
  return (
    <span className="small" title={r.serves}>
      <span className="num">{c.model}</span><br />
      <span className={`cdot cdot-${cls}`} /> {c.refit_as_of ? `refit ${dateLocal(c.refit_as_of)} (${age} d)` : "no refit"}{c.refit_status && c.refit_status !== "ok" ? `, ${c.refit_status}` : ""}
    </span>
  );
}

export default function CoveragePage() {
  const { data, error } = useJson<CoverageList>("/api/coverage");
  const [q, setQ] = useState("");
  const groups = useMemo(() => {
    const out = new Map<string, CoverageRow[]>();
    for (const r of data?.rows ?? []) {
      if (q && !`${r.name} ${r.country} ${countryName(r.country)}`.toLowerCase().includes(q.toLowerCase())) continue;
      out.set(r.group, [...(out.get(r.group) ?? []), r]);
    }
    return [...out.entries()];
  }, [data, q]);
  if (error) return <div className="panel error">Coverage unavailable: {error}</div>;
  if (!data) return <p className="note">Loading…</p>;
  const about = Object.fromEntries(data.groups.map((g) => [g.name, g.about]));
  const maxBridge = Math.max(1, ...data.rows.map((r) => r.bridge?.matches ?? 0));
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>Coverage</h2>
        <label>Search <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Competition or country" /></label>
        <span className="note">{data.rows.length} competitions · <CovLegend /></span>
      </div>
      <p className="note">
        Capabilities are the provider&apos;s, from the audit of the latest audited season (hover for the coverage ratio and date). No competition has {listJoin(data.never, "or")} from the provider.
        Bridges: matches the league&apos;s clubs played against clubs of other leagues in UEFA competitions over the last three seasons; Q_league (strength across leagues) is not in the production model: C1 has not passed its holdout, so its European forecasts are trials. The count is the data it learns from.
      </p>
      {groups.map(([g, rows]) => (
        <section key={g} className="panel" style={{ overflowX: "auto" }}>
          <h3>{g} <span className="dim small">· {about[g] ?? ""} · {rows.length}</span></h3>
          <table className="scores cov-table">
            <thead>
              <tr>
                <th>Competition</th><th>Seasons</th><th title="Audited seasons of the stored ones, and the latest audit">Audit</th>
                {data.capabilities.map((c) => <th key={c} className="c small">{c}</th>)}
                <th>Serves it</th><th title="UEFA matches against clubs of another league, last three seasons">Bridges</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.competition_id}>
                  <td><Link href={`/coverage/${r.competition_id}`} className="team-link">{r.name}</Link> <span className="dim small">{countryName(r.country)}{r.tier ? ` · ${r.tier}` : ""}</span></td>
                  <td className="num small">{span(r.seasons)} <span className="dim">({r.seasons.length})</span></td>
                  <td className="num small" title={auditTitle(r)}>{r.audited_seasons.filter((y) => r.seasons.includes(y)).length}/{r.seasons.length}{r.last_audited && <span className="dim"> · {r.last_audited.slice(0, 10)}</span>}</td>
                  {r.latest.map((c) => <td key={c.capability} className="c"><CapCell c={c} /></td>)}
                  <td><Refit r={r} /></td>
                  <td className="num small">
                    {r.bridge ? (
                      <span className="weight" title={`${r.bridge.label}; seasons ${r.bridge.seasons.join(", ")}`}>
                        <span className="weight-bar"><span style={{ width: `${Math.round((100 * r.bridge.matches) / maxBridge)}%` }} /></span>
                        {r.bridge.matches}
                      </span>
                    ) : <span className="dim">—</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      ))}
    </>
  );
}
