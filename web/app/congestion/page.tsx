"use client";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useMemo, useState } from "react";
import { useJson } from "@/lib/fetch";
import { countryName, kickoffLocal } from "@/lib/format";
import type { CongestionFixture, CongestionHeavy, CongestionView } from "@/lib/types";

/** Fixture congestion calendar (spec §16.13, the §16.14 view; D97): one served league's teams by
 * the next 14 local days, every stored competition on one row, coloured by kind, with the days
 * of rest around each match; and the teams the density rule picks. A description of the fixture
 * list: no served forecast uses congestion (D37, D40). */

const KINDS: [string, string, string][] = [
  ["league", "cg-k-league", "L"], ["domestic cup", "cg-k-cup", "C"], ["UEFA", "cg-k-uefa", "E"],
  ["national team", "cg-k-national", "N"], ["other", "cg-k-other", "O"],
];
const KIND = Object.fromEntries(KINDS.map(([k, cls, letter]) => [k, { cls, letter }]));
const days = (d: number | null) => (d == null ? "—" : `${d.toFixed(1)} d`);
const dayKey = (d: Date) => `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;
const dayShort = (iso: string) => new Date(iso).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });

function Chip({ f }: { f: CongestionFixture }) {
  const k = KIND[f.kind] ?? KIND.other;
  const title = `${kickoffLocal(f.kickoff)} · ${f.competition} (${f.kind}) · ${f.home ? "home v" : "away at"} ${f.opponent}` +
    (f.counted ? ` · rest before ${days(f.rest_before_days)}, after ${days(f.rest_after_days)}` : ` · ${f.status}: not counted`);
  return (
    <Link href={`/match/${f.match_id}${f.overridable ? "#overrides" : ""}`} className={`cg-chip ${k.cls}${f.counted ? "" : " cg-off"}`} title={title}>
      {k.letter} {f.home ? "v" : "@"} {f.opponent.length > 12 ? `${f.opponent.slice(0, 11)}…` : f.opponent}
      {f.counted && <div className="dim">{days(f.rest_before_days)} rest</div>}
    </Link>
  );
}

function reason(h: CongestionHeavy): string {
  const span = h.hours / 24;
  const what = h.rule === "under 72 h"
    ? `2 matches ${h.hours.toFixed(0)} hours apart`
    : `3 matches in ${span.toFixed(1)} days`;
  const list = h.fixtures.map((f) => `${dayShort(f.kickoff)} (${f.competition})`).join(", ");
  const rests = h.fixtures.slice(1).map((f) => f.rest_before_days).filter((x): x is number => x != null);
  const least = h.rule !== "under 72 h" && rests.length ? `; ${Math.min(...rests).toFixed(1)} days' rest at the shortest` : "";
  return `${what}: ${list}${least}.`;
}

function HeavyList({ items }: { items: CongestionHeavy[] }) {
  if (!items.length) return <p className="note">No team here meets the rule in the next 14 days.</p>;
  return (
    <ul className="cg-heavy small">
      {items.map((h) => (
        <li key={h.team_id}>
          <Link href={`/teams/${h.team_id}`} className="team-link"><strong>{h.team}</strong></Link> <span className="dim">({h.competition})</span>: {reason(h)}{" "}
          {h.fixtures.map((f, i) => (
            <span key={f.match_id}>{i > 0 && " · "}<Link href={`/match/${f.match_id}${f.overridable ? "#overrides" : ""}`} className="team-link">{f.overridable ? "override…" : "match"}</Link></span>
          ))}
        </li>
      ))}
    </ul>
  );
}

function Calendar() {
  const params = useSearchParams();
  const router = useRouter();
  const comp = params.get("competition_id");
  const team = params.get("team");
  const q = new URLSearchParams();
  if (comp) q.set("competition_id", comp);
  if (team) q.set("team_id", team);
  const { data: v, error } = useJson<CongestionView>(`/api/congestion${q.toString() ? `?${q}` : ""}`);
  const [allOpen, setAllOpen] = useState(false);
  const cols = useMemo(() => {
    if (!v) return [];
    const start = new Date(v.start);
    start.setHours(0, 0, 0, 0);
    const end = new Date(v.end);
    const out: Date[] = [];
    for (const d = new Date(start); d <= end; d.setDate(d.getDate() + 1)) out.push(new Date(d));
    return out;
  }, [v]);
  if (error) return <div className="panel error">Congestion calendar unavailable: {error}</div>;
  if (!v) return <p className="note">Loading…</p>;
  const league = v.leagues.find((l) => l.competition_id === v.competition_id);
  const mine = v.heavy.filter((h) => v.teams.some((t) => t.team_id === h.team_id));
  const byLeague = v.leagues.map((l) => [l, v.heavy.filter((h) => h.competition_id === l.competition_id)] as const).filter(([, hs]) => hs.length);
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>Fixture congestion</h2>
        <label>League
          <select value={v.competition_id ?? ""} onChange={(e) => router.push(`/congestion?competition_id=${e.target.value}`)}>
            {/* leagues with matches first; the rest grouped apart (most are off-season) */}
            {v.leagues.filter((l) => l.fixtures > 0).map((l) => <option key={l.competition_id} value={l.competition_id}>{countryName(l.country)} · {l.name} ({l.fixtures})</option>)}
            <optgroup label="No matches in the next 14 days">
              {v.leagues.filter((l) => l.fixtures === 0).map((l) => <option key={l.competition_id} value={l.competition_id}>{countryName(l.country)} · {l.name}</option>)}
            </optgroup>
          </select>
        </label>
      </div>
      <p className="note">
        Every stored match of each team in the next 14 days, from every captured competition, with the days of rest before it. A description
        of the fixture list: <strong>no served forecast uses congestion</strong> (D37, D40). Heavy weeks: {v.rule}.
      </p>

      <section className="panel">
        <h3>Heavy weeks{league ? ` · ${league.name}` : ""}</h3>
        <HeavyList items={mine} />
        <details open={allOpen} onToggle={(e) => setAllOpen((e.target as HTMLDetailsElement).open)}>
          <summary className="small">Every served league ({v.heavy.length} teams with a heavy week)</summary>
          {byLeague.map(([l, hs]) => (
            <div key={l.competition_id}>
              <h4>{countryName(l.country)} · {l.name} ({hs.length})</h4>
              <HeavyList items={hs} />
            </div>
          ))}
        </details>
      </section>

      <section className="panel">
        <h3>Next 14 days{league ? ` · ${countryName(league.country)} · ${league.name}` : ""}</h3>
        <div className="cg-legend">
          {KINDS.map(([k, cls, letter]) => <span key={k} className={`cg-chip ${cls}`}>{letter} {k}</span>)}
          <span className="dim">v home · @ away · struck: postponed or cancelled, not counted</span>
        </div>
        <div className="table-wrap">
          <table className="cg-grid">
            <thead>
              <tr>
                <th className="cg-team">Team</th>
                {cols.map((d) => <th key={dayKey(d)}>{d.toLocaleDateString(undefined, { weekday: "short", day: "numeric" })}</th>)}
              </tr>
            </thead>
            <tbody>
              {v.teams.map((t) => (
                <tr key={t.team_id} className={String(t.team_id) === team ? "cg-focus" : undefined}>
                  <td className="cg-team">
                    <Link href={`/teams/${t.team_id}`} className="team-link">{t.name}</Link>
                    {t.heavy && <span className="tag" style={{ ["--c" as string]: "var(--limited)" }} title="Meets the heavy-week rule"> heavy</span>}
                    {!t.cups_captured && <div className="dim">cups not captured</div>}
                  </td>
                  {cols.map((d) => {
                    const fs = t.fixtures.filter((f) => dayKey(new Date(f.kickoff)) === dayKey(d));
                    return <td key={dayKey(d)}>{fs.map((f) => <Chip key={f.match_id} f={f} />)}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">Rest is counted across every captured competition, from the previous match (up to 14 days back). Hover a match for its competition, opponent and rest after it.</p>
      </section>

      <section className="panel">
        <h3>Not available</h3>
        <ul className="small">{v.not_available.map((n) => <li key={n.panel}><strong>{n.panel}:</strong> {n.reason}</li>)}</ul>
        <p className="note">Built {kickoffLocal(v.generated_at)} from the stored fixtures; no odds and no model are read.</p>
      </section>
    </>
  );
}

export default function CongestionPage() {
  return <Suspense fallback={<p className="note">Loading…</p>}><Calendar /></Suspense>;
}
