"use client";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";
import { TrialBadge } from "@/components/Badges";
import { GoingThrough } from "@/components/GoingThrough";
import { useJson } from "@/lib/fetch";
import { dateLocal, interval, kickoffLocal, pct } from "@/lib/format";
import type { KnockoutCompetition, KnockoutLeg, KnockoutList, KnockoutRound, KnockoutTie } from "@/lib/types";

/** Knockout and tournament tracker (spec §16.10; D94): one card per tie with its legs, the
 * aggregate and an explicit state; going through only where it is served (national ties), and
 * why not elsewhere; the tournaments' own pages linked. Read-only. */

const KINDS: [string, string][] = [["all", "All"], ["cup", "Domestic cups"], ["uefa", "UEFA"], ["national", "National teams"]];
const STATE_COLOUR: Record<string, string> = {
  decided: "var(--ok)", awarded: "var(--ok)", in_play: "var(--accent)", leg1: "var(--limited)",
  awaiting_replay: "var(--limited)", not_started: "var(--dim)",
};

function Forecast({ l }: { l: KnockoutLeg }) {
  const f = l.forecast;
  if (!f) return <span className="dim small" style={{ whiteSpace: "normal" }}>{l.no_forecast}</span>;
  const cell = (k: "home" | "draw" | "away", label: string) => {
    const p = f[k];
    const iv = p.lo != null && p.hi != null ? ` (90% ${interval(p.lo, p.hi)}%)` : " (point forecast, no interval)";
    return <span title={`${label} ${pct(p.p)}%${iv}; ${f.milestone} projection`}>{label[0]} <span className="num">{pct(p.p, 0)}%</span></span>;
  };
  return <span className="small ko-fc">{cell("home", "Home")} {cell("draw", "Draw")} {cell("away", "Away")}{l.trial && <> <TrialBadge note={l.trial} /></>}</span>;
}

/** The legs already say why going through is not shown: the same reason, or not projected
 * yet on both, so the card does not repeat it. */
function saidByLegs(t: KnockoutTie) {
  const why = t.going_through ?? "";
  return t.legs.length > 0 && t.legs.every((l) => !l.forecast && (l.no_forecast === why
    || (l.no_forecast?.startsWith("Not projected yet") && why.startsWith("Not projected yet"))));
}

function TieCard({ t, focus, shared }: { t: KnockoutTie; focus: boolean; shared: string | null }) {
  return (
    <div className={focus ? "ko-card ko-focus" : "ko-card"} id={`tie-${t.key}`}>
      <div className="ko-head">
        <Link href={`/teams/${t.a_id}`} className="team-link">{t.a}</Link>
        <span className="dim"> v </span>
        <Link href={`/teams/${t.b_id}`} className="team-link">{t.b}</Link>
      </div>
      <div className="ko-state"><span className="tag" style={{ ["--c" as string]: STATE_COLOUR[t.state] ?? "var(--not-modelled)" }}>{t.state_text}</span></div>
      <div className="ko-legs">
        {t.legs.map((l) => (
          <div key={l.match_id} className="ko-leg">
            <span className="dim small ko-kind">{l.kind}</span>
            <div className="small ko-leg-body">
              <div>{l.linked ? <Link href={`/match/${l.match_id}`} className="team-link">{l.home} v {l.away}</Link> : <>{l.home} v {l.away}</>}</div>
              <div className="ko-leg-meta">
                <span className="dim">{l.score ? <span className="num">{l.score}</span> : kickoffLocal(l.kickoff)}{l.score && <> · {dateLocal(l.kickoff)}</>}</span>
                <Forecast l={l} />
              </div>
            </div>
          </div>
        ))}
      </div>
      {t.away_goals && <p className="note">Away goals: {t.a} {t.away_goals[0]}, {t.b} {t.away_goals[1]}.</p>}
      {t.qualify && t.qualify_sides ? (
        <div className="ko-qualify"><GoingThrough q={t.qualify} home={t.qualify_sides[0]} away={t.qualify_sides[1]} odds={false} /></div>
      ) : t.going_through && t.going_through !== shared && !saidByLegs(t) && <p className="note">Going through: {t.going_through}</p>}
    </div>
  );
}

function Round({ c, r, focusKey, startOpen }: { c: KnockoutCompetition; r: KnockoutRound; focusKey: string | null; startOpen: boolean }) {
  const [open, setOpen] = useState(startOpen);
  const url = !r.open && open
    ? `/api/knockouts/round?competition_id=${c.competition_id}&season=${r.season}&round=${encodeURIComponent(r.round)}`
    : null;
  const { data, error } = useJson<KnockoutRound>(url);
  const items = r.open ? r.items : data?.items ?? [];
  // a reason every undecided tie shares is said once, under the round's heading
  const said = items.filter((t) => !t.qualify && t.going_through);
  const notes = new Set(said.map((t) => t.going_through));
  const shared = said.length > 1 && notes.size === 1 ? [...notes][0] : null;
  const cardsOf = (xs: KnockoutTie[]) => (
    <>
      {shared && <p className="note">Going through: {shared}</p>}
      <div className="ko-grid">{xs.map((t) => <TieCard key={t.key} t={t} focus={t.key === focusKey} shared={shared} />)}</div>
    </>
  );
  const dates = r.first.slice(0, 10) === r.last.slice(0, 10) ? dateLocal(r.first) : `${dateLocal(r.first)} – ${dateLocal(r.last)}`;
  const head = (
    <>
      <strong>{r.round}</strong> <span className="dim small">· {dates} · {r.rule ? `${r.decided} of ${r.ties} decided · ${r.rule}` : `${r.ties} ties · no written rule, results only`}</span>
    </>
  );
  if (r.open) {
    return (
      <div className="ko-round">
        <h4>{head}</h4>
        {cardsOf(items)}
      </div>
    );
  }
  return (
    <details className="ko-round" open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary>{head}</summary>
      {error && <p className="note">Round unavailable: {error}</p>}
      {open && !data && !error && <p className="note">Loading…</p>}
      {cardsOf(items)}
    </details>
  );
}

function Tracker() {
  const params = useSearchParams();
  const { data, error } = useJson<KnockoutList>("/api/knockouts");
  const [kind, setKind] = useState("all");
  const [country, setCountry] = useState("all");
  const [comp, setComp] = useState("all");
  const [q, setQ] = useState("");
  const want = { c: params.get("competition"), s: params.get("season"), r: params.get("round") };
  const [focusKey, setFocusKey] = useState<string | null>(null);
  useEffect(() => { setFocusKey(window.location.hash.replace(/^#tie-/, "") || null); }, []);
  useEffect(() => {
    if (!data || !focusKey) return;
    const id = window.setTimeout(() => document.getElementById(`tie-${focusKey}`)?.scrollIntoView({ block: "center" }), 400);
    return () => window.clearTimeout(id);
  }, [data, focusKey]);
  // the country and competition lists follow the filters to their left
  const ofKind = useMemo(() => (data?.competitions ?? []).filter((c) => kind === "all" || c.kind === kind), [data, kind]);
  const countries = useMemo(() => [...new Set(ofKind.map((c) => c.country))].sort(), [ofKind]);
  const ofCountry = useMemo(() => ofKind.filter((c) => country === "all" || c.country === country), [ofKind, country]);
  const comps = useMemo(() => {
    const term = q.trim().toLowerCase();
    return ofCountry
      .filter((c) => comp === "all" || String(c.competition_id) === comp)
      .map((c) => !term ? c : {
        ...c,
        rounds: c.rounds.filter((r) => !r.open || r.items.some((t) => `${t.a} ${t.b}`.toLowerCase().includes(term)))
          .map((r) => r.open ? { ...r, items: r.items.filter((t) => `${t.a} ${t.b}`.toLowerCase().includes(term)) } : r),
      });
  }, [ofCountry, comp, q]);
  if (error) return <div className="panel error">Knockouts unavailable: {error}</div>;
  if (!data) return <p className="note">Loading…</p>;
  return (
    <>
      <div className="filters" style={{ alignItems: "baseline" }}>
        <h2 style={{ margin: 0 }}>Knockouts</h2>
        <label>Competitions
          <select value={kind} onChange={(e) => { setKind(e.target.value); setCountry("all"); setComp("all"); }}>
            {KINDS.map(([k, label]) => <option key={k} value={k}>{label}</option>)}
          </select>
        </label>
        <label>Country
          <select value={country} onChange={(e) => { setCountry(e.target.value); setComp("all"); }}>
            <option value="all">All</option>
            {countries.map((x) => <option key={x} value={x}>{x}</option>)}
          </select>
        </label>
        <label>Competition
          <select value={comp} onChange={(e) => setComp(e.target.value)}>
            <option value="all">All</option>
            {ofCountry.map((c) => <option key={c.competition_id} value={String(c.competition_id)}>{c.name}</option>)}
          </select>
        </label>
        <label>Team (open rounds)
          <input type="search" value={q} onChange={(e) => setQ(e.target.value)} />
        </label>
      </div>
      <p className="note">
        Every tie of the current domestic cup and UEFA seasons, and the national knockout rounds around now. Rounds still being played are open,
        and stay open for 14 days after their last match; finished rounds open on click. Each leg shows its stored 1X2 forecast, or why there is none.
        Going through is shown only where it is served.
      </p>

      <section className="panel">
        <h3>Tournaments</h3>
        {data.tournaments.length > 0 ? (
          <p>{data.tournaments.map((x, i) => <span key={x.edition}>{i > 0 && " · "}<Link href={`/tournament/${x.edition}`} className="team-link">{x.name}</Link> <span className="dim small">(as of {dateLocal(x.as_of)})</span></span>)}</p>
        ) : <p className="note">No national tournament is live: an edition is served once it is added to the formats config with its groups. Group and bracket probabilities are on each tournament&apos;s page.</p>}
      </section>

      {comps.map((c) => (
        <section className="panel" key={c.competition_id}>
          <h3>
            <Link href={`/coverage/${c.competition_id}`} className="team-link">{c.name}</Link>{" "}
            <span className="dim">· {c.country} · {c.kind === "national" ? `season ${c.season}` : `${c.season}/${String(c.season + 1).slice(2)}`}</span>
          </h3>
          {c.note && <p className="note">{c.note}</p>}
          {c.rounds.length === 0 && <p className="note">No tie matches the filter.</p>}
          {c.rounds.map((r) => (
            <Round key={`${r.season}-${r.round}`} c={c} r={r} focusKey={focusKey}
              startOpen={r.open || (want.c === String(c.competition_id) && want.s === String(r.season) && want.r === r.round)} />
          ))}
        </section>
      ))}

      <section className="panel">
        <h3>Not available</h3>
        <ul className="small">{data.not_available.map((n) => <li key={n.panel}><strong>{n.panel}:</strong> {n.reason}</li>)}</ul>
        <p className="note">Built {kickoffLocal(data.generated_at)} from the stored fixtures and results; no odds are read.</p>
      </section>
    </>
  );
}

export default function KnockoutsPage() {
  return <Suspense fallback={<p className="note">Loading…</p>}><Tracker /></Suspense>;
}
