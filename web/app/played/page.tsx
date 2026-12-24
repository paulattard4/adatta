"use client";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { GROUP_KEYS, GROUPS, GroupCells, MarketSwitch } from "@/components/MarketGroup";
import { MultiSelect } from "@/components/MultiSelect";
import { ProbCell } from "@/components/Prob";
import { useJson } from "@/lib/fetch";
import { localDay, BET_MARKETS, BET_SELECTIONS, cameIn, DECISION_HELP, DECISIONS, dateLocal, decisionText, lineLabel, MARKET_LABEL, fairOdds, kickoffLocal, mktOf, pct, positiveGaps, tierLabel, countryCode, twoWaySide, type TwoWayKind } from "@/lib/format";
import { GapTrend, Reliability } from "@/components/Charts";
import type { ClvSummary, MeanScore, PlayedList, PlayedMatch, ScoreSummary } from "@/lib/types";
import { CompLabel } from "@/components/CompLabel";

const METRIC_LABEL: Record<string, string> = {
  log_loss_1x2: "1X2 log loss", rps_1x2: "1X2 RPS", brier_1x2: "1X2 Brier",
  log_loss_ou25: "Over/under 2.5 log loss", log_loss_btts: "Both teams score log loss",
};
const FEW = 200; // below this, a mean score says little

const score = (s: MeanScore | undefined) =>
  s ? <><span className="num">{s.mean.toFixed(3)}</span>{s.lo !== null && s.hi !== null && <> <span className="num dim">[{s.lo.toFixed(3)}, {s.hi.toFixed(3)}]</span></>}</> : <span className="dim">—</span>;

/** The probability the forecast gave the 1X2 outcome that came in. */
const hitP = (m: PlayedMatch) => (m.outcome === "home" ? m.home_p : m.outcome === "draw" ? m.draw_p : m.away_p).p;

function Outcome({ m }: { m: PlayedMatch }) {
  const cells: [string, "home" | "draw" | "away", PlayedMatch["home_p"]][] = [
    ["Home", "home", m.home_p], ["Draw", "draw", m.draw_p], ["Away", "away", m.away_p],
  ];
  const g = positiveGaps({ home: m.home_p.p, draw: m.draw_p.p, away: m.away_p.p }, m.market);
  return (
    <>
      {cells.map(([label, key, p]) => (
        <div key={key} className={m.outcome === key ? "played-cell hit" : "played-cell"}>
          <ProbCell prob={p} label={label} compact odds gap={g[key]} won={m.outcome === key} mkt={mktOf(m.market, key)} />
        </div>
      ))}
    </>
  );
}

/** A yes/no market: the selection we rated above the market before kickoff (when it had a
 * price), else the one that came in; the cell is marked when the selection shown came in. */
function Side({ prob, hit, kind, m, name, ll }:
  { prob: PlayedMatch["over25"]; hit: boolean; kind: TwoWayKind; m: PlayedMatch; name: string; ll: number | null }) {
  if (!prob) return <span className="c dim played-side">—</span>;
  const won = hit ? "yes" : "no";
  const s = twoWaySide(kind, prob, m.market, won);
  const came = s.side === won;
  return (
    <div className={came ? "played-cell hit played-side" : "played-cell played-side"}
         title={`${name}: log loss ${ll?.toFixed(3) ?? "—"}`}>
      <ProbCell prob={s.prob} label={s.label} compact odds gap={s.gap} won={came} mkt={s.mkt} />
    </div>
  );
}

/** The bookmakers' de-margined 1X2 before kickoff, beside ours (evaluation only). */
function MarketLine({ m }: { m: PlayedMatch }) {
  const late = !m.market && m.late_market ? m.late_market : null;
  if (!m.market && !late) return <span className="dim played-comp">Market: no price before kickoff</span>;
  const k = (m.market ?? late)!;
  const upd = late?.late_published_at ? new Date(late.late_published_at).toISOString().slice(11, 16) : null;
  const title = late
    ? `fetched after kickoff: the bookmakers' last pre-match prices${upd ? `, updated ${upd} UTC` : ""}, margin removed, averaged over ${k.bookmakers} bookmakers; shown for comparison only, never scored or used for Edge or CLV`
    : `last price before kickoff, margin removed, averaged over ${k.bookmakers} bookmakers; 1X2 log loss ${k.scores.log_loss_1x2.toFixed(3)}`;
  return (
    <span className="dim played-comp" title={title}>
      <span className="nw">{late ? <>Market <span className="tier late-tag">late{upd && ` · ${upd} UTC`}</span> </> : "Market: "}<span className="num">{pct(k.home)}%</span> · <span className="num">{pct(k.draw)}%</span> · <span className="num">{pct(k.away)}%</span></span>
      {k.over25 !== null && <> · <span className="nw">over 2.5 <span className="num">{pct(k.over25)}%</span></span></>}
      {k.btts !== null && <> · <span className="nw">BTTS <span className="num">{pct(k.btts)}%</span></span></>}
    </span>
  );
}

const sign = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;

/** Market moved our way (D80: not closing-line value, which the Edge page measures): did the
 * market move towards our first forecast? */
function Toward({ c }: { c: ClvSummary | null }) {
  if (!c || c.toward === null) return <span className="dim">—</span>;
  return (
    <span title={`${c.n_moved} matches where the market moved, of ${c.n} with an opening and a later closing price`}>
      <span className="num">{pct(c.toward, 0)}%</span>
      {c.toward_lo !== null && c.toward_hi !== null && <> <span className="num dim">[{pct(c.toward_lo, 0)}, {pct(c.toward_hi, 0)}]</span></>}
      <span className="dim"> of {c.n_moved}</span>
    </span>
  );
}

function Closed({ c }: { c: ClvSummary | null }) {
  if (!c || c.closed === null) return <span className="dim">—</span>;
  const sure = c.closed_lo !== null && c.closed_hi !== null && (c.closed_lo > 0 || c.closed_hi < 0);
  return (
    <span className={sure ? (c.closed > 0 ? "better" : "worse") : undefined}>
      <span className="num">{sign(c.closed)}</span>
      {c.closed_lo !== null && c.closed_hi !== null && <> <span className="num dim">[{sign(c.closed_lo)}, {sign(c.closed_hi)}]</span></>}
    </span>
  );
}

/** Our scores against the bookmakers' on the same matches, paired by match. */
function MarketScores({ summary, decision }: { summary: ScoreSummary[]; decision: string }) {
  const rows = summary.filter((s) => s.vs_market.length > 0);
  if (!rows.length) return null;
  const keys = ["log_loss_1x2", "rps_1x2", "log_loss_ou25", "log_loss_btts"];
  const diff = (s: MeanScore | undefined) => {
    if (!s) return <span className="dim">—</span>;
    const sure = s.lo !== null && s.hi !== null && (s.hi < 0 || s.lo > 0);
    return (
      <span className={sure ? (s.mean < 0 ? "better" : "worse") : undefined}>
        <span className="num">{s.mean >= 0 ? "+" : ""}{s.mean.toFixed(3)}</span>
        {s.lo !== null && s.hi !== null && <> <span className="num dim">[{s.lo >= 0 ? "+" : ""}{s.lo.toFixed(3)}, {s.hi >= 0 ? "+" : ""}{s.hi.toFixed(3)}]</span></>}
      </span>
    );
  };
  return (
    <section className="panel">
      <h2>Against the market</h2>
      <p className="note">
        Each match at {decisionText(decision)}: the bookmakers&apos; prices, margin removed, averaged over the bookmakers quoting
        the whole market, scored on the same matches. Ours minus the market&apos;s, paired by match, with its 95% interval: below zero means our forecast
        scored better. The last two columns ask whether the market moved our way between our first forecast and kickoff. That is
        not closing-line value (the odds we could have taken against the close), which the Edge page measures. For evaluation
        only: odds are never a model input.
      </p>
      <div className="table-wrap">
        <table className="scores">
          <thead>
            <tr><th>Segment</th><th className="num">Priced</th>
              {keys.map((k) => <th key={k}>{METRIC_LABEL[k]}: market · ours − market</th>)}
              <th title="Between our first forecast and kickoff, the share of matches where the market moved towards our forecast (of those where it moved), with its 95% interval">Market moved our way</th>
              <th title="The share of our disagreement with the market that it closed by kickoff, sum(d·m)/sum(d·d), with a bootstrap 95% interval: 0 is no information, 1 is all the way">Disagreement closed</th></tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.competition_id ?? s.segment}>
                <td>{s.segment === "all" ? "All" : <CompLabel country={s.country} name={s.segment} tier={s.tier} />}</td>
                <td className="num">{s.vs_market[0]?.n ?? 0} <span className="dim">of {s.n}</span></td>
                {keys.map((k) => {
                  const mk = s.market_scores.find((x) => x.metric === k);
                  return <td key={k}>{mk ? <span className="num">{mk.mean.toFixed(3)}</span> : "—"} · {diff(s.vs_market.find((x) => x.metric === k))}</td>;
                })}
                <td><Toward c={s.clv} /></td>
                <td><Closed c={s.clv} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** How each side's projected lineup (as of kickoff - 24 h) did: starters, bench, formation. */
function LineupLine({ m }: { m: PlayedMatch }) {
  const xs = [m.home_lineup, m.away_lineup];
  if (!xs.some(Boolean)) return null;
  const xi = xs.map((x) => (x ? `${x.xi_hits}` : "–")).join(" · ");
  const bench = xs.map((x) => (x ? `${x.bench_hits}/${x.bench_n}` : "–")).join(" · ");
  const shape = xs.map((x) => (x?.formation_top === null || !x ? "–" : x.formation_top ? "✓" : "✗")).join(" ");
  return (
    <span className="dim played-comp" title="projected lineup as of kickoff − 24 h, home · away: starters who started of 11, projected bench named on the bench, formation was P3-c's top pick">
      Lineups: XI <span className="num">{xi}</span> of 11 · bench <span className="num">{bench}</span>
      {xs.some((x) => x?.formation_top !== null && x !== null) && <> · shape <span className="num">{shape}</span></>}
    </span>
  );
}

function LineupScores({ summary }: { summary: ScoreSummary[] }) {
  const rows = summary.filter((s) => s.lineup);
  return (
    <section className="panel">
      <h2>Projected lineups</h2>
      <p className="note">
        The stored projection as of kickoff − 24 h against the announced lineup, per team-match. Players the injury feed lists as out
        are kept out of the projected XI; the P3-b column is its own top XI without that rule. Positions compare the pitch shown (the
        projected XI placed in the last lineup in the projected formation) with that last lineup unchanged, where the league&apos;s grid
        is positional and the announced formation is the pitch&apos;s. Reported, not a verdict: projections start on 20 November.
      </p>
      <div className="table-wrap">
        <table className="scores">
          <thead>
            <tr><th>Segment</th><th className="num">Team-matches</th><th>XI started, of 11</th><th>P3-b top XI, of 11</th>
              <th>Bench named on the bench</th><th>Formation top pick</th>
              <th title="share of the 11 positions whose player started there; positional leagues, announced formation as the pitch's">Positions right: pitch · last lineup</th></tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const l = s.lineup!;
              return (
                <tr key={s.competition_id ?? s.segment}>
                  <td>{s.segment === "all" ? "All" : <CompLabel country={s.country} name={s.segment} tier={s.tier} />}</td>
                  <td className="num">{l.n}</td>
                  <td className="num">{l.xi_mean.toFixed(2)}</td>
                  <td className="num">{l.xi_raw_mean.toFixed(2)}</td>
                  <td className="num">{l.bench_n > 0 ? `${pct(l.bench_hits / l.bench_n, 0)}%` : "—"} <span className="dim">({l.bench_hits}/{l.bench_n})</span></td>
                  <td className="num">{l.formation_top !== null ? `${pct(l.formation_top, 0)}%` : "—"} <span className="dim">(n {l.n_formation})</span></td>
                  <td className="num">{l.slot_acc !== null && l.slot_acc_last !== null
                    ? <>{pct(l.slot_acc, 0)}% · {pct(l.slot_acc_last, 0)}%</> : "—"} <span className="dim">(n {l.n_slot})</span></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** D81 Part 2: the chosen group's markets scored on these matches, ours alone (the bets and
 * edge pages set them against the market): mean log loss per match with its 95% interval.
 * Left out: correct score and HT/FT (only their likeliest few are sent), a half-time market
 * without a half-time score, draw no bet on a draw (void). Double chance: its three binary
 * log losses averaged (its selections overlap). */
const halfScore = (m: PlayedMatch): [number, number] | null =>
  m.home_goals_ht != null && m.away_goals_ht != null ? [m.home_goals_ht, m.away_goals_ht] : null;

function GroupScores({ matches, group }: { matches: PlayedMatch[]; group: string }) {
  const by = new Map<string, number[]>();
  for (const m of matches) {
    const markets = new Map<string, NonNullable<PlayedMatch["extra"]>>();
    for (const x of m.extra ?? []) {
      const k = `${x.market}|${x.line ?? ""}`;
      markets.set(k, [...(markets.get(k) ?? []), x]);
    }
    for (const [k, xs] of markets) {
      const mk = xs[0].market;
      const ht = halfScore(m);
      if (["HTFT", "SCORE"].includes(mk) || (["HT1X2", "HTOU"].includes(mk) && !ht)) continue;
      if (mk === "DNB" && m.home_goals === m.away_goals) continue;
      const p = (q: number) => Math.min(Math.max(q, 1e-12), 1);
      let ll: number;
      if (mk === "DC") {
        ll = xs.reduce((a, x) => a - Math.log(cameIn(x, m.home_goals, m.away_goals, ht) ? p(x.prob.p) : p(1 - x.prob.p)), 0) / xs.length;
      } else {
        const hit = xs.find((x) => cameIn(x, m.home_goals, m.away_goals, ht));
        if (!hit) continue;
        ll = -Math.log(p(hit.prob.p));
      }
      by.set(k, [...(by.get(k) ?? []), ll]);
    }
  }
  if (by.size === 0) return null;
  const rows = [...by.entries()].map(([k, xs]) => {
    const [mk, line] = k.split("|");
    const n = xs.length, mean = xs.reduce((a, b) => a + b, 0) / n;
    const sd = n > 1 ? Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : null;
    const half = sd === null ? null : (1.96 * sd) / Math.sqrt(n);
    return { k, label: `${MARKET_LABEL[mk] ?? mk}${lineLabel(mk, line === "" ? null : Number(line))}`, n, mean, half };
  });
  return (
    <section className="panel">
      <h2>{GROUPS.find(([g]) => g === group)?.[1]}: scores so far</h2>
      <p className="note">
        Mean log loss per match, ours, with its 95% interval (lower is better); half-time markets on the half-time score.
        Correct score and HT/FT aren&apos;t scored here (only their likeliest few are sent). Against the bookmakers: the bets
        and edge pages, under the same market switcher.
      </p>
      <div className="table-wrap">
        <table className="scores">
          <thead><tr><th>Market</th><th className="num">n</th><th>Log loss [95%]</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.k}><td>{r.label}</td><td className="num">{r.n}</td>
                <td><span className="num">{r.mean.toFixed(3)}</span>{r.half !== null && <span className="num dim"> [{(r.mean - r.half).toFixed(3)}, {(r.mean + r.half).toFixed(3)}]</span>}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** Tier order within a country (as the bets page): numbered tiers, then cups, then the rest. */
const tierRank = (tier: string) =>
  /^\d+$/.test(tier) ? Number(tier) : tier === "cup" ? 50 : tier === "national" ? 90 : 99;

type Settle = "mean" | "best";

/** Finished matches against the forecast published before kickoff (no reconstructions). */
export default function Played() {
  // default: today (owner, 2026-12-20); clear the dates for every played match
  const today = useMemo(() => new Date(), []);
  const [from, setFrom] = useState(localDay(today));
  const [to, setTo] = useState(localDay(today));
  // the bets page's filters (owner, 2026-11-30): match filters, and selection filters that keep
  // the matches with a selection above the market meeting them
  const [markets, setMarkets] = useState<string[]>([]);
  const [selections, setSelections] = useState<string[]>([]);
  const [countries_, setCountries] = useState<string[]>([]);
  const [leaguesSel, setLeagues] = useState<string[]>([]);
  const [level, setLevel] = useState("");
  const [model, setModel] = useState("");
  const [gapMin, setGapMin] = useState("");
  const [gapMax, setGapMax] = useState("");
  const [oddsMin, setOddsMin] = useState("");
  const [oddsMax, setOddsMax] = useState("");
  const [settle, setSettle] = useState<Settle>("mean");
  const [decision, setDecision] = useState("");
  const [mgroup, setMgroup] = useState("main"); // D81 Part 2: the market switcher

  // Filters live in the page address too (as the bets page), read once after the first render.
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const list = (k: string) => (q.get(k) ?? "").split(",").filter(Boolean);
    if (q.has("from")) setFrom(q.get("from") ?? "");
    if (q.has("to")) setTo(q.get("to") ?? "");
    setMarkets(list("market")); setSelections(list("selection"));
    setCountries(list("country")); setLeagues(list("competition"));
    setLevel(q.get("level") ?? ""); setModel(q.get("model") ?? "");
    setGapMin(q.get("gap_min") ?? ""); setGapMax(q.get("gap_max") ?? "");
    setOddsMin(q.get("odds_min") ?? ""); setOddsMax(q.get("odds_max") ?? "");
    setSettle(q.get("settle") === "best" ? "best" : "mean");
    setDecision(DECISIONS.some(([k]) => k && k === q.get("decision")) ? q.get("decision")! : "");
    const g = q.get("markets");
    setMgroup(g && GROUP_KEYS.includes(g) ? g : "main");
    setReady(true);
  }, []);
  useEffect(() => {
    if (!ready) return;
    const q = new URLSearchParams();
    const put = (k: string, v: string | string[]) => {
      const x = Array.isArray(v) ? v.join(",") : v;
      if (x) q.set(k, x);
    };
    if (decision) q.set("decision", decision);
    if (mgroup !== "main") q.set("markets", mgroup);
    q.set("from", from); q.set("to", to); // kept even when cleared, so a cleared date stays cleared
    put("market", markets); put("selection", selections); put("country", countries_); put("competition", leaguesSel);
    put("level", level); put("model", model); put("gap_min", gapMin); put("gap_max", gapMax);
    put("odds_min", oddsMin); put("odds_max", oddsMax);
    if (settle === "best") q.set("settle", "best");
    window.history.replaceState(null, "", `?${q.toString()}`);
  }, [ready, from, to, markets, selections, countries_, leaguesSel, level, model, gapMin, gapMax, oddsMin, oddsMax, settle, decision, mgroup]);

  const all = useJson<PlayedList>("/api/played");
  const url = useMemo(() => {
    if (!ready) return null;
    const q = new URLSearchParams();
    for (const v of leaguesSel) q.append("competition_id", v);
    for (const v of countries_) q.append("country", v);
    for (const v of markets) q.append("market", v);
    for (const v of selections) q.append("selection", v);
    if (level) q.set("team_level", level);
    if (model) q.set("model", model);
    const num = (k: string, v: string) => { if (v.trim() !== "" && !Number.isNaN(Number(v))) q.set(k, v.trim()); };
    num("gap_min", gapMin); num("gap_max", gapMax); num("odds_min", oddsMin); num("odds_max", oddsMax);
    if (decision) q.set("milestone", decision);
    if (mgroup !== "main") q.set("markets", mgroup);
    if (settle === "best" && (oddsMin.trim() || oddsMax.trim())) q.set("settle", "best");
    if (from) q.set("start", new Date(`${from}T00:00:00`).toISOString());
    if (to) q.set("end", new Date(`${to}T23:59:59`).toISOString());
    return `/api/played?${q}`;
  }, [ready, leaguesSel, countries_, markets, selections, level, model, gapMin, gapMax, oddsMin, oddsMax, settle, from, to, decision, mgroup]);
  const { data, error, loading, reload, updated } = useJson<PlayedList>(url);
  const overall = data?.summary.find((s) => s.segment === "all");

  const every = useMemo(() => all.data?.matches ?? [], [all.data]);
  const countries = useMemo(() => [...new Set(every.map((m) => m.country).filter(Boolean))].sort(), [every]);
  const leagues = useMemo(() => {
    const seen = new Map<number, PlayedMatch>();
    for (const m of every) if (!countries_.length || countries_.includes(m.country)) seen.set(m.competition_id, m);
    return [...seen.values()].sort((a, b) => a.country.localeCompare(b.country)
      || tierRank(a.competition_tier) - tierRank(b.competition_tier) || a.competition.localeCompare(b.competition));
  }, [every, countries_]);
  const levels = useMemo(() => [...new Set(every.map((m) => m.team_level))].sort(), [every]);
  const oddsRange = [oddsMin, oddsMax].some((v) => v.trim() !== "");
  const bySelection = markets.length > 0 || selections.length > 0 || [gapMin, gapMax, oddsMin, oddsMax].some((v) => v.trim() !== "");
  const reset = () => {
    setFrom(localDay(today)); setTo(localDay(today));
    setMarkets([]); setSelections([]); setCountries([]); setLeagues([]); setLevel(""); setModel("");
    setGapMin(""); setGapMax(""); setOddsMin(""); setOddsMax(""); setSettle("mean"); setDecision(""); setMgroup("main");
  };

  return (
    <div className="browser">
      <div className="filters panel">
        <label>Markets <MarketSwitch value={mgroup} onChange={setMgroup} /></label>
        <label title={DECISION_HELP}>Decision at
          <select value={decision} onChange={(e) => setDecision(e.target.value)}>
            {DECISIONS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <label>From <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></label>
        <label>To <input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></label>
        <MultiSelect label="Market" value={markets}
          options={Object.entries(BET_MARKETS).map(([k, v]) => ({ value: k, label: v }))}
          onChange={(v) => {
            setMarkets(v);
            // keep only selections that belong to a chosen market
            setSelections((sel) => sel.filter((x) => !v.length || v.includes(BET_SELECTIONS[x][0])));
          }} />
        <MultiSelect label="Selection" value={selections} onChange={setSelections}
          options={Object.entries(BET_SELECTIONS).filter(([, [m]]) => !markets.length || markets.includes(m))
            .map(([k, [m, v]]) => ({ value: k, label: v, group: BET_MARKETS[m] }))} />
        <MultiSelect label="Country" value={countries_}
          options={countries.map((c) => ({ value: c, label: c }))}
          onChange={(v) => {
            setCountries(v);
            // keep only competitions in a chosen country
            setLeagues((ls) => ls.filter((id) => !v.length || every.some((m) => String(m.competition_id) === id && v.includes(m.country))));
          }} />
        <MultiSelect label="Competition" value={leaguesSel} onChange={setLeagues}
          options={leagues.map((m) => ({ value: String(m.competition_id), label: `${m.competition} (${tierLabel(m.competition_tier)})`, group: m.country }))} />
        <label>Team level
          <select value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="">All</option>
            {levels.map((l) => <option key={l} value={l}>{l}</option>)}
          </select>
        </label>
        <label title="Full model: forecasts with an interval. Baseline: the C2 leagues' point forecasts (D54).">Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">All</option><option value="full">Full model</option><option value="point">Baseline</option>
          </select>
        </label>
        <label title="Keep matches with a selection we rated this far above the market (ours minus the market, margin removed, in percentage points)">Gap pts
          <span className="range">
            <input type="number" inputMode="decimal" min={0} step={0.5} placeholder="min" value={gapMin} onChange={(e) => setGapMin(e.target.value)} />
            <input type="number" inputMode="decimal" min={0} step={0.5} placeholder="max" value={gapMax} onChange={(e) => setGapMax(e.target.value)} />
          </span>
        </label>
        <label title="Keep matches with a selection above the market at these decimal odds, as quoted">Odds
          <span className="range">
            <input type="number" inputMode="decimal" min={1} step={0.1} placeholder="min" value={oddsMin} onChange={(e) => setOddsMin(e.target.value)} />
            <input type="number" inputMode="decimal" min={1} step={0.1} placeholder="max" value={oddsMax} onChange={(e) => setOddsMax(e.target.value)} />
          </span>
        </label>
        <label title={oddsRange
          ? "Which price the odds range reads: the bookmakers' average or the best quoted, the last before kickoff. Only the odds range uses it; the scores and the market comparison read the margin-free market."
          : "Enter an odds range first: this only picks which price the odds range reads."}>Odds range reads
          <span className="seg seg-inline" role="group" aria-label="Price the odds range reads">
            <button type="button" aria-pressed={settle === "mean"} disabled={!oddsRange} onClick={() => setSettle("mean")}>Average</button>
            <button type="button" aria-pressed={settle === "best"} disabled={!oddsRange} onClick={() => setSettle("best")}>Best</button>
          </span>
        </label>
        <button type="button" className="reset" onClick={reset}>Reset</button>
        <span className="refresh">
          <button type="button" className="reset" onClick={reload} disabled={loading}
                  title="Fetch the played matches again, keeping every filter">
            <span aria-hidden>↻</span> {loading && data ? "Refreshing…" : "Refresh"}
          </button>
          {updated && (
            <span className="refresh-time" title={`Data fetched ${updated.toLocaleString()}`}>
              Updated {updated.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}
            </span>
          )}
        </span>
        <span className="filter-note">
          Only forecasts published before kickoff. Lower scores are better. @ fair decimal odds 1/p.
          {bySelection && " Market, selection, gap and odds keep the matches with a selection above the market that meets them, as on the bets page."}
        </span>
      </div>
      {error && <div className="panel error">Could not load played matches: {error}. Is the API running on 127.0.0.1:8000?</div>}
      {loading && !data && <div className="panel dim">Loading played matches…</div>}
      {!loading && data && data.matches.length === 0 && (all.data?.matches.length ?? 0) > 0 && (
        <div className="panel dim">
          No forecast match finished {from && from === to ? <>on {from}</> : from || to ? <>between {from || "the start"} and {to || "now"}</> : "in this selection"}.
          {" "}Widen the dates, or{" "}
          <button type="button" className="linkish" onClick={() => {
            const y = new Date(`${from || localDay(today)}T12:00:00`);
            y.setDate(y.getDate() - 1);
            setFrom(localDay(y)); setTo(localDay(y));
          }}>show the day before</button>, or clear them for every played match.
        </div>
      )}
      {data && data.matches.length === 0 && all.data && all.data.matches.length === 0 && (
        <div className="panel dim">
          No forecast match has been played yet.
          {data.forecasts_since && <> Forecasting began on {dateLocal(data.forecasts_since)}; </>}
          results appear here as the first forecast matches finish (from 21 November).
        </div>
      )}
      {data && overall && (
        <section className="panel">
          <h2>Scores so far</h2>
          <p className="note">
            Mean per match with its 95% interval. A uniform 1X2 forecast (1/3 each) scores a log loss of{" "}
            <span className="num">{data.uniform_log_loss_1x2.toFixed(3)}</span>.
            {overall.n < FEW && <> With {overall.n} matches the intervals are wide: read these as a first look, not a verdict.</>}
          </p>
          <div className="table-wrap">
            <table className="scores">
              <thead>
                <tr><th>Segment</th><th className="num">n</th>
                  {Object.keys(METRIC_LABEL).map((k) => <th key={k}>{METRIC_LABEL[k]}</th>)}</tr>
              </thead>
              <tbody>
                {data.summary.map((s) => (
                  <tr key={s.competition_id ?? s.segment}>
                    <td>{s.segment === "all" ? "All" : <CompLabel country={s.country} name={s.segment} tier={s.tier} />}</td><td className="num">{s.n}</td>
                    {Object.keys(METRIC_LABEL).map((k) => <td key={k}>{score(s.scores.find((x) => x.metric === k))}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {data && overall && <MarketScores summary={data.summary} decision={decision} />}
      {data && overall && mgroup !== "main" && <GroupScores matches={data.matches} group={mgroup} />}
      {data && overall && (data.reliability.length > 0 || data.trend.length > 0) && (
        <section className="panel">
          <h2>Calibration and trend</h2>
          <p className="note">
            Left: when we gave an outcome a probability, how often it happened (home, draw and away pooled).
            Right: the running 1X2 log loss gap to the market as matches are added, from the tenth match on.
            {overall.n < FEW && <> With {overall.n} matches both are a first look.</>}
          </p>
          <div className="charts">
            {data.reliability.length > 0 && <Reliability bins={data.reliability} />}
            {data.trend.length > 0 && <GapTrend points={data.trend} />}
          </div>
        </section>
      )}
      {data && overall?.lineup && <LineupScores summary={data.summary} />}
      {data && data.matches.length > 0 && (
        <section className="panel">
          <h2>Matches</h2>
          <p className="note">
            ▲ marks every selection we rated above the market before kickoff (ours minus the market, in percentage points; in 1X2
            that can be two). Goals 2.5 and BTTS show the selection above the market, or the one that came in when there was no
            price. A green cell came in, and a green ▲ ✓ is a marked selection that came in. mkt @ is the bookmakers&apos; average
            decimal odds before kickoff, margin included; hover for the best price. A comparison, not a betting signal.
          </p>
          <div className="played-head">
            <span>Kickoff</span><span>Match</span><span className="c">Result</span>
            {mgroup === "main" ? <><span className="pc">Home</span>
              <span className="pc">Draw</span><span className="pc">Away</span><span className="pc">Goals 2.5</span>
              <span className="pc">BTTS</span></> : <span className="group-head">{GROUPS.find(([k]) => k === mgroup)?.[1]}</span>}
            <span className="c">1X2 log loss</span>
          </div>
          {data.matches.map((m) => (
            <Link key={m.match_id} href={`/match/${m.match_id}`} className="played-row"
                  title={`${countryCode(m.country)} ${m.competition} (${tierLabel(m.competition_tier)}) · forecast ${m.milestone}, published ${kickoffLocal(m.generated_at)}`}>
              <span className="num kickoff">{kickoffLocal(m.kickoff)}</span>
              <span className="teams">{m.home} <span className="dim">v</span> {m.away}<span className="dim played-comp"> · <CompLabel country={m.country} name={m.competition} tier={m.competition_tier} /></span>
                <MarketLine m={m} />
                <LineupLine m={m} /></span>
              <span className="num c result">{m.home_goals}–{m.away_goals}</span>
              {mgroup === "main" ? <>
                <Outcome m={m} />
                <Side prob={m.over25} hit={m.home_goals + m.away_goals > 2.5} kind="ou" m={m} name="Over/under 2.5"
                      ll={m.scores.log_loss_ou25} />
                <Side prob={m.btts} hit={m.home_goals > 0 && m.away_goals > 0} kind="btts" m={m} name="Both teams score"
                      ll={m.scores.log_loss_btts} />
              </> : <GroupCells group={mgroup} sels={m.extra ?? []} result={{ home: m.home_goals, away: m.away_goals, ht: halfScore(m) }} />}
              <span className="num c ll">{m.scores.log_loss_1x2.toFixed(3)}
                <span className="dim played-pp"> p {pct(hitP(m))}% · @{fairOdds(hitP(m))}</span>
              </span>
            </Link>
          ))}
        </section>
      )}
    </div>
  );
}
