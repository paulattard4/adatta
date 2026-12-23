"use client";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { ProfitLine, type PLPoint } from "@/components/Charts";
import { GROUP_KEYS, GROUPS, MarketSwitch } from "@/components/MarketGroup";
import { MultiSelect } from "@/components/MultiSelect";
import { useJson } from "@/lib/fetch";
import { BET_MARKETS, BET_SELECTIONS, DECISION_HELP, DECISIONS, dateLocal, decisionText, kickoffLocal, pct, tierLabel, localDay } from "@/lib/format";
import type { Bet, BetList } from "@/lib/types";
import { CompLabel } from "@/components/CompLabel";

/** Every selection we rated above the market before kickoff (the dashboard's ▲), 1 unit
 * each at the bookmakers' odds as quoted, settled on the 90-minute score. */

const MARKETS: Record<string, string> = BET_MARKETS;
const SELECTIONS: Record<string, [string, string]> = BET_SELECTIONS;
// a switcher group's bet carries its own labels (adatta.sim.derived); the main three use these
const selLabel = (b: Bet) => b.label ?? SELECTIONS[b.selection]?.[1] ?? b.selection;
const mktLabel = (b: Bet) => b.market_label ?? MARKETS[b.market] ?? b.market;
// a group's selection filter names the market too: "over" alone would match every line
const selKey = (b: Bet) => (b.market_type ? `${b.market} ${b.selection}` : b.selection);
const TYPE_ORDER = ["OU", "HT1X2", "HTFT", "HTOU", "SCORE", "DC", "DNB", "AH", "EH", "TTH", "TTA", "CLEANH", "CLEANA"];
const byMarket = (a: Bet, b: Bet) =>
  TYPE_ORDER.indexOf(a.market_type ?? "") - TYPE_ORDER.indexOf(b.market_type ?? "") || (a.line ?? 0) - (b.line ?? 0);
const GAP_BANDS: [number, number, string][] = [[0, 2, "0–2"], [2, 5, "2–5"], [5, 10, "5–10"], [10, Infinity, "10+"]];
const ODDS_BANDS: [number, number, string][] = [[1, 1.5, "under 1.50"], [1.5, 2, "1.50–2.00"], [2, 3, "2.00–3.00"],
  [3, 5, "3.00–5.00"], [5, Infinity, "5.00+"]];
const PAGE = 100;

type Odds = "mean" | "best";
const price = (b: Bet, o: Odds) => (o === "best" ? b.odds_best : b.odds_mean);
const pl = (b: Bet, o: Odds) => (b.won === null ? 0 : b.won ? price(b, o) - 1 : -1); // a void returns the stake
const units = (v: number, d = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`;
const tone = (v: number) => (v > 0 ? "better" : v < 0 ? "worse" : "");

type Totals = {
  n: number; won: number; pl: number; roi: number; lo: number | null; hi: number | null;
  odds: number; ours: number; market: number; gap: number;
};

/** Flat 1-unit stakes: profit, return on stake with a 95% interval (the mean of per-bet
 * profit ± 1.96 sd/√n), and the win rate beside the rates we and the market implied. */
function totals(bets: Bet[], o: Odds): Totals {
  const n = bets.length;
  const xs = bets.map((b) => pl(b, o));
  const sum = xs.reduce((a, b) => a + b, 0);
  const mean = n ? sum / n : 0;
  const sd = n > 1 ? Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : null;
  const half = sd === null ? null : 1.96 * sd / Math.sqrt(n);
  const avg = (f: (b: Bet) => number) => (n ? bets.reduce((a, b) => a + f(b), 0) / n : 0);
  return {
    n, won: bets.filter((b) => b.won === true).length, pl: sum, roi: mean,
    lo: half === null ? null : mean - half, hi: half === null ? null : mean + half,
    odds: avg((b) => price(b, o)), ours: avg((b) => b.ours), market: avg((b) => b.market_p), gap: avg((b) => b.gap),
  };
}

function Roi({ t }: { t: Totals }) {
  return (
    <span className={tone(t.roi)}>
      <span className="num">{units(100 * t.roi, 1)}%</span>
      {t.lo !== null && t.hi !== null && <span className="num dim"> [{units(100 * t.lo, 1)}, {units(100 * t.hi, 1)}]</span>}
    </span>
  );
}

const GOALS_NOTE = "Our forecasts expect too few goals this season (Over 2.5 came in 57.7% against our 52.0% on 921 "
  + "club matches to 22 December), most in the leagues on the simpler model and the cups. That flatters draws, under 2.5 "
  + "and both teams score: no. The fix, a goal level that follows the season (D110), is in its live test, first read "
  + "after 2 March 2027 (O17); the mark goes when it is read.";

function GoalsMark() {
  return <span className="warn goals-mark" title={GOALS_NOTE} aria-label="flattered by too few expected goals"> ⚠</span>;
}

function Breakdown({ title, groups, odds, limit }:
  { title: string; groups: [string, Bet[]][]; odds: Odds; limit?: number }) {
  const [open, setOpen] = useState(false);
  const all = groups.filter(([, bs]) => bs.length > 0);
  if (all.length === 0) return null;
  const rows = limit && !open ? all.slice(0, limit) : all;
  return (
    <div className="table-wrap">
      <table className="scores bets-table breakdown-table">
        <thead>
          <tr>
            <th>{title}</th><th>Bets</th><th>Won</th>
            <th title="How often the selection came in, against the average probability we gave it and the market's (margin removed)">Win rate · ours · market</th>
            <th>Avg odds</th><th>P/L (units)</th><th title="Profit per unit staked, with its 95% interval">ROI [95%]</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([k, bs]) => {
            const t = totals(bs, odds);
            return (
              <tr key={k}>
                <td>{k}</td><td className="num">{t.n}</td><td className="num">{t.won}</td>
                <td className="num">{pct(t.won / t.n)}% <span className="dim">· {pct(t.ours)}% · {pct(t.market)}%</span></td>
                <td className="num">{t.odds.toFixed(2)}</td>
                <td className={`num ${tone(t.pl)}`}>{units(t.pl)}</td>
                <td><Roi t={t} /></td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {limit != null && all.length > limit && (
        <button type="button" className="more" onClick={() => setOpen(!open)}>
          {open ? `Show the latest ${limit}` : `Show all ${all.length}`}
        </button>
      )}
    </div>
  );
}

/** Tier order within a country: numbered tiers first (1, 2, ...), then cups, then the rest. */
const tierRank = (tier: string) =>
  /^\d+$/.test(tier) ? Number(tier) : tier === "cup" ? 50 : tier === "national" ? 90 : 99;
const byCountryTier = (a: Bet, b: Bet) =>
  a.country.localeCompare(b.country) || tierRank(a.tier) - tierRank(b.tier) || a.competition.localeCompare(b.competition);

/** A UTC day (the date filter's) as "Sat 28 Nov 2026". */
const dayLabel = (day: string) =>
  new Date(`${day}T12:00:00Z`).toLocaleDateString(undefined, {
    weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
  });

const group = (bets: Bet[], key: (b: Bet) => string, order?: string[]): [string, Bet[]][] => {
  const m = new Map<string, Bet[]>();
  for (const k of order ?? []) m.set(k, []);
  for (const b of bets) { const k = key(b); if (!m.has(k)) m.set(k, []); m.get(k)!.push(b); }
  return [...m.entries()];
};
const band = (v: number, bands: [number, number, string][]) => bands.find(([a, z]) => v >= a && v < z)?.[2] ?? "";

/** One bet a match, in the bets' own order: the biggest gap, then our higher probability. */
function biggestGaps(bets: Bet[]): Bet[] {
  const top = new Map<number, Bet>();
  for (const b of bets) {
    const t = top.get(b.match_id);
    if (!t || b.gap > t.gap || (b.gap === t.gap && b.ours > t.ours)) top.set(b.match_id, b);
  }
  return bets.filter((b) => top.get(b.match_id) === b);
}

const num = (s: string) => (s.trim() === "" ? null : Number(s));

export default function BetsPage() {
  const [decision, setDecision] = useState("");
  const [mgroup, setMgroup] = useState("main"); // D81: the market switcher
  const [ready, setReady] = useState(false);
  const apiQ = new URLSearchParams();
  if (decision) apiQ.set("milestone", decision);
  if (mgroup !== "main") apiQ.set("markets", mgroup);
  const { data, error, loading, reload, updated } = useJson<BetList>(
    ready ? `/api/bets${apiQ.size ? `?${apiQ}` : ""}` : null);
  // default: today (owner, 2026-12-20); clear the dates for every bet
  const [from, setFrom] = useState(() => localDay(new Date()));
  const [to, setTo] = useState(() => localDay(new Date()));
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
  const [odds, setOdds] = useState<Odds>("mean");
  const [oneEach, setOneEach] = useState(false); // each match's biggest gap only
  const [shown, setShown] = useState(PAGE);

  // The filters live in the page address too, so a reload, a bookmark or a shared link
  // keeps them. Read once after the first render (the server render has no address).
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
    setOdds(q.get("settle") === "best" ? "best" : "mean");
    setOneEach(q.get("pick") === "biggest");
    setDecision(DECISIONS.some(([k]) => k && k === q.get("decision")) ? q.get("decision")! : "");
    const g = q.get("markets");
    setMgroup(g && GROUP_KEYS.includes(g) ? g : "main");
    setReady(true);
  }, []);
  useEffect(() => {
    if (!ready) return;
    const q = new URLSearchParams();
    const put = (k: string, v: string | string[]) => {
      const s = Array.isArray(v) ? v.join(",") : v;
      if (s) q.set(k, s);
    };
    q.set("from", from); q.set("to", to); // kept even when cleared, so a cleared date stays cleared
    put("decision", decision); put("market", markets); put("selection", selections);
    put("country", countries_); put("competition", leaguesSel); put("level", level); put("model", model);
    put("gap_min", gapMin); put("gap_max", gapMax); put("odds_min", oddsMin); put("odds_max", oddsMax);
    if (odds === "best") q.set("settle", "best");
    if (oneEach) q.set("pick", "biggest");
    if (mgroup !== "main") q.set("markets", mgroup);
    const qs = q.toString();
    window.history.replaceState(null, "", qs ? `?${qs}` : window.location.pathname);
  }, [ready, from, to, markets, selections, countries_, leaguesSel, level, model, gapMin, gapMax,
      oddsMin, oddsMax, odds, oneEach, decision, mgroup]);

  const all = useMemo(() => data?.bets ?? [], [data]);
  const countries = useMemo(() => [...new Set(all.map((b) => b.country))].sort(), [all]);
  const leagues = useMemo(() => {
    const m = new Map<number, Bet>();
    for (const b of all) if (!countries_.length || countries_.includes(b.country)) m.set(b.competition_id, b);
    return [...m.values()].sort(byCountryTier);
  }, [all, countries_]);
  const levels = useMemo(() => [...new Set(all.map((b) => b.team_level))].sort(), [all]);
  // the market and selection filters' options: the main three's, or the group's as found
  const mktOptions = useMemo((): [string, string][] => {
    if (mgroup === "main") return Object.entries(MARKETS);
    const m = new Map<string, Bet>();
    for (const b of all) if (!m.has(b.market)) m.set(b.market, b);
    return [...m.values()].sort(byMarket).map((b) => [b.market, mktLabel(b)]);
  }, [all, mgroup]);
  const selOptions = useMemo((): [string, string, string][] => { // key, market, label
    if (mgroup === "main") return Object.entries(SELECTIONS).map(([k, [m, v]]) => [k, m, v]);
    const m = new Map<string, Bet>();
    for (const b of all) if (!m.has(selKey(b))) m.set(selKey(b), b);
    const order = new Map(mktOptions.map(([k], i) => [k, i]));
    return [...m.values()].sort((a, b) => (order.get(a.market) ?? 0) - (order.get(b.market) ?? 0))
      .map((b) => [selKey(b), b.market, selLabel(b)]);
  }, [all, mgroup, mktOptions]);
  const mktOf = useMemo(() => new Map(selOptions.map(([k, m]) => [k, m])), [selOptions]);

  const bets = useMemo(() => {
    const gl = num(gapMin), gh = num(gapMax), ol = num(oddsMin), oh = num(oddsMax);
    const left = all.filter((b) => {
      const day = localDay(new Date(b.kickoff));
      const o = price(b, odds);
      return (!from || day >= from) && (!to || day <= to)
        && (!markets.length || markets.includes(b.market))
        && (!selections.length || selections.includes(selKey(b)))
        && (!countries_.length || countries_.includes(b.country))
        && (!leaguesSel.length || leaguesSel.includes(String(b.competition_id)))
        && (!level || b.team_level === level)
        && (!model || (model === "point") === b.point)
        && (gl === null || 100 * b.gap >= gl) && (gh === null || 100 * b.gap <= gh)
        && (ol === null || o >= ol) && (oh === null || o <= oh);
    });
    return oneEach ? biggestGaps(left) : left;
  }, [all, from, to, markets, selections, countries_, leaguesSel, level, model, gapMin, gapMax, oddsMin, oddsMax, odds, oneEach]);

  const t = useMemo(() => totals(bets, odds), [bets, odds]);
  const curve = useMemo(() => {
    let run = 0;
    return bets.map((b, i): PLPoint => {
      run += pl(b, odds);
      return {
        n: i + 1, total: run, label: dateLocal(b.kickoff),
        detail: `${dateLocal(b.kickoff)} ${b.home} v ${b.away}, ${selLabel(b)} @${price(b, odds).toFixed(2)} ${b.won === null ? "void" : b.won ? "won" : "lost"}`,
      };
    });
  }, [bets, odds]);
  const latest = useMemo(() => bets.slice().reverse(), [bets]);
  const reset = () => {
    setFrom(localDay(new Date())); setTo(localDay(new Date())); setMarkets([]); setSelections([]); setCountries([]); setLeagues([]); setLevel(""); setModel("");
    setGapMin(""); setGapMax(""); setOddsMin(""); setOddsMax(""); setShown(PAGE); setDecision(""); setMgroup("main");
    setOneEach(false);
  };
  const switchGroup = (g: string) => { setMgroup(g); setMarkets([]); setSelections([]); setShown(PAGE); };

  return (
    <div>
      <div className="filters panel">
        <label>Markets <MarketSwitch value={mgroup} onChange={switchGroup} /></label>
        <label title={DECISION_HELP}>Decision at
          <select value={decision} onChange={(e) => setDecision(e.target.value)}>
            {DECISIONS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <label>From <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></label>
        <label>To <input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></label>
        <MultiSelect label="Market" value={markets}
          options={mktOptions.map(([k, v]) => ({ value: k, label: v }))}
          onChange={(v) => {
            setMarkets(v);
            // keep only selections that belong to a chosen market
            setSelections((sel) => sel.filter((x) => !v.length || v.includes(mktOf.get(x) ?? "")));
          }} />
        <MultiSelect label="Selection" value={selections} onChange={setSelections}
          options={selOptions.filter(([, m]) => !markets.length || markets.includes(m))
            .map(([k, m, v]) => ({ value: k, label: v, group: mktOptions.find(([x]) => x === m)?.[1] ?? m }))} />
        <MultiSelect label="Country" value={countries_}
          options={countries.map((c) => ({ value: c, label: c }))}
          onChange={(v) => {
            setCountries(v);
            // keep only competitions in a chosen country
            setLeagues((ls) => ls.filter((id) => !v.length || all.some((b) => String(b.competition_id) === id && v.includes(b.country))));
          }} />
        <MultiSelect label="Competition" value={leaguesSel} onChange={setLeagues}
          options={leagues.map((b) => ({ value: String(b.competition_id), label: `${b.competition} (${tierLabel(b.tier)})`, group: b.country }))} />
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
        <label title="Our probability minus the market's (margin removed), in percentage points">Gap pts
          <span className="range">
            <input type="number" inputMode="decimal" min={0} step={0.5} placeholder="min" value={gapMin} onChange={(e) => setGapMin(e.target.value)} />
            <input type="number" inputMode="decimal" min={0} step={0.5} placeholder="max" value={gapMax} onChange={(e) => setGapMax(e.target.value)} />
          </span>
        </label>
        <label title="The bookmakers' decimal odds as quoted">Odds
          <span className="range">
            <input type="number" inputMode="decimal" min={1} step={0.1} placeholder="min" value={oddsMin} onChange={(e) => setOddsMin(e.target.value)} />
            <input type="number" inputMode="decimal" min={1} step={0.1} placeholder="max" value={oddsMax} onChange={(e) => setOddsMax(e.target.value)} />
          </span>
        </label>
        <label>Each match
          <span className="seg seg-inline" role="group" aria-label="Bets on each match">
            <button type="button" aria-pressed={!oneEach} onClick={() => { setOneEach(false); setShown(PAGE); }}
                    title="Every selection we rated above the market">Every gap</button>
            <button type="button" aria-pressed={oneEach} onClick={() => { setOneEach(true); setShown(PAGE); }}
                    title="One bet a match: the selection with the biggest gap among those the other filters leave">Biggest gap</button>
          </span>
        </label>
        <label>Settle at
          <span className="seg seg-inline" role="group" aria-label="Odds to settle at">
            <button type="button" aria-pressed={odds === "mean"} onClick={() => setOdds("mean")}
                    title="The bookmakers' average odds as quoted, the last before kickoff">Average</button>
            <button type="button" aria-pressed={odds === "best"} onClick={() => setOdds("best")}
                    title="The best quoted odds, the last before kickoff: an upper bound, as one account rarely gets every best price">Best</button>
          </span>
        </label>
        <button type="button" className="reset" onClick={reset}>Reset</button>
        <span className="refresh">
          <button type="button" className="reset" onClick={reload} disabled={loading}
                  title="Fetch the bets again, keeping every filter">
            <span aria-hidden>↻</span> {loading && data ? "Refreshing…" : "Refresh"}
          </button>
          {updated && (
            <span className="refresh-time" title={`Data fetched ${updated.toLocaleString()}`}>
              Updated {updated.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}
            </span>
          )}
        </span>
      </div>

      {error && <div className="panel error">Could not load bets: {error}. Is the API running on 127.0.0.1:8000?</div>}
      {loading && !data && <div className="panel dim">Loading bets…</div>}

      {data && (
        <section className="panel">
          <h2>Selections above the market</h2>
          <p className="note">
            {oneEach ? "One bet a match: the selection we rated furthest above the market" : "Every selection we rated above the market"} (ours minus the market with its margin removed: the ▲ on the other pages)
            at {decisionText(decision)}: 1 unit each at the bookmakers&apos; odds as quoted (never de-margined), settled on the
            90-minute score. {mgroup === "main" ? "1X2, over/under 2.5 and both teams score"
              : <>{GROUPS.find(([k]) => k === mgroup)?.[1]}: {oneEach ? "chosen from every selection" : "every selection"} we forecast, against the bookmakers&apos; consensus
                in the odds summary (D81); half-time markets settle on the half-time score, and draw no bet on a draw is void
                (the stake returned)</>}; odds were first captured in November 2026, so samples are small: read the intervals.
          </p>
          {data.goals_caution && bets.some((b) => b.goals_caution) && (
            <p className="note"><GoalsMark /> {GOALS_NOTE}</p>
          )}
          {t.n === 0 ? <p className="dim">No bets match these filters{from && from === to ? (from === localDay(new Date()) ? " today (a bet is listed once its match is played)" : ` on ${from}`) : ""}. Widen the dates or clear a filter to see more.</p> : (
            <>
              <div className="tiles">
                <div className="tile"><span className="tile-label">Bets</span><span className="num tile-value">{t.n}</span>
                  <span className="dim small">{new Set(bets.map((b) => b.match_id)).size} matches</span></div>
                <div className="tile"><span className="tile-label">Won</span><span className="num tile-value">{t.won}</span>
                  <span className="dim small">{pct(t.won / t.n)}% (ours {pct(t.ours)}%, market {pct(t.market)}%)</span></div>
                <div className="tile"><span className="tile-label">Profit / loss</span>
                  <span className={`num tile-value ${tone(t.pl)}`}>{units(t.pl)}</span>
                  <span className="dim small">units, {t.n} staked</span></div>
                <div className="tile"><span className="tile-label">ROI</span>
                  <span className={`num tile-value ${tone(t.roi)}`}>{units(100 * t.roi, 1)}%</span>
                  <span className="dim small">{t.lo !== null && t.hi !== null
                    ? <>95% interval <span className="num">{units(100 * t.lo, 1)}% to {units(100 * t.hi, 1)}%</span></>
                    : "per unit staked"}</span></div>
                <div className="tile"><span className="tile-label">Avg odds</span><span className="num tile-value">{t.odds.toFixed(2)}</span>
                  <span className="dim small">{odds === "best" ? "best" : "average"} quoted</span></div>
                <div className="tile"><span className="tile-label">Avg gap</span><span className="num tile-value">+{(100 * t.gap).toFixed(1)}</span>
                  <span className="dim small">points above the market</span></div>
              </div>
              <ProfitLine points={curve} />
            </>
          )}
        </section>
      )}

      {data && t.n > 0 && (
        <section className="panel">
          <h2>Breakdown</h2>
          <div className="breakdowns">
            {mgroup !== "main" && <Breakdown title="Market" odds={odds}
                       groups={group(bets, mktLabel, mktOptions.map(([, v]) => v))} />}
            <Breakdown title="Selection" odds={odds} limit={mgroup === "main" ? undefined : 20}
                       groups={group(bets, selLabel, selOptions.map(([, , v]) => v))} />
            <Breakdown title="Competition" odds={odds}
                       groups={group([...bets].sort(byCountryTier), (b) => `${b.country} · ${b.competition} (${tierLabel(b.tier)})`)} />
            <Breakdown title="Gap (pts)" odds={odds} groups={group(bets, (b) => band(100 * b.gap, GAP_BANDS), GAP_BANDS.map((x) => x[2]))} />
            <Breakdown title="Odds" odds={odds} groups={group(bets, (b) => band(price(b, odds), ODDS_BANDS), ODDS_BANDS.map((x) => x[2]))} />
            <Breakdown title="Date (UTC)" odds={odds} limit={14}
                       groups={group([...bets].sort((a, b) => b.kickoff.localeCompare(a.kickoff)), (b) => dayLabel(b.kickoff.slice(0, 10)))} />
          </div>
        </section>
      )}

      {data && t.n > 0 && (
        <section className="panel">
          <h2>Bets <span className="dim small">latest first</span></h2>
          <div className="table-wrap">
            <table className="scores bets-table bet-list">
              <thead>
                <tr><th>Kickoff</th><th>Match</th><th>Result</th><th>Selection</th><th>Ours · market</th><th>Gap</th>
                  <th>Odds avg · best</th><th>P/L</th></tr>
              </thead>
              <tbody>
                {latest.slice(0, shown).map((b) => (
                  <tr key={`${b.match_id}-${b.market}-${b.selection}`}>
                    <td className="num">{kickoffLocal(b.kickoff)}</td>
                    <td><Link href={`/match/${b.match_id}`}>{b.home} v {b.away}</Link>
                      <span className="dim"> · <CompLabel country={b.country} name={b.competition} tier={b.tier} /></span></td>
                    <td className="num">{b.home_goals}–{b.away_goals}</td>
                    <td className={b.won ? "won-cell" : ""}>{selLabel(b)}{b.won && " ✓"}{b.won === null && <span className="dim"> void</span>}{b.goals_caution && <GoalsMark />}</td>
                    <td className="num">{pct(b.ours)}% · {pct(b.market_p)}%</td>
                    <td className="num">+{(100 * b.gap).toFixed(1)}</td>
                    <td className="num" title={`${b.bookmakers} bookmaker${b.bookmakers === 1 ? "" : "s"}`}>{b.odds_mean.toFixed(2)} · {b.odds_best.toFixed(2)}</td>
                    <td className={`num ${tone(pl(b, odds))}`}>{units(pl(b, odds))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {shown < latest.length && (
            <button type="button" className="more" onClick={() => setShown(shown + PAGE)}>
              Show {Math.min(PAGE, latest.length - shown)} more of {latest.length - shown}
            </button>
          )}
        </section>
      )}
    </div>
  );
}
