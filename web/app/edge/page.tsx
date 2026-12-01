"use client";
import { useEffect, useMemo, useState } from "react";
import { ClvTrend, EvHistogram } from "@/components/Charts";
import { MultiSelect } from "@/components/MultiSelect";
import { useJson } from "@/lib/fetch";
import { GROUP_KEYS, MarketSwitch } from "@/components/MarketGroup";
import { dateLocal } from "@/lib/format";
import type { EdgeInterval, EdgeSummary, EdgeTest, EdgeView } from "@/lib/types";

/** Edge analytics (§16.4, D80): the selections we rate above the bookmakers (EV > 0 at the
 * decision odds), judged by the closing line, each segment beside its calibration
 * cross-check (§15.4). Evaluation only: odds never reach a model. */

const SOURCE_LABEL: Record<string, string> = {
  consensus: "Consensus", sharp: "Pinnacle", best: "Best price",
};
const SOURCE_HELP: Record<string, string> = {
  consensus: "The average over the bookmakers quoting the whole market: their mean quoted odds, judged by the closing consensus",
  sharp: "Pinnacle alone, at decision time and at the close: a stronger claim, on fewer matches",
  best: "The best quoted price: an upper bound, as one account rarely gets every best price",
};
const VERDICT_TONE: Record<string, string> = {
  edge: "better", "calibration not validated": "warn", "no edge shown": "", thin: "dim",
};

const sgn = (v: number, d = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(100 * v).toFixed(d)}%`;

function Iv({ x, d = 2, tone = true }: { x: EdgeInterval; d?: number; tone?: boolean }) {
  const sure = x.lo !== null && x.hi !== null && (x.lo > 0 || x.hi < 0);
  return (
    <span className={tone && sure ? (x.mean > 0 ? "better" : "worse") : undefined}>
      <span className="num">{sgn(x.mean, d)}</span>
      {x.lo !== null && x.hi !== null && <span className="num dim"> [{sgn(x.lo, d)}, {sgn(x.hi, d)}]</span>}
    </span>
  );
}

function Calibration({ r }: { r: EdgeSummary }) {
  if (r.calibration.length === 0) return <span className="dim">—</span>;
  const failed = r.calibration.filter((c) => !c.passed);
  const detail = r.calibration
    .map((c) => `${c.market} ${c.selection}: ECE ${c.ece.toFixed(3)} vs noise floor ${c.limit.toFixed(3)} (${c.n})`).join("\n");
  const hm = r.hit_minus_ours;
  const over = hm.hi !== null && hm.hi < 0;
  return (
    <span title={`${detail}\nHit rate minus our mean probability: ${sgn(hm.mean, 1)}${hm.lo !== null && hm.hi !== null ? ` [${sgn(hm.lo, 1)}, ${sgn(hm.hi, 1)}]` : ""}`}
          className={failed.length || over ? "worse" : undefined}>
      {failed.length === 0 && !over ? "pass" : [
        ...failed.map((c) => `${c.selection} ECE`),
        ...(over ? ["overrated"] : []),
      ].join(", ")}
    </span>
  );
}

function Verdict({ r }: { r: EdgeSummary }) {
  return <span className={`verdict ${VERDICT_TONE[r.verdict] ?? ""}`}>{r.verdict}</span>;
}

function SegmentTable({ title, rows }: { title: string; rows: EdgeSummary[] }) {
  if (rows.length === 0) return null;
  return (
    <div className="table-wrap">
      <table className="scores bets-table edge-table">
        <thead>
          <tr>
            <th>{title}</th>
            <th title="Selections · the matches they come from">Sel. · matches</th>
            <th title="Closing-line value: the odds taken × the closing probability (margin removed) − 1, with its 95% interval clustered by match">CLV [95%]</th>
            <th title="Realised profit per unit staked at the odds taken, with its 95% interval: far noisier than CLV">ROI [95%]</th>
            <th title="Mean expected value at decision time: ours × odds − 1">EV</th>
            <th title="The calibration cross-check (§15.4): our ECE on these matches within its noise floor for each outcome, and the selections' hit rate not below our probability for them">Calibration</th>
            <th>Reading</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} className={r.thin ? "thin" : undefined}>
              <td>{r.label}</td>
              <td className="num">{r.n} <span className="dim">· {r.matches}</span></td>
              <td><Iv x={r.clv} /></td>
              <td><Iv x={r.roi} d={1} /></td>
              <td className="num">{sgn(r.ev, 1)}</td>
              <td><Calibration r={r} /></td>
              <td><Verdict r={r} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const day = (iso: string) => dateLocal(iso);
const lastDay = (iso: string) => dateLocal(new Date(new Date(iso).getTime() - 86400000).toISOString());

function TestPanel({ t }: { t: EdgeTest }) {
  const state: Record<EdgeTest["status"], string> = {
    "not started": `opens with kickoffs from ${day(t.window_from)}`,
    open: `open: kickoffs to ${lastDay(t.window_to)}; read once after ${day(t.opens_after)}`,
    "ready to read": `closed: ready to read once (adatta edge-verdict)`,
    passed: "PASSED: the “has edge” filter is on",
    failed: "FAILED: no “has edge” filter",
  };
  return (
    <section className="panel">
      <h2>The edge test <span className="dim small">· D80, pre-registered</span></h2>
      <p className="note">
        {t.rule}, at the {t.milestone} forecast; {t.markets.join(", ")}; kickoffs {day(t.window_from)} to {lastDay(t.window_to)}.
        It passes if the mean CLV&apos;s 95% interval (clustered by match) is above 0, every outcome&apos;s calibration error is
        within its noise floor, and the selections don&apos;t come in less often than we said. It is read once, after{" "}
        {day(t.opens_after)}, with no early stop; the running figures below include the window but are not the verdict.
      </p>
      <p>
        <span className={`verdict ${t.status === "passed" ? "better" : t.status === "failed" ? "worse" : ""}`}>{state[t.status]}</span>
        <span className="dim"> · <span className="num">{t.selections}</span> selections on <span className="num">{t.matches}</span> matches in the window so far</span>
      </p>
      {t.checks.length > 0 && (
        <ul className="test-checks">
          {t.checks.map((c) => <li key={c.name} className={c.passed ? "better" : "worse"}>{c.passed ? "✓" : "✗"} {c.name}: <span className="num">{c.detail}</span></li>)}
        </ul>
      )}
    </section>
  );
}

const LIST_KEYS = ["market", "selection", "competition", "country"] as const;
type ListKey = (typeof LIST_KEYS)[number];

export default function EdgePage() {
  const [milestone, setMilestone] = useState("T-24h");
  const [source, setSource] = useState("consensus");
  const [lists, setLists] = useState<Record<ListKey, string[]>>({ market: [], selection: [], competition: [], country: [] });
  const [level, setLevel] = useState("");
  const [model, setModel] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [mgroup, setMgroup] = useState("main"); // D81: the market switcher
  // Refresh re-reads the database for the filters it was pressed on; a later filter change
  // reads the in-process copy again (kept five minutes).
  const [forced, setForced] = useState<{ sig: string; n: number } | null>(null);

  // Filters live in the page address too (as the bets page), read once after the first render.
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const list = (k: string) => (q.get(k) ?? "").split(",").filter(Boolean);
    setMilestone(q.get("milestone") ?? "T-24h"); setSource(q.get("source") ?? "consensus");
    setLists({ market: list("market"), selection: list("selection"), competition: list("competition"), country: list("country") });
    setLevel(q.get("level") ?? ""); setModel(q.get("model") ?? ""); setFrom(q.get("from") ?? ""); setTo(q.get("to") ?? "");
    const g = q.get("markets");
    setMgroup(g && GROUP_KEYS.includes(g) ? g : "main");
    setReady(true);
  }, []);

  const query = useMemo(() => {
    const q = new URLSearchParams();
    if (milestone !== "T-24h") q.set("milestone", milestone);
    if (source !== "consensus") q.set("source", source);
    for (const k of LIST_KEYS) if (lists[k].length) q.set(k, lists[k].join(","));
    if (level) q.set("level", level);
    if (model) q.set("model", model);
    if (from) q.set("from", from);
    if (to) q.set("to", to);
    if (mgroup !== "main") q.set("markets", mgroup);
    return q;
  }, [milestone, source, lists, level, model, from, to, mgroup]);

  useEffect(() => {
    if (!ready) return;
    const qs = query.toString();
    window.history.replaceState(null, "", qs ? `?${qs}` : window.location.pathname);
  }, [ready, query]);

  const url = useMemo(() => {
    if (!ready) return null;
    const a = new URLSearchParams({ milestone, source });
    for (const v of lists.market) a.append("market", v);
    for (const v of lists.selection) a.append("selection", v); // "market selection"
    for (const v of lists.competition) a.append("competition_id", v);
    for (const v of lists.country) a.append("country", v);
    if (level) a.set("team_level", level);
    if (model) a.set("model", model);
    if (from) a.set("start", `${from}T00:00:00Z`);
    if (to) a.set("end", `${to}T23:59:59Z`);
    if (mgroup !== "main") a.set("markets", mgroup);
    if (forced && forced.sig === query.toString()) {
      a.set("refresh", "true");
      a.set("_", String(forced.n));
    }
    return `/api/edge?${a.toString()}`;
  }, [ready, milestone, source, lists, level, model, from, to, mgroup, forced, query]);

  const { data: v, error, loading, updated } = useJson<EdgeView>(url);
  const opts = v?.options ?? {};
  const setList = (k: ListKey) => (val: string[]) => setLists((l) => ({ ...l, [k]: val }));
  const reset = () => {
    setMilestone("T-24h"); setSource("consensus"); setLists({ market: [], selection: [], competition: [], country: [] });
    setLevel(""); setModel(""); setFrom(""); setTo(""); setMgroup("main");
  };
  const switchGroup = (g: string) => { setMgroup(g); setLists((l) => ({ ...l, market: [], selection: [] })); };
  const mktName = (m: string | null | undefined) => (opts.market ?? []).find((o) => o.value === m)?.label ?? m ?? undefined;
  const h = v?.headline ?? null;
  const fails = h ? h.calibration.filter((c) => !c.passed) : [];
  const overrated = h !== null && h.hit_minus_ours.hi !== null && h.hit_minus_ours.hi < 0;

  return (
    <div>
      <div className="filters panel">
        <label>Markets <MarketSwitch value={mgroup} onChange={switchGroup} /></label>
        <label title="The forecast milestone the odds are taken at">Decision at
          <select value={milestone} onChange={(e) => setMilestone(e.target.value)}>
            {(opts.milestone ?? [{ value: "T-24h", label: "T-24h" }]).map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </label>
        <label>Odds
          <span className="seg seg-inline" role="group" aria-label="Odds source">
            {Object.keys(SOURCE_LABEL).map((s) => (
              <button key={s} type="button" aria-pressed={source === s} onClick={() => setSource(s)} title={SOURCE_HELP[s]}>{SOURCE_LABEL[s]}</button>
            ))}
          </span>
        </label>
        <MultiSelect label="Market" value={lists.market} onChange={setList("market")}
          options={(opts.market ?? []).map((o) => ({ value: o.value, label: o.label }))} />
        <MultiSelect label="Selection" value={lists.selection} onChange={setList("selection")}
          options={(opts.selection ?? []).filter((o) => !lists.market.length || lists.market.includes(o.group ?? ""))
            .map((o) => ({ value: `${o.group} ${o.value}`, label: o.label, group: mktName(o.group) }))} />
        <MultiSelect label="Country" value={lists.country} onChange={setList("country")}
          options={(opts.country ?? []).map((o) => ({ value: o.value, label: o.label }))} />
        <MultiSelect label="Competition" value={lists.competition} onChange={setList("competition")}
          options={(opts.competition ?? []).filter((o) => !lists.country.length || lists.country.includes(o.group ?? ""))
            .map((o) => ({ value: o.value, label: o.label, group: o.group ?? undefined }))} />
        <label>Team level
          <select value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="">All</option>
            {(opts.level ?? []).map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </label>
        <label>Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">All</option>
            {(opts.model ?? []).map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </label>
        <label>From <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></label>
        <label>To <input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></label>
        <button type="button" className="reset" onClick={reset}>Reset</button>
        <span className="refresh">
          <button type="button" className="reset" onClick={() => setForced((f) => ({ sig: query.toString(), n: (f?.n ?? 0) + 1 }))} disabled={loading}
                  title="Read the forecasts and odds again (otherwise kept for five minutes), keeping every filter">
            <span aria-hidden>↻</span> {loading && v ? "Refreshing…" : "Refresh"}
          </button>
          {updated && <span className="refresh-time" title={`Data fetched ${updated.toLocaleString()}`}>
            Updated {updated.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}</span>}
        </span>
      </div>

      {error && <div className="panel error">Could not load the edge view: {error}. Is the API running on 127.0.0.1:8000?</div>}
      {!v && !error && <div className="panel dim">Loading the edge view…</div>}

      {v && <TestPanel t={v.test} />}

      {v && (
        <section className="panel">
          <h2>Against the closing line <span className="dim small">· {v.milestone}, {SOURCE_LABEL[v.source].toLowerCase()} odds</span></h2>
          <p className="note">
            Every selection we rated above the bookmakers at the {v.milestone} forecast: expected value above 0 at the odds then
            quoted (ours × odds − 1). Closing-line value asks whether those odds beat the close: odds × the closing probability
            (margin removed) − 1. The close is the best-informed price, so CLV reads skill long before profit does. Intervals are
            95%, clustered by match; under 200 selections or 100 matches a segment is thin and faded. An edge also needs its
            calibration cross-check: positive CLV where our forecasts are miscalibrated is far more likely our error.
            {mgroup !== "main" && <> These markets are priced from the odds summary (D81): each capture&apos;s consensus over the
              bookmakers quoting the market whole, its mean and best odds and Pinnacle&apos;s; the decision is the last capture
              from 6 h before the forecast to 30 min after (never after kickoff). Their cross-check reads the five main outcomes on
              the same matches; each market&apos;s own calibration was judged before it was served. The edge test below stays on
              its registered markets.</>}
            {v.odds_since && <> Odds stored since {dateLocal(v.odds_since)}.</>}
          </p>
          {h === null ? <p className="dim">No settled selections under these filters.</p> : (
            <>
              <div className="tiles">
                <div className="tile"><span className="tile-label">Selections</span><span className="num tile-value">{h.n}</span>
                  <span className="dim small">{h.matches} matches</span></div>
                <div className="tile"><span className="tile-label">CLV</span>
                  <span className="tile-value"><Iv x={{ ...h.clv, lo: null, hi: null }} tone={false} /></span>
                  <span className="dim small">{h.clv.lo !== null && h.clv.hi !== null ? <>95% <span className="num">{sgn(h.clv.lo)} to {sgn(h.clv.hi)}</span></> : "no interval"}</span></div>
                <div className="tile"><span className="tile-label">ROI</span>
                  <span className="tile-value"><Iv x={{ ...h.roi, lo: null, hi: null }} d={1} tone={false} /></span>
                  <span className="dim small">{h.roi.lo !== null && h.roi.hi !== null ? <>95% <span className="num">{sgn(h.roi.lo, 1)} to {sgn(h.roi.hi, 1)}</span></> : "per unit"}</span></div>
                <div className="tile"><span className="tile-label">Mean EV</span><span className="num tile-value">{sgn(h.ev, 1)}</span>
                  <span className="dim small">at decision time</span></div>
                <div className="tile"><span className="tile-label">Came in</span><span className="num tile-value">{(100 * h.hit_rate).toFixed(1)}%</span>
                  <span className="dim small">we said {(100 * h.ours).toFixed(1)}% · <Iv x={h.hit_minus_ours} d={1} /></span></div>
                <div className="tile"><span className="tile-label">Calibration</span>
                  <span className={`tile-value ${fails.length || overrated ? "worse" : ""}`}>
                    {fails.length || overrated ? "fails" : "pass"}</span>
                  <span className="dim small">{fails.length ? `ECE: ${fails.map((c) => c.selection).join(", ")}` : `ECE passes on ${h.calibration.length} outcomes`}
                    {overrated && "; selections overrated"}</span></div>
                <div className="tile"><span className="tile-label">Reading</span>
                  <span className="tile-value"><Verdict r={h} /></span>
                  <span className="dim small">not the edge test</span></div>
              </div>
              <ClvTrend points={v.trend} />
            </>
          )}
        </section>
      )}

      {v && h && (
        <section className="panel">
          <h2>Segments <span className="dim small">· §15.3; each with its count, interval and calibration cross-check</span></h2>
          <div className="breakdowns">
            {v.segments.map((s) => <SegmentTable key={s.dimension} title={s.title} rows={s.rows} />)}
          </div>
          <p className="dim small">
            Confidence is our own 90% interval width for the selection: the §13.2 checklist is not stored for played matches, so it
            can&apos;t be rebuilt for them. Hover a calibration cell for each outcome&apos;s ECE against its noise floor.
          </p>
        </section>
      )}

      {v && h && (
        <section className="panel">
          <h2>Expected value <span className="dim small">· how far above the market the selections were</span></h2>
          <EvHistogram bins={v.ev_hist} />
        </section>
      )}
    </div>
  );
}
