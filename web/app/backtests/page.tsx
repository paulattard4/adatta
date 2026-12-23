"use client";
import { useEffect, useMemo, useState } from "react";
import { Legend, MonthlyScores, ReliabilityThree } from "@/components/BacktestCharts";
import { MultiSelect } from "@/components/MultiSelect";
import { useJson } from "@/lib/fetch";
import type { BtList, BtOpenRow, BtRegisterRow, BtSegment, BtVersus, BtView } from "@/lib/types";

/** Backtest explorer (spec §16.11, wave 1; D88, widened by D143): the five bundles' and the C2
 * bundles' walk-forward reports,
 * sliced by league, bundle, season, market, metric, span, team level and confederation, with
 * the naive base rate on every chart and a per-segment breakdown, worst first. Read-only.
 * The live period is on the Ops page; windows registered and unread are never shown. */

const METRIC: Record<string, string> = {
  "1X2:log_loss": "1X2 log loss", "1X2:brier": "1X2 Brier", "1X2:rps": "1X2 RPS",
  "OU2.5:log_loss": "Over/under 2.5 log loss", "OU2.5:brier": "Over/under 2.5 Brier",
  "BTTS:log_loss": "Both teams score log loss", "BTTS:brier": "Both teams score Brier",
  "total:crps": "Total goals CRPS",
};
const BY: Record<string, string> = {
  league_id: "League", bundle: "Bundle", season: "Season", team_level: "Team level", confederation: "Confederation",
};
const OUTCOME: Record<string, string> = { home: "Home win", draw: "Draw", away: "Away win", over: "Over 2.5", yes: "Both score" };
const SEGMENT_MAX = 0.01;
const pct = (v: number | null, d = 2) =>
  v === null ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(100 * v).toFixed(d)}%`;
const tone = (v: BtVersus) => (v.rel_hi !== null && v.rel_hi < 0 ? "better" : v.rel_lo !== null && v.rel_lo > 0 ? "worse" : "");
const short = (m: string) => (m === "dixon_coles" ? "Phase 1a" : m.replace(/^phase1b_strength_open/, "1b open").replace(/_/g, " "));

function Diff({ v }: { v: BtVersus }) {
  return (
    <>
      <span className={`num ${tone(v)}`}>{pct(v.rel)}</span>{" "}
      <span className="num dim">[{pct(v.rel_lo)}, {pct(v.rel_hi)}]</span>
    </>
  );
}

function Breakdown({ rows, by, names, refName }: { rows: BtSegment[]; by: string; names: Record<string, string>; refName: string }) {
  const label = (s: string) => (by === "league_id" && names[s] ? `${names[s]} (${s})` : s);
  return (
    <div className="table-wrap">
      <table className="scores">
        <thead>
          <tr>
            <th>{BY[by]}</th><th>Matches</th>
            <th title={`Model against ${refName}: the paired mean difference over the reference's mean, with its 95% interval. Negative favours the model.`}>vs reference</th>
            <th title="Model against the league's base rate as of each forecast. Negative favours the model.">vs naive</th>
            <th title="The smallest relative change this segment could detect at 80% power">Detectable</th>
            <th>Flag</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.segment} className={r.cold_start ? "dim" : ""}>
              <td>{r.cold_start ? "Cold start (out of the headline)" : label(r.segment)}</td>
              <td className="num">{r.n.toLocaleString()}</td>
              <td><Diff v={r.vs_reference} /></td>
              <td><Diff v={r.vs_naive} /></td>
              <td className="num dim">{r.vs_reference.detectable_rel === null ? "—" : `±${(100 * r.vs_reference.detectable_rel).toFixed(2)}%`}</td>
              <td>
                {r.worse && <span className="verdict worse" title={`Worse than the reference by more than ${100 * SEGMENT_MAX}% (D18's segment rule)`}>worse &gt; 1%</span>}{" "}
                {r.small && <span className="verdict dim" title="Too few matches to detect a 1% regression at 80% power">small sample</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** "20261126T191651Z" -> "20261126 19:16": reports of one day are told apart by their time. */
const stampLabel = (st: string) => (/^\d{8}T\d{4}/.test(st) ? `${st.slice(0, 8)} ${st.slice(9, 11)}:${st.slice(11, 13)}` : st.slice(0, 8));

export default function BacktestsPage() {
  const { data: list, error: listError } = useJson<BtList>("/api/backtests");
  const [stamp, setStamp] = useState<string>("");
  const [model, setModel] = useState<string>("");
  const [reference, setReference] = useState("dixon_coles");
  const [metric, setMetric] = useState("1X2:log_loss");
  const [by, setBy] = useState("league_id");
  const [bundles, setBundles] = useState<string[]>([]);
  const [leagues, setLeagues] = useState<string[]>([]);
  const [seasons, setSeasons] = useState<string[]>([]);
  const [levels, setLevels] = useState<string[]>([]);
  const [confs, setConfs] = useState<string[]>([]);
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [outcome, setOutcome] = useState<string>("");

  const report = list?.reports.find((r) => r.stamp === stamp);
  useEffect(() => { // default: the Phase 1b holdout, else the newest report
    if (list && !stamp) setStamp((list.reports.find((r) => r.span === "holdout" && r.run === "phase1b_holdout") ?? list.reports[0])?.stamp ?? "");
  }, [list, stamp]);
  useEffect(() => { // a new report: its last challenger, against Phase 1a; filters cleared
    if (!report) return;
    const challengers = report.models.filter((m) => m !== "dixon_coles");
    setModel(challengers.at(-1) ?? "");
    setReference("dixon_coles");
    setBundles([]); setLeagues([]); setSeasons([]); setLevels([]); setConfs([]); setStart(""); setEnd("");
  }, [report]);

  const url = useMemo(() => {
    if (!stamp || !model) return null;
    const p = new URLSearchParams({ model, reference, metric, by });
    bundles.forEach((b) => p.append("bundle", b));
    leagues.forEach((l) => p.append("league", l));
    seasons.forEach((s) => p.append("season", s));
    levels.forEach((l) => p.append("team_level", l));
    confs.forEach((c) => p.append("confederation", c));
    if (start) p.set("start", `${start}T00:00:00Z`);
    if (end) p.set("end", `${end}T00:00:00Z`);
    if (outcome) p.set("outcome", outcome);
    return `/api/backtests/${stamp}?${p}`;
  }, [stamp, model, reference, metric, by, bundles, leagues, seasons, levels, confs, start, end, outcome]);
  const { data: v, error, loading } = useJson<BtView>(url);

  if (listError) return <div className="panel error">Backtest explorer unavailable: {listError}</div>;
  if (!list) return <p className="note">Loading…</p>;

  const names = v?.league_names ?? {};
  const opt = (xs: string[] | undefined, lab: (x: string) => string = (x) => x) => (xs ?? []).map((x) => ({ value: x, label: lab(x) }));
  const refName = short(reference);
  const single = (k: string) => (v?.facets[k]?.length ?? 0) === 1;

  return (
    <>
      <div className="filters" style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
        <h2 style={{ margin: 0 }}>Backtest explorer</h2>
        <span className="note">The five bundles&apos; and C2&apos;s walk-forward reports, then every test in the register. Read-only; the live period is on the Ops page.</span>
      </div>

      <div className="filters">
        <label>Report
          <select value={stamp} onChange={(e) => setStamp(e.target.value)}>
            {(["holdout", "dev"] as const).map((span) => (
              <optgroup key={span} label={span === "holdout" ? "Opened holdout (2024–25)" : "Development (2019–23)"}>
                {list.reports.filter((r) => r.span === span).map((r) => (
                  <option key={r.stamp} value={r.stamp}>{stampLabel(r.stamp)} · {r.run} · {r.bundles.length === 5 && r.bundles.includes("england") ? "five" : r.bundles.length > 3 ? `${r.bundles.length} bundles` : r.bundles.join(", ")} · {r.models.filter((m) => m !== "dixon_coles").map(short).join(", ")}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <label>Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {report?.models.map((m) => <option key={m} value={m}>{short(m)}</option>)}
          </select>
        </label>
        <label>Reference
          <select value={reference} onChange={(e) => setReference(e.target.value)}>
            {report?.models.filter((m) => m !== model).map((m) => <option key={m} value={m}>{short(m)}</option>)}
          </select>
        </label>
        <label>Metric
          <select value={metric} onChange={(e) => { setMetric(e.target.value); setOutcome(""); }}>
            {list.metrics.map((m) => <option key={m} value={m}>{METRIC[m] ?? m}</option>)}
          </select>
        </label>
        <label>Break down by
          <select value={by} onChange={(e) => setBy(e.target.value)}>
            {list.segments.map((s) => <option key={s} value={s}>{BY[s] ?? s}</option>)}
          </select>
        </label>
      </div>
      <div className="filters" style={{ marginTop: 10 }}>
        <MultiSelect label="Bundle" options={opt(v?.facets.bundle)} value={bundles} onChange={setBundles} />
        <MultiSelect label="League" options={opt(v?.facets.league_id, (x) => names[x] ?? x)} value={leagues} onChange={setLeagues} />
        <MultiSelect label="Season" options={opt(v?.facets.season)} value={seasons} onChange={setSeasons} />
        <MultiSelect label="Team level" options={opt(v?.facets.team_level)} value={levels} onChange={setLevels}
          title={single("team_level") ? "Every match in these reports is at one level" : undefined} />
        <MultiSelect label="Confederation" options={opt(v?.facets.confederation)} value={confs} onChange={setConfs}
          title={single("confederation") ? "Every match in these reports is in one confederation" : undefined} />
        <label>From <input type="date" value={start} onChange={(e) => setStart(e.target.value)} /></label>
        <label>To <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} /></label>
      </div>

      {report?.span === "holdout" && (
        <div className="panel bt-holdout small" style={{ marginTop: 12 }}>
          <strong>{list.holdout_label}.</strong> This window is spent{report.verdict ? ` (verdict: ${report.verdict})` : ""}; it is never re-judged, and a new idea is judged on dev and a live window.
        </div>
      )}
      {v && (single("team_level") || single("confederation")) && (
        <p className="note">Team level: {v.facets.team_level.join(", ")}; confederation: {v.facets.confederation.join(", ")}. Each has one value in these reports, so those slices change nothing yet.</p>
      )}

      {error && <div className="panel error">{error}</div>}
      {!v && !error && <p className="note">{loading ? "Loading the report (the first load takes a few seconds)…" : ""}</p>}
      {v && (
        <>
          <div className="tiles">
            <div className="tile">
              <span className="tile-label">Model vs {refName}</span>
              <span className={`tile-value num ${tone(v.vs_reference)}`}>{pct(v.vs_reference.rel)}</span>
              <span className="small dim">{METRIC[v.metric]}, [{pct(v.vs_reference.rel_lo)}, {pct(v.vs_reference.rel_hi)}]</span>
            </div>
            <div className="tile">
              <span className="tile-label">Model vs naive</span>
              <span className={`tile-value num ${tone(v.vs_naive)}`}>{pct(v.vs_naive.rel)}</span>
              <span className="small dim">[{pct(v.vs_naive.rel_lo)}, {pct(v.vs_naive.rel_hi)}]</span>
            </div>
            <div className="tile">
              <span className="tile-label">{refName} vs naive</span>
              <span className={`tile-value num ${tone(v.reference_vs_naive)}`}>{pct(v.reference_vs_naive.rel)}</span>
              <span className="small dim">[{pct(v.reference_vs_naive.rel_lo)}, {pct(v.reference_vs_naive.rel_hi)}]</span>
            </div>
            <div className="tile">
              <span className="tile-label">Matches</span>
              <span className="tile-value num">{v.n.toLocaleString()}</span>
              <span className="small dim">warm; {v.n_cold.toLocaleString()} cold start apart; detectable ±{v.vs_reference.detectable_rel === null ? "—" : (100 * v.vs_reference.detectable_rel).toFixed(2)}%</span>
            </div>
          </div>

          <section className="panel">
            <h3>By {BY[v.by]?.toLowerCase()}, worst first</h3>
            <p className="note">Negative favours the model. A segment is flagged when it is worse than the reference by more than 1% (D18), or too small to detect a 1% regression.</p>
            <Breakdown rows={v.breakdown} by={v.by} names={names} refName={refName} />
          </section>

          <section className="panel">
            <h3>Over time and calibration</h3>
            <Legend names={{ model: short(v.model), reference: refName, naive: "the league's frequencies as of each forecast" }} />
            <div className="charts">
              <MonthlyScores points={v.monthly} metric={METRIC[v.metric] ?? v.metric} />
              <div>
                {v.outcomes.length > 1 && (
                  <div className="seg seg-inline" role="group" aria-label="Outcome">
                    {v.outcomes.map((o) => <button key={o} aria-pressed={v.outcome === o} onClick={() => setOutcome(o)}>{OUTCOME[o] ?? o}</button>)}
                  </div>
                )}
                <ReliabilityThree bins={v.reliability} outcome={OUTCOME[v.outcome] ?? v.outcome} />
              </div>
            </div>
          </section>
        </>
      )}

      <Register closed={list.experiments} open={list.open_tests ?? []} />
      <details className="panel">
        <summary>Reports not shown ({Object.keys(list.not_shown).length})</summary>
        <ul className="small">{Object.entries(list.not_shown).map(([k, why]) => <li key={k}><span className="num">{k}</span>: {why}</li>)}</ul>
      </details>
    </>
  );
}

const VERDICTS: Record<string, string> = { "": "All", pass: "Pass", fail: "Fail", partial: "Partly passed" };
const WINDOWS: Record<string, string> = { "": "All", dev: "Dev", holdout: "Holdout", live: "Live", other: "Other" };

/** D143: every test in docs/TEST_REGISTER.md. Closed tests with their verdicts, filterable by
 * verdict, window and text; open tests (registered, not read) with when they are read and no
 * score, because none exists until they are read. */
function Register({ closed, open }: { closed: BtRegisterRow[]; open: BtOpenRow[] }) {
  const [verdict, setVerdict] = useState("");
  const [win, setWin] = useState("");
  const [text, setText] = useState("");
  const q = text.trim().toLowerCase();
  const has = (...cells: string[]) => !q || cells.some((c) => c.toLowerCase().includes(q));
  const rows = [...closed].reverse().filter((r) => (!verdict || r.verdict_kind === verdict)
    && (!win || r.window_kind === win) && has(r.item, r.window, r.result, r.verdict, r.source));
  const opens = open.filter((r) => has(r.id, r.item, r.decision, r.window, r.gate, r.read));
  return (
    <section className="panel">
      <h3>Every test in the register</h3>
      <p className="note">
        The five bundles and C2 can be sliced above. Every other test (C1, the waves, cups, internationals, women, the
        half split, cards, shots, play-offs and the rest) keeps its rows in its own format, so it is listed here with its
        verdict as the register records it (D88, D143).
      </p>
      <div className="filters">
        <label>Verdict
          <select value={verdict} onChange={(e) => setVerdict(e.target.value)}>
            {Object.entries(VERDICTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <label>Window
          <select value={win} onChange={(e) => setWin(e.target.value)}>
            {Object.entries(WINDOWS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <label>Search
          <input type="search" value={text} placeholder="e.g. C2, cards, holdout" onChange={(e) => setText(e.target.value)} />
        </label>
      </div>
      <h4>Read ({rows.length} of {closed.length}, newest first)</h4>
      <div className="table-wrap">
        <table className="scores">
          <thead><tr><th>#</th><th>Date</th><th>Test</th><th>Window</th><th>Result</th><th>Verdict</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.n}><td className="num">{r.n}</td><td className="num">{r.date}</td><td>{r.item}</td><td className="small">{r.window}</td><td className="small">{r.result}</td><td className={r.verdict_kind === "pass" ? "better" : r.verdict_kind === "fail" ? "worse" : ""}>{r.verdict}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <h4>Registered, not read yet ({opens.length} of {open.length})</h4>
      <p className="note">Each was registered before any score of its window existed; nothing is shown until it is read.</p>
      <div className="table-wrap">
        <table className="scores">
          <thead><tr><th>#</th><th>Test</th><th>Decision</th><th>Window</th><th>Gate</th><th>Read</th></tr></thead>
          <tbody>
            {opens.map((r) => (
              <tr key={r.id}><td className="num">{r.id}</td><td>{r.item}</td><td className="small">{r.decision}</td><td className="small">{r.window}</td><td className="small">{r.gate}</td><td className="small">{r.read}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
