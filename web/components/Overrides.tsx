"use client";
import { useState } from "react";
import { useJson } from "@/lib/fetch";
import { interval, kickoffLocal, lineLabel, MARKET_LABEL, pct } from "@/lib/format";
import type { OverrideCompare, OverrideItem, OverridePanel, Prob } from "@/lib/types";

/** The override drawer (spec §16.4; D95): change one thing about this upcoming match and see
 * the model's forecast beside the overridden one. Overrides apply at simulation time only, to
 * this match only, are logged with who, when, what and why, and lock at kickoff. The model's
 * forecast stays the headline everywhere else; evaluation never reads the overridden one. */

const SEL: Record<string, string> = { home: "Home", draw: "Draw", away: "Away", over: "Over", under: "Under", yes: "Yes", no: "No" };
const SHOWN = new Set(["1X2", "OU 2.5", "BTTS"]);

async function send(url: string, body: unknown): Promise<OverridePanel> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json", "x-adatta-override": "1" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); if (typeof j.detail === "string") msg = j.detail; } catch { /* keep the status */ }
    throw new Error(msg);
  }
  return (await r.json()) as OverridePanel;
}

const cell = (p: Prob) => (
  <span title={p.lo != null && p.hi != null ? `90% ${interval(p.lo, p.hi)}%` : "point forecast"}>
    <span className="num">{pct(p.p)}%</span>{p.lo != null && p.hi != null && <span className="dim small"> {interval(p.lo, p.hi, 0)}</span>}
  </span>
);

function Compare({ rows }: { rows: OverrideCompare[] }) {
  const shown = rows.filter((r) => SHOWN.has(r.line == null ? r.market : `${r.market} ${r.line}`));
  return (
    <div className="ov-wrap"><table className="scores ov-compare">
      <thead><tr><th>Selection</th><th>Model</th><th>With overrides</th><th className="c">Change</th></tr></thead>
      <tbody>
        {shown.map((r) => {
          const d = 100 * (r.overridden.p - r.model.p);
          return (
            <tr key={`${r.market}-${r.line}-${r.selection}`}>
              <td>{MARKET_LABEL[r.market] ?? r.market}{lineLabel(r.market, r.line)} · {SEL[r.selection] ?? r.selection}</td>
              <td>{cell(r.model)}</td>
              <td>{cell(r.overridden)}</td>
              <td className="c num">{d >= 0 ? "+" : "−"}{Math.abs(d).toFixed(1)} pts</td>
            </tr>
          );
        })}
      </tbody>
    </table></div>
  );
}

function Item({ o, canRevoke, onRevoke }: { o: OverrideItem; canRevoke: boolean; onRevoke: (o: OverrideItem, why: string) => void }) {
  const [why, setWhy] = useState("");
  const [asking, setAsking] = useState(false);
  return (
    <li className={o.revoked_at ? "ov-item ov-revoked" : "ov-item"}>
      <strong>{o.text}</strong>
      <span className="dim small"> · {o.applied_by}, {kickoffLocal(o.applied_at)} · {o.why}</span>
      {o.revoked_at && <span className="dim small"> · revoked by {o.revoked_by}, {kickoffLocal(o.revoked_at)}{o.revoke_why && ` · ${o.revoke_why}`}</span>}
      {canRevoke && !o.revoked_at && (asking ? (
        <span className="ov-revoke">
          <input aria-label="Why revoke" placeholder="why revoke" value={why} onChange={(e) => setWhy(e.target.value)} maxLength={500} />
          <button className="btn" disabled={!why.trim()} onClick={() => onRevoke(o, why.trim())}>Revoke</button>
          <button className="btn ghost" onClick={() => setAsking(false)}>Cancel</button>
        </span>
      ) : <button className="btn ghost" onClick={() => setAsking(true)}>Revoke…</button>)}
    </li>
  );
}

export function OverrideDrawer({ matchId }: { matchId: number }) {
  const url = `/api/matches/${matchId}/overrides`;
  const { data: got, error } = useJson<OverridePanel>(url);
  const [fresh, setFresh] = useState<OverridePanel | null>(null);
  const p = fresh ?? got;
  const [what, setWhat] = useState("attack");
  const [team, setTeam] = useState<"home" | "away">("home");
  const [mode, setMode] = useState<"multiplicative" | "additive">("multiplicative");
  const [value, setValue] = useState("0.9");
  const [why, setWhy] = useState("");
  const [busy, setBusy] = useState(false);
  const [fail, setFail] = useState<string | null>(null);
  if (error) return <section className="panel error" id="overrides">Overrides unavailable: {error}</section>;
  if (!p) return <section className="panel dim" id="overrides">Loading overrides…</section>;

  const run = async (f: () => Promise<OverridePanel>) => {
    setBusy(true); setFail(null);
    try { setFresh(await f()); setWhy(""); } catch (e) { setFail((e as Error).message); } finally { setBusy(false); }
  };
  const neutral = what === "venue.neutral";
  const teamId = what === "total_goals" || team === "home" ? p.home_id : p.away_id;
  const submit = () => run(() => send(url, neutral
    ? { kind: "structural", entity_type: "venue", field: "neutral", value: true, why: why.trim() }
    : { kind: "parametric", entity_type: "team", entity_id: teamId, attribute: what, mode, value: Number(value), why: why.trim() }));
  const revoke = (o: OverrideItem, w: string) => run(() => send(`${url}/${o.kind}/${o.override_id}/revoke`, { why: w }));
  const help = [...p.attributes, ...p.fields].find((o) => o.key === what)?.help;
  const bounds = mode === "multiplicative" ? `factor ${p.factor_min}–${p.factor_max}` : `±${p.additive_max} on log λ`;

  return (
    <section className="panel ov" id="overrides">
      <h3>Overrides <span className="dim">· this match only, applied at simulation time; the model&apos;s forecast stays the headline and the record (D95)</span></h3>
      {p.reason && <p className="note">{p.reason}</p>}

      {p.compare.length > 0 && (
        <>
          <h4>Model and with overrides <span className="dim">· re-simulated from the {p.overridden_milestone} projection&apos;s draws{p.generated_at && `, ${kickoffLocal(p.generated_at)}`}; posterior mean and 90% interval</span></h4>
          <Compare rows={p.compare} />
          {p.terms.length > 0 && (
            <p className="small">Override term on log expected goals: {p.terms.map((t) => (
              <span key={t.term} className="nw">{t.term.replace(/^Override \((.*)\)$/, "$1")} <span className="num">{t.mean >= 0 ? "+" : "−"}{Math.abs(t.mean).toFixed(3)}</span>{t.hi - t.lo > 1e-9 && <span className="dim"> (90% {t.lo.toFixed(3)} to {t.hi.toFixed(3)})</span>} </span>
            ))}</p>
          )}
          {p.note && <p className="note">{p.note}</p>}
        </>
      )}
      {p.active.length > 0 && p.compare.length === 0 && p.note && <p className="note">{p.note}</p>}

      <h4>In force</h4>
      {p.active.length ? <ul className="ov-list">{p.active.map((o) => <Item key={`${o.kind}-${o.override_id}`} o={o} canRevoke={p.available && !busy} onRevoke={revoke} />)}</ul>
        : <p className="note">None: the forecast shown is the model&apos;s alone.</p>}

      {p.available && (
        <div className="ov-form">
          <label>Override
            <select value={what} onChange={(e) => setWhat(e.target.value)}>
              <option value="attack">Goals scored (attack)</option>
              <option value="defence">Goals conceded (defence)</option>
              <option value="total_goals">Total goals (both sides)</option>
              <option value="venue.neutral">Neutral venue</option>
            </select>
          </label>
          {(what === "attack" || what === "defence") && (
            <label>Team
              <select value={team} onChange={(e) => setTeam(e.target.value as "home" | "away")}>
                <option value="home">{p.home}</option><option value="away">{p.away}</option>
              </select>
            </label>
          )}
          {!neutral && (
            <>
              <label>Mode
                <select value={mode} onChange={(e) => { const m = e.target.value as "multiplicative" | "additive"; setMode(m); setValue(m === "multiplicative" ? "0.9" : "-0.1"); }}>
                  <option value="multiplicative">× factor</option><option value="additive">+ on log λ</option>
                </select>
              </label>
              <label>Value <span className="dim small">({bounds})</span>
                <input type="number" step="0.01" value={value} onChange={(e) => setValue(e.target.value)} />
              </label>
            </>
          )}
          <label className="ov-why">Why (logged)
            <input value={why} onChange={(e) => setWhy(e.target.value)} maxLength={500} placeholder="e.g. first-choice striker ruled out" />
          </label>
          <button className="btn" disabled={busy || !why.trim() || (!neutral && !Number.isFinite(Number(value)))} onClick={submit}>{busy ? "Re-simulating…" : "Apply and re-simulate"}</button>
          {help && <p className="note">{neutral ? `Sets: ${help}.` : `Scales ${help}.`}</p>}
        </div>
      )}
      {fail && <p className="note ov-fail">Refused: {fail}</p>}

      {p.log.some((o) => o.revoked_at) && (
        <details className="ov-log"><summary>Log ({p.log.length})</summary>
          <ul className="ov-list">{p.log.map((o) => <Item key={`${o.kind}-${o.override_id}`} o={o} canRevoke={false} onRevoke={revoke} />)}</ul>
        </details>
      )}

      <details className="ov-log"><summary>Not available yet</summary>
        <ul className="unavail small">{p.not_available.map((u) => <li key={u.panel}><span className="unavail-panel">{u.panel}</span> <span className="dim">{u.reason}</span></li>)}</ul>
      </details>
    </section>
  );
}
