"use client";
import Link from "next/link";
import { useMemo, useState } from "react";
import { useJson } from "@/lib/fetch";
import { kickoffLocal } from "@/lib/format";
import type { AuditLog, Digest, SettingsView } from "@/lib/types";

/** Settings, notifications and audit (spec §16.8, the §16.7 view; D96): where each alert goes
 * and its thresholds (read-only: changed in .env and the code), the daily digest, and one
 * filterable log of overrides and promotion decisions. No webhook URL reaches the browser. */

function Routing({ v }: { v: SettingsView }) {
  return (
    <section className="panel">
      <h3>Alert routing</h3>
      <div className="table-wrap">
        <table className="scores st-table">
          <thead><tr><th>Source</th><th>Goes to</th><th>Sent by</th><th>Switch</th><th>When</th><th>Last sent</th></tr></thead>
          <tbody>
            {v.routes.map((r) => (
              <tr key={r.source}>
                <td className="wrap"><strong>{r.source}</strong><div className="dim">{r.what}</div></td>
                <td className="wrap">{r.destination}<div className="dim small"><span className="num">{r.env}</span> · {r.set_here ? "set here" : "not set here"}</div></td>
                <td className="wrap">{r.workflows.length ? r.workflows.join(", ") : <span className="dim">none</span>}</td>
                <td className="wrap">{r.switch}</td>
                <td className="wrap">{r.rule}</td>
                <td>{r.last_sent ? kickoffLocal(r.last_sent) : <span className="dim">not logged</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        The workflows are read from <span className="num">.github/workflows</span>. &ldquo;Set here&rdquo; is this machine&apos;s .env; the
        repository&apos;s Actions secrets and variables cannot be read from here. Last sent is the latest deduplicated alert in the capture log;
        workflow-failure alerts and Discord posts are not logged there.
      </p>
    </section>
  );
}

function Thresholds({ v }: { v: SettingsView }) {
  return (
    <section className="panel">
      <h3>Thresholds</h3>
      <div className="table-wrap">
        <table className="scores st-table">
          <thead><tr><th>Area</th><th>Constant</th><th>Value</th><th>Meaning</th></tr></thead>
          <tbody>
            {v.thresholds.map((t) => (
              <tr key={t.name}>
                <td>{t.area}</td><td className="num">{t.name}</td><td className="num">{t.value}</td><td className="wrap">{t.meaning}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">Read from the constants the monitors use, so this table cannot drift from the code. Each was fixed with its monitor (D86).</p>
    </section>
  );
}

function DigestPanel({ v }: { v: SettingsView }) {
  const [want, setWant] = useState(false);
  const { data, error, loading } = useJson<Digest>(want ? "/api/digest" : null);
  return (
    <section className="panel">
      <h3>Daily digest</h3>
      <p>{v.digest}</p>
      <p className="note">
        Override activity and confidence downgrades in the last 24 hours, and the edge test&apos;s counts. Until the edge test is read, no
        EV, CLV or selection is named; selections are listed only if it passes.
      </p>
      {!want && <button className="btn" onClick={() => setWant(true)}>Preview today&apos;s digest</button>}
      {want && loading && <p className="note">Building the digest… (about half a minute)</p>}
      {error && <p className="note">Digest unavailable: {error}</p>}
      {data?.posts.map((p, i) => <div key={i} className="st-digest">{p}</div>)}
    </section>
  );
}

const KIND_LABEL: Record<string, string> = {
  "override added": "Override added", "override revoked": "Override revoked", promoted: "Promoted", rejected: "Rejected", retired: "Retired",
};

function Audit() {
  const [kind, setKind] = useState("");
  const [comp, setComp] = useState("");
  const [who, setWho] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const url = useMemo(() => {
    const q = new URLSearchParams();
    if (kind) q.set("kind", kind);
    if (comp) q.set("competition_id", comp);
    if (who) q.set("who", who);
    if (from) q.set("start", new Date(`${from}T00:00:00`).toISOString());
    if (to) q.set("end", new Date(`${to}T23:59:59`).toISOString());
    const s = q.toString();
    return `/api/audit${s ? `?${s}` : ""}`;
  }, [kind, comp, who, from, to]);
  const { data, error } = useJson<AuditLog>(url);
  return (
    <section className="panel">
      <h3>Audit log</h3>
      <div className="filters">
        <label>Kind
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="">All</option>
            {(data?.kinds ?? []).map((k) => <option key={k} value={k}>{KIND_LABEL[k] ?? k}</option>)}
          </select>
        </label>
        <label>Competition
          <select value={comp} onChange={(e) => setComp(e.target.value)}>
            <option value="">All</option>
            {(data?.competitions ?? []).map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
          </select>
        </label>
        <label>Who
          <select value={who} onChange={(e) => setWho(e.target.value)}>
            <option value="">All</option>
            {(data?.whos ?? []).map((w) => <option key={w} value={w}>{w}</option>)}
          </select>
        </label>
        <label>From<input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></label>
        <label>To<input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></label>
      </div>
      {error && <p className="note">Audit log unavailable: {error}</p>}
      {!data && !error && <p className="note">Loading…</p>}
      {data && (
        <>
          <p className="note">{data.entries.length} of {data.total} entries, newest first.</p>
          <div className="table-wrap">
            <table className="scores st-table">
              <thead><tr><th>When</th><th>Kind</th><th>Who</th><th>What</th><th>Competition</th><th>Why</th></tr></thead>
              <tbody>
                {data.entries.map((e, i) => (
                  <tr key={`${e.at}-${e.kind}-${i}`}>
                    <td>{kickoffLocal(e.at)}</td>
                    <td>{KIND_LABEL[e.kind] ?? e.kind}</td>
                    <td>{e.who}</td>
                    <td className="wrap">
                      {e.match_id ? <Link href={`/match/${e.match_id}#overrides`} className="team-link">{e.what}</Link> : e.what}
                      {e.ref && <div className="dim small">{e.ref}</div>}
                    </td>
                    <td className="wrap">{e.competition ?? <span className="dim">none</span>}</td>
                    <td className="wrap">{e.why || <span className="dim">not recorded</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <p className="note">
        Overrides are logged when added and revoked (D95). A promotion decision&apos;s time is when its run was recorded: no separate status
        history is kept. The owner&apos;s words for each decision are in docs/DECISIONS.md.
      </p>
    </section>
  );
}

export default function SettingsPage() {
  const { data: v, error } = useJson<SettingsView>("/api/settings");
  if (error) return <div className="panel error">Settings unavailable: {error}</div>;
  if (!v) return <p className="note">Loading…</p>;
  return (
    <>
      <h2>Settings, notifications and audit</h2>
      <p className="note">What the system tells you, where it goes, and what was decided by hand. Read-only: routing and thresholds are changed in .env and the code.</p>
      <Routing v={v} />
      <Thresholds v={v} />
      <DigestPanel v={v} />
      <Audit />
      <section className="panel">
        <h3>Not here</h3>
        <ul className="small">{v.notes.map((n) => <li key={n.panel}><strong>{n.panel}:</strong> {n.reason}</li>)}</ul>
      </section>
    </>
  );
}
