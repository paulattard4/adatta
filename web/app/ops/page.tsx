"use client";
import Link from "next/link";
import { useState } from "react";
import { useJson } from "@/lib/fetch";
import { dateLocal, kickoffLocal } from "@/lib/format";
import type { OpsTrend, OpsView } from "@/lib/types";

/** P4-f (D86; spec §16.6, lean first version): champion status, score trends against the
 * floor, the alert feed and API quota. Read-only; every number comes from stored rows. */

const STALE_DAYS = 9; // serve.STALE_AFTER, as the Settings page lists it
const MIN_N = 50; // P4-d: an alert needs at least this many matches in the segment
const METRIC: Record<string, string> = { "1X2:log_loss": "1X2 log loss", "1X2:rps": "1X2 RPS" };
const signed = (v: number, d = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(100 * v).toFixed(d)}%`;
const SEG_ORDER = ["group", "bundle", "league_id"];
const SEG_LABEL: Record<string, string> = { group: "Group", bundle: "Bundle", league_id: "League" };

function TrendTable({ rows }: { rows: OpsTrend[] }) {
  const sorted = [...rows].sort((a, b) =>
    SEG_ORDER.indexOf(a.segment_type) - SEG_ORDER.indexOf(b.segment_type) || a.seg.localeCompare(b.seg) ||
    a.metric.localeCompare(b.metric));
  return (
    <div className="table-wrap">
      <table className="scores">
        <thead>
          <tr>
            <th>Segment</th><th>Metric</th><th>Matches</th>
            <th title="Production against its floor (the five: Phase 1a; C2: the league's base rate). Negative favours production.">Change</th>
            <th>95% interval</th><th>Status</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((t) => {
            const thin = t.n < MIN_N;
            const tone = t.rel_hi < 0 ? "better" : t.rel_lo > 0 ? "worse" : "";
            return (
              <tr key={`${t.segment_type}-${t.seg}-${t.metric}`} className={thin ? "dim" : ""}>
                <td>{SEG_LABEL[t.segment_type] ?? t.segment_type} · {t.seg}</td>
                <td>{METRIC[t.metric] ?? t.metric}</td>
                <td className="num">{t.n}</td>
                <td className={`num ${tone}`}>{signed(t.rel)}</td>
                <td className="num">[{signed(t.rel_lo)}, {signed(t.rel_hi)}]</td>
                <td>
                  {t.alerting ? <span className="verdict worse">provably worse</span>
                    : thin ? <span className="verdict dim" title={`An alert needs at least ${MIN_N} matches`}>too few to alert</span>
                    : <span className="verdict dim">watching</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function OpsPage() {
  const { data: v, error, loading, reload, updated } = useJson<OpsView>("/api/ops", 300_000);
  const [win, setWin] = useState<"cumulative" | "recent">("cumulative");
  if (error) return <div className="panel error">Operations view unavailable: {error}</div>;
  if (!v) return <p className="note">{loading ? "Loading…" : ""}</p>;

  const failed = v.champions.filter((c) => c.refit_status !== "ok");
  const stale = v.champions.filter((c) => (c.refit_age_days ?? 99) > STALE_DAYS);
  const today = v.quota.at(-1);
  const peak = v.quota.reduce((m, q) => Math.max(m, q.share), 0);
  const group = (seg: string) => v.trends.find((t) => t.window === "cumulative" && t.segment_type === "group" &&
    t.seg === seg && t.metric === "1X2:log_loss");
  const five = group("five vs Phase 1a");
  const windows = [...new Set(v.trends.map((t) => t.window))];
  const shown = v.trends.filter((t) => (win === "cumulative" ? t.window === "cumulative" : t.window !== "cumulative"));
  const alerting = v.trends.filter((t) => t.alerting);

  return (
    <>
      <div className="filters" style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
        <h2 style={{ margin: 0 }}>Operations</h2>
        <span className="note">
          Read-only. Refreshes every 5 minutes{updated ? `; updated ${updated.toLocaleTimeString()}` : ""}.
        </span>
        <button className="more" onClick={reload} disabled={loading}>{loading ? "Refreshing…" : "Refresh"}</button>
      </div>

      <div className="tiles">
        <div className="tile">
          <span className="tile-label">Served refits</span>
          <span className="tile-value num">{v.champions.length - failed.length}/{v.champions.length}</span>
          <span className="small dim">{failed.length ? `${failed.length} failed their gates` : "all passed their gates"}
            {stale.length ? `; ${stale.length} older than ${STALE_DAYS} days` : ""}</span>
        </div>
        <div className="tile">
          <span className="tile-label">Open problems</span>
          <span className={`tile-value num ${v.open_problems.length ? "worse" : ""}`}>{v.open_problems.length}</span>
          <span className="small dim">{v.monitor_at ? `monitors ran ${kickoffLocal(v.monitor_at)}` : "monitors have not run"}</span>
        </div>
        <div className="tile">
          <span className="tile-label">Five vs Phase 1a</span>
          <span className="tile-value num">{five ? signed(five.rel) : "—"}</span>
          <span className="small dim">{five ? `1X2 log loss, ${five.n} matches, [${signed(five.rel_lo)}, ${signed(five.rel_hi)}]` : "no scored matches yet"}</span>
        </div>
        <div className="tile">
          <span className="tile-label">API quota today</span>
          <span className="tile-value num">{today ? `${(100 * today.share).toFixed(0)}%` : "—"}</span>
          <span className="small dim">{today ? `${today.requests.toLocaleString()} of ${today.limit.toLocaleString()}; 14-day peak ${(100 * peak).toFixed(0)}%` : ""}</span>
        </div>
      </div>

      {v.open_problems.length > 0 && (
        <div className="panel error">
          <h3>Open problems</h3>
          <ul>{v.open_problems.map((p) => <li key={p} className="small">{p}</li>)}</ul>
        </div>
      )}

      <section className="panel">
        <h3>Champions and their latest refit</h3>
        <div className="table-wrap">
          <table className="scores">
            <thead>
              <tr><th>Area</th><th>Bundle</th><th>Model</th><th>Champion since</th><th>Latest refit (as of)</th><th>Age</th><th>Gates</th></tr>
            </thead>
            <tbody>
              {v.champions.map((c) => (
                <tr key={`${c.area}-${c.bundle}`}>
                  <td>{c.area}</td><td>{c.bundle}</td><td className="num">{c.model}</td>
                  <td>{c.champion_since ? dateLocal(c.champion_since) : "—"}</td>
                  <td>{c.refit_as_of ? kickoffLocal(c.refit_as_of) : "—"}</td>
                  <td className="num">{c.refit_age_days != null ? `${c.refit_age_days.toFixed(1)} d` : "—"}</td>
                  <td>
                    <span className={`tag ${c.refit_status === "ok" ? "s-ok" : c.refit_status ? "s-missing" : "s-not_modelled"}`}>
                      {c.refit_status === "ok" ? "pass" : c.refit_status ?? "none"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {(v.families ?? []).length > 0 && (
        <section className="panel">
          <h3>Baseline families <span className="dim">· Phase 1a point fits after C2, one refit per bundle</span></h3>
          <div className="table-wrap">
            <table className="scores">
              <thead>
                <tr><th>Family</th><th className="num">Champion leagues</th><th className="num" title="Champion leagues the live capture loads">Captured live</th>
                  <th className="num" title="Bundles with a live refit, of the family's bundles">Refitted</th><th>Latest refit (as of)</th><th className="num">Oldest</th><th>State</th></tr>
              </thead>
              <tbody>
                {(v.families ?? []).map((f) => {
                  const state = f.failed ? ["s-missing", `${f.failed} failed`]
                    : f.leagues === 0 ? ["s-not_modelled", "no champion"]
                    : f.captured === 0 ? ["s-not_modelled", "capture not on"]
                    : f.refitted < f.bundles ? ["s-limited", "waiting for Monday refits"]
                    : (f.oldest_age_days ?? 0) > STALE_DAYS ? ["s-stale", "stale"] : ["s-ok", "pass"];
                  return (
                    <tr key={f.family}>
                      <td>{f.name}</td>
                      <td className="num">{f.leagues}</td>
                      <td className="num">{f.captured}</td>
                      <td className="num">{f.refitted}/{f.bundles}</td>
                      <td>{f.latest_refit ? kickoffLocal(f.latest_refit) : "—"}</td>
                      <td className="num">{f.oldest_age_days != null ? `${f.oldest_age_days.toFixed(1)} d` : "—"}</td>
                      <td><span className={`tag ${state[0]}`}>{state[1]}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="note">Per-league detail, and why a league has no forecast, is on the <Link href="/coverage" className="team-link">Coverage</Link> page.</p>
        </section>
      )}

      <section className="panel">
        <h3>Score trends against the floor</h3>
        <p className="note">
          Production&apos;s last forecast before kickoff on every played league match, against Phase 1a refitted as of the
          same refit (the five bundles) or the league&apos;s base rate (C2). Negative favours production. An alert needs the
          whole cumulative interval above 0 and at least {MIN_N} matches.
          {alerting.length ? "" : " Nothing is alerting."}
        </p>
        {windows.length > 1 && (
          <div className="seg" role="group" aria-label="Window">
            <button aria-pressed={win === "cumulative"} onClick={() => setWin("cumulative")}>Since serving began</button>
            <button aria-pressed={win === "recent"} onClick={() => setWin("recent")}>Last 8 weeks</button>
          </div>
        )}
        {shown.length ? <TrendTable rows={shown} /> : <p className="note">No scored matches yet.</p>}
      </section>

      <section className="panel">
        <h3>API quota by day</h3>
        <p className="note">
          Capture&apos;s API-Football requests per UTC day against the {today?.limit.toLocaleString() ?? "daily"} limit; the
          upgrade trigger is {(100 * v.upgrade_trigger).toFixed(0)}% sustained. Manual backfills are not counted here.
        </p>
        <div className="table-wrap">
          <table className="scores">
            <thead><tr><th>Day (UTC)</th><th>Requests</th><th>Share</th><th aria-hidden="true"></th></tr></thead>
            <tbody>
              {[...v.quota].reverse().map((q) => (
                <tr key={q.day}>
                  <td className="num">{q.day}</td>
                  <td className="num">{q.requests.toLocaleString()}</td>
                  <td className="num">{(100 * q.share).toFixed(1)}%</td>
                  <td style={{ width: "40%" }} aria-hidden="true">
                    <div className="quota-bar">
                      <span style={{ width: `${Math.min(100, 100 * q.share)}%` }}
                        className={q.share >= v.upgrade_trigger ? "over" : ""} />
                      <i style={{ left: `${100 * v.upgrade_trigger}%` }} />
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <h3>Alert feed (last 14 days)</h3>
        <p className="note">Alerts sent, missed capture windows and job errors, newest first. A network blip is retried and alerts only if it repeats.</p>
        {v.alerts.length === 0 ? <p className="note">Nothing in the last 14 days.</p> : (
          <div className="table-wrap">
            <table className="scores">
              <thead><tr><th>When</th><th>Kind</th><th>Source</th><th>Detail</th></tr></thead>
              <tbody>
                {v.alerts.map((a, i) => (
                  <tr key={`${a.at}-${i}`}>
                    <td className="num">{kickoffLocal(a.at)}</td>
                    <td><span className={`tag ${a.kind === "error" ? "s-missing" : a.kind === "missed" ? "s-stale" : "s-limited"}`}>{a.kind}</span></td>
                    <td>{a.source}</td>
                    <td className="small" style={{ whiteSpace: "normal" }}>{a.text}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
