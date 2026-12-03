import type { CoverageCap } from "@/lib/types";

/** A capability cell (D92): status as colour and word, never colour alone; the audit's
 * coverage ratio and date on hover. */
const WORD: Record<string, string> = { available: "yes", partial: "part", absent: "no", unknown: "?", "not audited": "–" };

export function CapCell({ c, ratio = false }: { c: CoverageCap; ratio?: boolean }) {
  const s = c.cell.status.replace(" ", "-");
  const pct = c.cell.ratio != null ? `${Math.round(100 * c.cell.ratio)}%` : null;
  const title = `${c.label}: ${c.cell.status}${pct ? ` (${pct} of sampled matches)` : ""}${c.cell.audited_at ? `, audited ${c.cell.audited_at.slice(0, 10)}` : ""}`;
  return (
    <span className={`cov-cell cov-${s}`} title={title}>
      {ratio && pct && c.cell.status !== "available" ? pct : WORD[c.cell.status] ?? c.cell.status}
    </span>
  );
}

export function CovLegend() {
  return (
    <span className="cov-legend small dim">
      {["available", "partial", "absent", "unknown", "not audited"].map((s) => (
        <span key={s}><span className={`cov-cell cov-${s.replace(" ", "-")}`}>{WORD[s]}</span> {s}</span>
      ))}
    </span>
  );
}
