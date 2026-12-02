"use client";
import { useState } from "react";
import type { TeamMarker, TeamPoint } from "@/lib/types";

/** One team term over the champion's refits (D89): the posterior mean with its 90% band,
 * one series on one axis, the title names it. Season starts are dotted rules, manager
 * changes dashed; points from a refit with under 10 training matches are hollow. */

const W = 760, H = 260, PAD = { l: 48, r: 12, t: 14, b: 30 };
const iw = W - PAD.l - PAD.r, ih = H - PAD.t - PAD.b;
export type TermKey = "strength" | "attack" | "defence" | "home";

export function TeamTrajectory({ points, markers, term }: { points: TeamPoint[]; markers: TeamMarker[]; term: TermKey }) {
  const [hover, setHover] = useState<TeamPoint | null>(null);
  if (points.length === 0) return null;
  const t = (p: TeamPoint) => new Date(p.as_of).getTime();
  const t0 = t(points[0]), t1 = t(points.at(-1)!);
  const x = (ms: number) => PAD.l + (t1 === t0 ? iw / 2 : ((ms - t0) / (t1 - t0)) * iw);
  const vals = points.flatMap((p) => [p[term].lo, p[term].hi]);
  const top = Math.max(...vals, 0), bot = Math.min(...vals, 0);
  const span = top - bot || 0.1;
  const y = (v: number) => PAD.t + ((top - v) / span) * ih;
  // break the band and line over gaps longer than 10 weeks (summers without refits)
  const runs: TeamPoint[][] = [];
  points.forEach((p, i) => {
    if (i === 0 || t(p) - t(points[i - 1]) > 70 * 86_400_000) runs.push([p]);
    else runs.at(-1)!.push(p);
  });
  const ticks = [top, (top + bot) / 2, bot];
  const years = [...new Set(points.map((p) => p.as_of.slice(0, 4)))];
  return (
    <figure className="chart chart-wide">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${term} by refit with its 90% interval`}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={PAD.l} x2={PAD.l + iw} y1={y(v)} y2={y(v)} className="grid" />
            <text x={PAD.l - 6} y={y(v) + 4} className="tick" textAnchor="end">{v >= 0 ? "+" : ""}{v.toFixed(2)}</text>
          </g>
        ))}
        <line x1={PAD.l} x2={PAD.l + iw} y1={y(0)} y2={y(0)} className="ref" />
        {markers.filter((m) => new Date(m.at).getTime() >= t0).map((m) => (
          <line key={m.at + m.label} x1={x(new Date(m.at).getTime())} x2={x(new Date(m.at).getTime())} y1={PAD.t} y2={PAD.t + ih}
                className={m.kind === "season" ? "mark-season" : "mark-manager"}><title>{m.label}</title></line>
        ))}
        {runs.map((r) => (
          <g key={r[0].as_of}>
            {r.length > 1 && <polygon className="band"
              points={[...r.map((p) => `${x(t(p))},${y(p[term].hi)}`), ...r.slice().reverse().map((p) => `${x(t(p))},${y(p[term].lo)}`)].join(" ")} />}
            <polyline className="line" points={r.map((p) => `${x(t(p))},${y(p[term].mean)}`).join(" ")} />
          </g>
        ))}
        {points.map((p) => (
          <g key={p.as_of} onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}>
            <rect x={x(t(p)) - Math.max(3, iw / points.length / 2)} y={PAD.t} width={Math.max(6, iw / points.length)} height={ih} className="hit" />
            {(p.prior_dominated || hover === p) && <circle cx={x(t(p))} cy={y(p[term].mean)} r={3.5} className={p.prior_dominated ? "dot-hollow" : "dot-mark"} />}
          </g>
        ))}
        {years.map((yr) => {
          const ms = Date.UTC(Number(yr), 0, 1);
          return ms >= t0 && ms <= t1 ? <text key={yr} x={x(ms)} y={H - 10} className="tick" textAnchor="middle">{yr}</text> : null;
        })}
      </svg>
      <figcaption className="dim">
        {hover
          ? <>{hover.as_of.slice(0, 10)} ({hover.source === "live" ? "live refit" : "refit"}): <span className="num">{hover[term].mean >= 0 ? "+" : ""}{hover[term].mean.toFixed(3)}</span> [<span className="num">{hover[term].lo.toFixed(3)}</span>, <span className="num">{hover[term].hi.toFixed(3)}</span>]; {hover.n_train} training matches{hover.prior_dominated ? " (prior-dominated)" : ""}{hover.rank_strength !== null && <>; strength rank {hover.rank_strength} of {hover.n_league}</>}</>
          : "Posterior mean per refit, 90% band. Dotted rules: season starts; dashed: manager changes; hollow dots: fewer than 10 training matches. Hover a refit."}
      </figcaption>
    </figure>
  );
}
