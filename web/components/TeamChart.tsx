"use client";
import { useState } from "react";
import type { TeamMarker, TeamPoint } from "@/lib/types";

/** One team term over the champion's refits (D89): the posterior mean with its 90% band,
 * one series on one axis, the title names it. Season starts are dotted rules, manager
 * changes dashed; points from a refit with under 10 training matches are hollow. */

const W = 760, H = 260, PAD = { l: 48, r: 12, t: 14, b: 30 };
const iw = W - PAD.l - PAD.r, ih = H - PAD.t - PAD.b;
export type TermKey = "strength" | "attack" | "defence" | "home" | "openness";

export function TeamTrajectory({ points: all, markers, term }: { points: TeamPoint[]; markers: TeamMarker[]; term: TermKey }) {
  const [hover, setHover] = useState<TeamPoint | null>(null);
  // D93: a term a model doesn't have is absent; a point fit (C2, D54) has no band
  const points = all.filter((p) => p[term] != null);
  if (points.length === 0) return null;
  const v = (p: TeamPoint) => p[term]!;
  const banded = points.some((p) => v(p).lo != null);
  const t = (p: TeamPoint) => new Date(p.as_of).getTime();
  const t0 = t(points[0]), t1 = t(points.at(-1)!);
  const x = (ms: number) => PAD.l + (t1 === t0 ? iw / 2 : ((ms - t0) / (t1 - t0)) * iw);
  const vals = points.flatMap((p) => [v(p).lo ?? v(p).mean, v(p).hi ?? v(p).mean]);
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
            {banded && r.length > 1 && <polygon className="band"
              points={[...r.map((p) => `${x(t(p))},${y(v(p).hi ?? v(p).mean)}`), ...r.slice().reverse().map((p) => `${x(t(p))},${y(v(p).lo ?? v(p).mean)}`)].join(" ")} />}
            <polyline className="line" points={r.map((p) => `${x(t(p))},${y(v(p).mean)}`).join(" ")} />
            {r.length === 1 && <>
              {v(r[0]).lo != null && <line x1={x(t(r[0]))} x2={x(t(r[0]))} y1={y(v(r[0]).lo!)} y2={y(v(r[0]).hi!)} className="line" />}
              <circle cx={x(t(r[0]))} cy={y(v(r[0]).mean)} r={3} className="dot-mark" />
            </>}
          </g>
        ))}
        {points.map((p) => (
          <g key={p.as_of} onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}>
            <rect x={x(t(p)) - Math.max(3, iw / points.length / 2)} y={PAD.t} width={Math.max(6, iw / points.length)} height={ih} className="hit" />
            {(p.prior_dominated || hover === p) && <circle cx={x(t(p))} cy={y(v(p).mean)} r={3.5} className={p.prior_dominated ? "dot-hollow" : "dot-mark"} />}
          </g>
        ))}
        {years.map((yr) => {
          const ms = Date.UTC(Number(yr), 0, 1);
          return ms >= t0 && ms <= t1 ? <text key={yr} x={x(ms)} y={H - 10} className="tick" textAnchor="middle">{yr}</text> : null;
        })}
      </svg>
      <figcaption className="dim">
        {hover
          ? <>{hover.as_of.slice(0, 10)} ({hover.source === "live" ? "live refit" : "refit"}): <span className="num">{v(hover).mean >= 0 ? "+" : ""}{v(hover).mean.toFixed(3)}</span>
              {v(hover).lo != null ? <> [<span className="num">{v(hover).lo!.toFixed(3)}</span>, <span className="num">{v(hover).hi!.toFixed(3)}</span>]</> : " (point fit, no interval)"}
              {hover.n_train != null && <>; {hover.n_train} training matches{hover.prior_dominated ? " (prior-dominated)" : ""}</>}
              {hover.rank_strength !== null && <>; strength rank {hover.rank_strength} of {hover.n_league}</>}
              {hover.rank_world != null && <> ({hover.rank_world} of {hover.n_world} overall)</>}</>
          : points[0].n_train == null
            ? "Posterior mean per refit, 90% band; a lone point is a refit after a gap, with its interval as a bar. Hover a refit."
            : banded
            ? "Posterior mean per refit, 90% band. Dotted rules: season starts; dashed: manager changes; hollow dots: fewer than 10 training matches. Hover a refit."
            : "Point fit per refit: no interval (D54). Dotted rules: season starts; dashed: manager changes; hollow dots: fewer than 10 training matches. Hover a refit."}
      </figcaption>
    </figure>
  );
}
