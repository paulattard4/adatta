"use client";
import { useState } from "react";
import type { BtBin, BtMonth } from "@/lib/types";

/** The backtest explorer's charts (D88): three series, one axis each, the naive base rate on
 * every chart. Identity is never colour alone: a legend, a line style per series, and the
 * hover text names each value. */

const W = 560, H = 260, PAD = { l: 48, r: 12, t: 12, b: 30 };
const iw = W - PAD.l - PAD.r, ih = H - PAD.t - PAD.b;
export const SERIES = [
  { key: "model", label: "Model", cls: "s-model" },
  { key: "reference", label: "Reference", cls: "s-ref" },
  { key: "naive", label: "Naive base rate", cls: "s-naive" },
] as const;

export function Legend({ names }: { names: Record<string, string> }) {
  return (
    <div className="bt-legend small">
      {SERIES.map((s) => (
        <span key={s.key}><svg width="22" height="8" aria-hidden><line x1="1" x2="21" y1="4" y2="4" className={s.cls} /></svg>{s.label}: {names[s.key]}</span>
      ))}
    </div>
  );
}

/** Mean score by kickoff month, lower is better; the model's 95% interval as a band. */
export function MonthlyScores({ points, metric }: { points: BtMonth[]; metric: string }) {
  const [hover, setHover] = useState<BtMonth | null>(null);
  if (points.length === 0) return null;
  // the axis follows the three lines; a thin month's wide band is clipped to it, not the
  // other way round (a summer month of a few matches would flatten every other month)
  const vals = points.flatMap((p) => [p.model, p.reference, p.naive]).filter((v): v is number => v !== null);
  const pad = 0.15 * ((Math.max(...vals) - Math.min(...vals)) || 0.01);
  const top = Math.max(...vals) + pad, bot = Math.min(...vals) - pad;
  const span = top - bot;
  const clip = (v: number) => Math.min(top, Math.max(bot, v));
  const x = (i: number) => PAD.l + (points.length === 1 ? iw / 2 : (i / (points.length - 1)) * iw);
  const y = (v: number) => PAD.t + ((top - v) / span) * ih;
  const path = (k: "model" | "reference" | "naive") =>
    points.map((p, i) => (p[k] === null ? null : `${x(i)},${y(p[k]!)}`)).filter(Boolean).join(" ");
  const banded = points.map((p, i) => ({ p, i })).filter(({ p }) => p.lo !== null && p.hi !== null);
  const band = banded.length > 1
    ? [...banded.map(({ p, i }) => `${x(i)},${y(clip(p.hi!))}`), ...banded.slice().reverse().map(({ p, i }) => `${x(i)},${y(clip(p.lo!))}`)].join(" ")
    : null;
  const ticks = [top, (top + bot) / 2, bot];
  const every = Math.max(1, Math.ceil(points.length / 8));
  return (
    <figure className="chart chart-wide">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Mean ${metric} by month: model, reference and the naive base rate`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={PAD.l + iw} y1={y(t)} y2={y(t)} className="grid" />
            <text x={PAD.l - 6} y={y(t) + 4} className="tick" textAnchor="end">{t.toFixed(3)}</text>
          </g>
        ))}
        {band && <polygon points={band} className="band" />}
        <polyline points={path("naive")} className="s-naive" fill="none" />
        <polyline points={path("reference")} className="s-ref" fill="none" />
        <polyline points={path("model")} className="s-model" fill="none" />
        {points.map((p, i) => (
          <g key={p.month} onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}>
            <rect x={x(i) - Math.max(6, iw / points.length / 2)} y={PAD.t} width={Math.max(12, iw / points.length)} height={ih} className="hit" />
            {hover === p && p.model !== null && <circle cx={x(i)} cy={y(p.model)} r={4} className="dot-mark" />}
            {i % every === 0 && <text x={x(i)} y={H - 10} className="tick" textAnchor="middle">{p.month.slice(2)}</text>}
          </g>
        ))}
      </svg>
      <figcaption className="dim">
        {hover
          ? <>{hover.month}: <span className="num">{hover.n}</span> matches; model <span className="num">{hover.model?.toFixed(4)}</span>{hover.lo !== null && <> [{hover.lo.toFixed(4)}, {hover.hi!.toFixed(4)}]</>}, reference <span className="num">{hover.reference?.toFixed(4)}</span>, naive <span className="num">{hover.naive?.toFixed(4)}</span></>
          : `Mean ${metric} per month (lower is better), warm matches; the band is the model's 95% interval. Hover a month.`}
      </figcaption>
    </figure>
  );
}

/** Forecast against observed by tenth, three series; the diagonal is perfect calibration. */
export function ReliabilityThree({ bins, outcome }: { bins: Record<"model" | "reference" | "naive", BtBin[]>; outcome: string }) {
  const [hover, setHover] = useState<{ s: string; b: BtBin } | null>(null);
  const MIN_LINE = 20; // a tenth with fewer forecasts is a dot only, not joined to the line
  const S = 300, P = 36, is = S - P - 10;
  const x = (p: number) => P + p * is;
  const y = (p: number) => 10 + (1 - p) * is;
  const all = [...bins.model, ...bins.reference, ...bins.naive];
  const nmax = Math.max(1, ...all.map((b) => b.n));
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <figure className="chart chart-rel">
      <svg viewBox={`0 0 ${S} ${S + 20}`} role="img" aria-label={`Calibration of ${outcome}: model, reference and the naive base rate`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} className="grid" />
            <text x={x(0) - 4} y={y(t) + 4} className="tick" textAnchor="end">{Math.round(t * 100)}</text>
            <text x={x(t)} y={S + 8} className="tick" textAnchor="middle">{Math.round(t * 100)}</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="ref" />
        {SERIES.map((s) => (
          <g key={s.key}>
            <polyline points={bins[s.key].filter((b) => b.n >= MIN_LINE).map((b) => `${x(b.predicted)},${y(b.observed)}`).join(" ")} className={s.cls} fill="none" />
            {bins[s.key].map((b) => (
              <g key={b.lo} onMouseEnter={() => setHover({ s: s.label, b })} onMouseLeave={() => setHover(null)}>
                <circle cx={x(b.predicted)} cy={y(b.observed)} r={10} className="hit" />
                <circle cx={x(b.predicted)} cy={y(b.observed)} r={2.5 + 4 * Math.sqrt(b.n / nmax)} className={`${s.cls}-dot`} />
              </g>
            ))}
          </g>
        ))}
      </svg>
      <figcaption className="dim">
        {hover
          ? <>{hover.s}, forecasts {Math.round(hover.b.lo * 100)}–{Math.round(hover.b.hi * 100)}%: said <span className="num">{(hover.b.predicted * 100).toFixed(1)}%</span>, happened <span className="num">{(hover.b.observed * 100).toFixed(1)}%</span> of <span className="num">{hover.b.n}</span></>
          : `${outcome}: forecast % across, happened % up; on the diagonal is calibrated. Tenths with under ${MIN_LINE} forecasts are dots only. Hover a dot.`}
      </figcaption>
    </figure>
  );
}
