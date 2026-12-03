import type { PlayerRate } from "@/lib/types";

/** One statistic per row: the cold-start prior's 90% interval (grey) and the player's posterior
 * (accent) on the row's own scale, so the eye sees how far the record has moved the estimate. */
const W = 220;
const H = 26;

function Strip({ r }: { r: PlayerRate }) {
  const top = Math.max(r.hi, r.prior_hi) * 1.08 || 1;
  const x = (v: number) => (v / top) * W;
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img"
      aria-label={`${r.label}: ${r.rate.toFixed(3)} per 90 (90% ${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}); prior ${r.prior.toFixed(3)}`}>
      <line x1={0} x2={W} y1={H - 2} y2={H - 2} stroke="var(--line)" />
      <rect x={x(r.prior_lo)} y={4} width={Math.max(x(r.prior_hi) - x(r.prior_lo), 1)} height={6} rx={3} fill="var(--dim)" opacity={0.35} />
      <line x1={x(r.prior)} x2={x(r.prior)} y1={2} y2={12} stroke="var(--dim)" strokeWidth={2} />
      <rect x={x(r.lo)} y={14} width={Math.max(x(r.hi) - x(r.lo), 1)} height={6} rx={3} fill="var(--accent)" opacity={0.45} />
      <circle cx={x(r.rate)} cy={17} r={4} fill="var(--accent)" stroke="var(--panel)" strokeWidth={2} />
    </svg>
  );
}

const f = (v: number) => (v < 0.1 ? v.toFixed(3) : v.toFixed(2));

export function RateTable({ rates }: { rates: PlayerRate[] }) {
  return (
    <table className="scores player-rates">
      <thead>
        <tr>
          <th>Per 90</th>
          <th title="The player's rate: posterior mean and 90% interval">Rate</th>
          <th title="A new player's rate in this position and league: the cold-start prior, with its 90% interval">Prior</th>
          <th title="Grey: the prior's 90% interval and mean. Blue: the player's">Prior and player</th>
          <th title="How far the player's own record has moved the estimate: 0 is the prior alone, near 1 the record">Data weight</th>
          <th title="The statistic's total and the minutes behind it (in 90s) over the fit's window">Record</th>
        </tr>
      </thead>
      <tbody>
        {rates.map((r) => (
          <tr key={r.stat}>
            <td>{r.label}</td>
            <td className="num">{f(r.rate)} <span className="dim small">[{f(r.lo)}, {f(r.hi)}]</span></td>
            <td className="num dim">{f(r.prior)} <span className="small">[{f(r.prior_lo)}, {f(r.prior_hi)}]</span></td>
            <td><Strip r={r} /></td>
            <td className="num">
              {r.fixed ? <span className="dim small" title="Goalkeepers have no player term for this statistic: the rate is the position's">none (goalkeeper)</span> : (
                <span className="weight">
                  <span className="weight-bar"><span style={{ width: `${Math.round(r.weight * 100)}%` }} /></span>
                  {r.weight.toFixed(2)}{r.mostly_prior && <span className="tag small" style={{ ["--c" as string]: "var(--limited)" }} title="Weight under 0.5: the estimate is still mostly the prior">mostly prior</span>}
                </span>
              )}
            </td>
            <td className="num dim small">{r.count} in {r.nineties.toFixed(1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
