import { TrialBadge } from "@/components/Badges";
import { ProbCell } from "@/components/Prob";
import { interval, kickoffLocal, pct } from "@/lib/format";
import type { Qualify } from "@/lib/types";

const HOW: [string, string][] = [["90", "in normal time"], ["et", "in extra time"], ["pens", "on penalties"]];

/** Stage D v2: who goes through, and how, beside the 90' forecast. */
export function GoingThrough({ q, home, away, odds }: { q: Qualify; home: string; away: string; odds: boolean }) {
  const legs = q.legs.length > 1;
  return (
    <>
      <div className="markets">
        <div className="market">
          <div className="market-name">To go through <span className="dim">· {q.stage}</span>{q.trial && <> <TrialBadge note={q.trial} /></>}</div>
          <div className="market-sels">
            <ProbCell prob={q.home} label={home} odds={odds} />
            <ProbCell prob={q.away} label={away} odds={odds} />
          </div>
        </div>
      </div>
      <table className="history qualify-path">
        <thead><tr><th>How</th><th className="r">{home}</th><th className="r">{away}</th></tr></thead>
        <tbody>
          {HOW.map(([k, label]) => k === "et" && q.extra_time === false ? (
            <tr key={k}>
              <td>{label}</td>
              <td colSpan={2} className="r dim">none in this round: a draw goes straight to penalties</td>
            </tr>
          ) : (
            <tr key={k}>
              <td>{k === "90" && legs ? "on aggregate" : label}</td>
              {["home", "away"].map((s) => {
                const p = q.path[`${s}_${k}`];
                return <td key={s} className="num r">{pct(p.p)} <span className="dim">{interval(p.lo, p.hi)}</span></td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {legs && (
        <p className="dim qualify-legs">
          {q.round}: {q.legs.map((l, i) => (
            <span key={l.match_id}>{i > 0 && " · "}leg {i + 1} {l.home} v {l.away}, {l.score ?? kickoffLocal(l.kickoff)}</span>
          ))}
        </p>
      )}
      <p className="dim">{q.label}. {q.trial ? `${q.trial} Posterior mean and 90% interval.` : `${q.milestone} projection, posterior mean and 90% interval.`}</p>
    </>
  );
}
