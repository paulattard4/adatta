"use client";
import { ProbCell } from "@/components/Prob";
import { cameIn, type Gap, type Mkt } from "@/lib/format";
import type { Selection } from "@/lib/types";

/** D81 Part 2: the market switcher. "main" is each row's own 1X2, Goals 2.5 and BTTS; the
 * others ask the API for that group's served selections (`?markets=`). */
export const GROUPS: [string, string][] = [
  ["main", "Main"], ["goals", "Goal lines"], ["half", "Half time"], ["score", "Correct score"],
  ["result", "Double chance & handicaps"], ["team", "Team goals"],
];
export const GROUP_KEYS = GROUPS.map(([k]) => k);

/** Why a row has nothing in a group: rule 8, a market is shown only where it passed its test. */
const WHY: Record<string, string> = {
  goals: "Only the lines that passed their calibration check for this competition are shown (D81).",
  half: "Half-time markets were judged on the five bundles' league matches only (P3b-2): cup ties, the C2 leagues and internationals have none.",
  score: "Correct score passed on the five bundles' league matches (D81); not judged for the C2 leagues, cup ties or internationals.",
  result: "Shown where each market passed its check (D81): league matches of the five bundles and, a smaller set, the C2 leagues; none for cup ties or internationals.",
  team: "Shown where each market passed its check (D81): league matches of the five bundles and the C2 leagues; none for cup ties or internationals.",
};

const SEL: Record<string, string> = {
  home: "Home", draw: "Draw", away: "Away", over: "Over", under: "Under", yes: "Yes", no: "No",
};
const HT: Record<string, string> = { "1": "H", X: "D", "2": "A" };
const selLabel = (s: Selection) =>
  s.market === "HTFT" ? s.selection.split("/").map((x) => HT[x] ?? x).join("/") : SEL[s.selection] ?? s.selection;
const SHORT: Record<string, string> = {
  OU: "Goals", HT1X2: "HT result", HTFT: "HT/FT", HTOU: "HT goals", SCORE: "Score", DC: "Double chance",
  DNB: "Draw no bet", AH: "Asian hcp", EH: "Euro hcp", TTH: "Home goals", TTA: "Away goals",
  CLEANH: "Home clean sheet", CLEANA: "Away clean sheet",
};

export function MarketSwitch({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <span className="seg market-switch" role="group" aria-label="Markets shown">
      {GROUPS.map(([k, label]) => (
        <button key={k} type="button" aria-pressed={value === k} onClick={() => onChange(k)}>{label}</button>
      ))}
    </span>
  );
}

const sign = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x)}`;

/** A cell's label, as the main markets name theirs: the market, then the selection. */
function cellLabel(s: Selection): string {
  const l = s.line ?? 0;
  switch (s.market) {
    case "OU": return `Goals ${l} ${SEL[s.selection]}`;
    case "HTOU": return `HT goals ${l} ${SEL[s.selection]}`;
    case "TTH": return `Home ${l} ${SEL[s.selection]}`;
    case "TTA": return `Away ${l} ${SEL[s.selection]}`;
    case "AH": return s.selection === "home" ? `Home ${sign(l)}` : `Away ${sign(-l)}`;
    case "EH": return `Hcp ${sign(l)} ${SEL[s.selection]}`;
    case "DC": return { "1X": "Home or draw", "12": "Home or away", X2: "Draw or away" }[s.selection] ?? s.selection;
    case "DNB": return `No draw ${SEL[s.selection]}`;
    case "CLEANH": return `Home clean sheet ${SEL[s.selection]}`;
    case "CLEANA": return `Away clean sheet ${SEL[s.selection]}`;
    case "HT1X2": return `HT ${{ "1": "Home", X: "Draw", "2": "Away" }[s.selection] ?? s.selection}`;
    case "HTFT": return `HT/FT ${selLabel(s)}`;
    case "SCORE": return `Score ${s.selection}`;
    default: return `${SHORT[s.market] ?? s.market} ${selLabel(s)}`;
  }
}

/** One row's selections of a group, laid out as the main markets are: one compact cell per
 * selection in the same five columns, wrapping onto further lines. A two-way market shows one
 * cell, as Goals 2.5 and BTTS do: on a played match the side that came in, otherwise over /
 * yes / home. `pick` (an upcoming match's correct scores) adds the biggest gap in its own cell.
 * `noGap` (a trial forecast, D111) marks none. */
export function GroupCells({ group, sels, result, pick, noGap = false }:
  { group: string; sels: Selection[]; result?: { home: number; away: number; ht?: [number, number] | null } | null;
    pick?: Selection | null; noGap?: boolean }) {
  if (sels.length === 0) {
    return <span className="group-cells group-none dim" title={WHY[group]}>Not forecast for this competition</span>;
  }
  const byMarket = new Map<string, Selection[]>();
  for (const s of sels) {
    const k = `${s.market} ${s.line ?? ""}`;
    byMarket.set(k, [...(byMarket.get(k) ?? []), s]);
  }
  const gapOf = (s: Selection): Gap | undefined =>
    !noGap && s.mkt && s.prob.p - s.mkt.p > 0 ? { diff: s.prob.p - s.mkt.p, market: s.mkt.p } : undefined;
  const mktOf = (s: Selection): Mkt | undefined => s.mkt
    ? { p: s.mkt.p, price: { mean: s.mkt.mean, best: s.mkt.best }, books: s.mkt.books }
    : undefined;
  const cells: Selection[] = [];
  for (const xs of byMarket.values()) {
    const twoWay = xs.length === 2 && !["SCORE", "HTFT"].includes(xs[0].market);
    if (!twoWay) { cells.push(...xs); continue; }
    // as Goals 2.5: the side we rate above the market, else the one that came in, else the first
    const above = xs.find((x) => gapOf(x));
    const came = result != null ? xs.find((x) => cameIn(x, result.home, result.away, result.ht)) : undefined;
    cells.push(above ?? came ?? xs[0]);
  }
  return (
    <span className="group-cells">
      {cells.map((s) => {
        const hit = result != null && cameIn(s, result.home, result.away, result.ht);
        const gap = gapOf(s);
        return (
          <div key={`${s.market}${s.line}${s.selection}`} className={hit ? "played-cell hit" : "played-cell"}>
            <ProbCell prob={s.prob} label={cellLabel(s)} compact odds cameIn={hit} gap={gap} won={hit && !!gap} mkt={mktOf(s)} status={s.status} />
          </div>
        );
      })}
      {pick && (
        <div className="played-cell pick">
          <ProbCell prob={pick.prob} label={`Top gap ${pick.selection}`} compact odds gap={gapOf(pick)} mkt={mktOf(pick)} />
        </div>
      )}
    </span>
  );
}
