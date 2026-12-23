import type { MarketPrice, Prob } from "@/lib/types";

export const pct = (p: number, digits = 1) => (100 * p).toFixed(digits);

/** A date as YYYY-MM-DD in the viewer's own time zone (the date pickers' format). */
export const localDay = (d: Date) =>
  `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

/** A 90% interval as "lo–hi" in %; empty for a point forecast (the C2 baseline, D54). */
export const interval = (lo: number | null, hi: number | null, digits = 1) =>
  lo == null || hi == null ? "" : `${pct(lo, digits)}–${pct(hi, digits)}`;

/** A competition's tier as shown beside its name: "1" -> "tier 1", "cup", "national teams". */
export const tierLabel = (tier: string | null | undefined) =>
  !tier ? "" : /^\d+$/.test(tier) ? `tier ${tier}` : tier === "national" ? "national teams" : tier;

/** FIFA-style codes for the competitions' countries, so two leagues of one name (Premier
 * League, tier 1) are told apart. A country not listed shows its first three letters, so every
 * configured country is listed (tests/test_web_country_codes.py). */
const COUNTRY_CODE: Record<string, string> = {
  Albania: "ALB", Andorra: "AND", Armenia: "ARM", Austria: "AUT", Azerbaijan: "AZE",
  Belarus: "BLR", Belgium: "BEL", Bosnia: "BIH", Bulgaria: "BUL", Croatia: "CRO", Cyprus: "CYP",
  "Czech-Republic": "CZE", Denmark: "DEN", England: "ENG", Europe: "UEFA", Finland: "FIN",
  France: "FRA", Georgia: "GEO", Germany: "GER", Gibraltar: "GIB", Greece: "GRE", Hungary: "HUN",
  Iceland: "ISL", Ireland: "IRL", Israel: "ISR", Italy: "ITA", Kazakhstan: "KAZ", Kosovo: "KVX",
  Latvia: "LVA", Lithuania: "LTU", Macedonia: "MKD", Malta: "MLT", Moldova: "MDA",
  Montenegro: "MNE", Netherlands: "NED", "Northern-Ireland": "NIR", Norway: "NOR", Poland: "POL",
  Portugal: "POR", Romania: "ROU", Russia: "RUS", "San-Marino": "SMR", Scotland: "SCO",
  Serbia: "SRB", Slovakia: "SVK", Slovenia: "SVN", Spain: "ESP", Sweden: "SWE",
  Switzerland: "SUI", Turkey: "TUR", Ukraine: "UKR", Wales: "WAL", "Faroe-Islands": "FRO",
  Luxembourg: "LUX", Estonia: "EST", Liechtenstein: "LIE", World: "INT",
  // outside Europe (added 2026-12-20): FIFA codes, so no two countries share one
  Algeria: "ALG", Argentina: "ARG", Australia: "AUS", Bangladesh: "BAN", Bolivia: "BOL",
  Brazil: "BRA", Chile: "CHI", Colombia: "COL", "Costa-Rica": "CRC", Ecuador: "ECU", Egypt: "EGY",
  "El-Salvador": "SLV", Ghana: "GHA", Guatemala: "GUA", Honduras: "HON", India: "IND",
  Indonesia: "IDN", Iran: "IRN", Jamaica: "JAM", Japan: "JPN", Lebanon: "LBN", Malaysia: "MAS",
  Mexico: "MEX", Morocco: "MAR", Nicaragua: "NCA", Panama: "PAN", Paraguay: "PAR", Peru: "PER",
  Qatar: "QAT", "Saudi-Arabia": "KSA", "South-Africa": "RSA", "South-Korea": "KOR",
  Thailand: "THA", Tunisia: "TUN", USA: "USA", "United-Arab-Emirates": "UAE", Uruguay: "URU",
  Uzbekistan: "UZB", Venezuela: "VEN", Vietnam: "VIE",
};
export const countryCode = (country: string | null | undefined) =>
  !country ? "" : COUNTRY_CODE[country] ?? country.replace(/[^A-Za-z]/g, "").slice(0, 3).toUpperCase();

/** A country as the provider spells it, for reading: "Northern-Ireland" is Northern Ireland. */
export const countryName = (country: string | null | undefined) => (country ?? "").replace(/-/g, " ");

/** "a", "a and b", "a, b and c" (or "or"). */
export const listJoin = (xs: string[], and = "and") =>
  xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} ${and} ${xs[xs.length - 1]}`;

/** The match clock from the provider's live status: 63', 45+2', HT, Pens... */
export function liveClock(status: string, elapsed: number | null, extra: number | null): string {
  const named: Record<string, string> = { HT: "HT", BT: "Break", P: "Pens", SUSP: "Susp.", INT: "Int." };
  if (named[status]) return named[status];
  if (elapsed == null) return status;
  return extra ? `${elapsed}+${extra}'` : `${elapsed}'`;
}

export const timeLocal = (iso: string) =>
  new Date(iso).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });

/** Fair decimal odds 1/p, no margin. Below p = 0.001 the price says little, so ">1000". */
export const fairOdds = (p: number) => (p < 0.001 ? ">1000" : (1 / p).toFixed(2));

/** The odds interval of a probability interval: 1/p is decreasing, so 1/hi to 1/lo. */
export const oddsInterval = (lo: number | null, hi: number | null) =>
  lo == null || hi == null ? "" : `${fairOdds(hi)}–${fairOdds(lo)}`;

/** Principle 10: no betting-facing output for youth levels without review. */

const CAP_LABELS: Record<string, string> = {
  has_lineups: "Lineups", has_player_match_stats: "Player stats", has_xg: "xG",
  has_corners_data: "Corners", has_cards_data: "Cards", has_half_split_stats: "Half-split",
  has_referee_history: "Referees", has_shot_stats: "Shots",
};

export const capLabel = (c: string) => CAP_LABELS[c];

export const kickoffLocal = (iso: string) =>
  new Date(iso).toLocaleString(undefined, {
    weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
  });

export const dateLocal = (iso: string) =>
  new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

export function countdown(iso: string, now: number): string {
  const s = Math.round((new Date(iso).getTime() - now) / 1000);
  if (s <= 0) return "kicked off";
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d > 0 ? `${d}d ${h}h ${m}m` : `${h}h ${m}m ${s % 60}s`;
}

export const MARKET_LABEL: Record<string, string> = {
  "1X2": "Match result", OU: "Total goals", BTTS: "Both teams score",
  HT1X2: "Half-time result", HTFT: "Half time / full time", HTOU: "Half-time goals",
  // D81: derived from the same score matrix, served where each passed its check
  DC: "Double chance", DNB: "Draw no bet", AH: "Asian handicap", EH: "European handicap",
  TTH: "Home team goals", TTA: "Away team goals", CLEANH: "Home clean sheet",
  CLEANA: "Away clean sheet", SCORE: "Correct score",
};

/** The markets every fixture has; the rest are D81's derived markets ("More markets"). */
export const MAIN_MARKETS = ["1X2", "OU 1.5", "OU 2.5", "OU 3.5", "BTTS"];

/** The half markets (P3b-2): shown in their own panel, not with the 90-minute markets. */
export const HALF_MARKETS = ["HT1X2", "HTFT", "HTOU"];

/** Whether a selection came in at this 90-minute score (1X2, over/under a line, BTTS). */
export function cameIn(s: { market: string; line: number | null; selection: string }, h: number, a: number,
                       ht?: [number, number] | null): boolean {
  const d = h - a, line = s.line ?? 0;
  const side = (x: boolean, yes = "home", no = "away") => s.selection === (x ? yes : no);
  const res = (x: number) => (x > 0 ? "1" : x < 0 ? "2" : "X");
  switch (s.market) {
    // the half-time markets settle on the half-time score (P3b-2); without one, nothing came in
    case "HT1X2": return ht != null && s.selection === res(ht[0] - ht[1]);
    case "HTOU": return ht != null && (ht[0] + ht[1] > line) === (s.selection === "over");
    case "HTFT": return ht != null && s.selection === `${res(ht[0] - ht[1])}/${res(d)}`;
    case "1X2": return s.selection === (d > 0 ? "home" : d < 0 ? "away" : "draw");
    case "OU": return (h + a > line) === (s.selection === "over");
    case "BTTS": return (h > 0 && a > 0) === (s.selection === "yes");
    // D81's derived markets (adatta.sim.derived.outcome)
    case "DC": return s.selection === "1X" ? d >= 0 : s.selection === "12" ? d !== 0 : d <= 0;
    case "DNB": return d !== 0 && side(d > 0); // a draw voids it: nothing comes in
    case "AH": return side(d + line > 0);
    case "EH": { const x = d + line; return s.selection === (x > 0 ? "home" : x < 0 ? "away" : "draw"); }
    case "TTH": return (h > line) === (s.selection === "over");
    case "TTA": return (a > line) === (s.selection === "over");
    case "CLEANH": return (a === 0) === (s.selection === "yes");
    case "CLEANA": return (h === 0) === (s.selection === "yes");
    case "SCORE": return s.selection === (h > 5 || a > 5 ? "other" : `${h}-${a}`);
    default: return false;
  }
}

/** A derived market's line as people read it: a handicap is the home side's. */
export const lineLabel = (market: string, line: number | null) =>
  line == null ? "" : market === "AH" || market === "EH" ? ` (home ${line > 0 ? "+" : ""}${line})` : ` ${line}`;

/** The other side of a two-way market: 1 − p, the interval flipped. */
export const complement = (x: Prob) =>
  ({ p: 1 - x.p, lo: x.hi == null ? null : 1 - x.hi, hi: x.lo == null ? null : 1 - x.lo });

/** The selection of one market whose probability is furthest above the market's (ours − the
 * de-margined market), if any is above it; null when none is or the market has no price.
 * Display only: odds never reach the model (principle 1). */
export function topGap<K extends string>(ours: Record<K, number>, market: NoInfer<Record<K, number | null | undefined>>):
  { key: K; diff: number; market: number } | null {
  let best: { key: K; diff: number; market: number } | null = null;
  for (const key of Object.keys(ours) as K[]) {
    const m = market[key];
    if (m == null) return null;
    const diff = ours[key] - m;
    if (diff > 0 && (best === null || diff > best.diff)) best = { key, diff, market: m };
  }
  return best;
}

/** The two selections of a yes/no market from the probability of the first. */
export const twoWay = (p: number | null | undefined) => (p == null ? null : { yes: p, no: 1 - p });

/** A gap as signed percentage points: "+3.2". */
export const gapPts = (d: number) => `${d >= 0 ? "+" : "−"}${Math.abs(100 * d).toFixed(1)}`;

export type Gap = { diff: number; market: number };

/** The selection of a yes/no market to show: the one we rate furthest above the market when it
 * has a price (with its gap), else `fallback`. `p` is our probability of yes. */
export function twoWayPick(p: Prob, price: number | null | undefined, fallback: "yes" | "no" = "yes"):
  { side: "yes" | "no"; prob: Prob; gap?: Gap } {
  const both = twoWay(price);
  const g = both ? topGap({ yes: p.p, no: 1 - p.p }, both) : null;
  const side = g ? g.key : fallback;
  return { side, prob: side === "yes" ? p : { ...complement(p), point: p.point }, gap: g ?? undefined };
}

/** Every selection of a market that we rate above the market (ours − the de-margined market
 * > 0), with its gap; a three-way market can have two. Display only (principle 1). */
export function positiveGaps<K extends string>(ours: Record<K, number>,
  market: NoInfer<Record<K, number | null | undefined>> | null | undefined): Partial<Record<K, Gap>> {
  const out: Partial<Record<K, Gap>> = {};
  if (!market) return out;
  for (const key of Object.keys(ours) as K[]) {
    const m = market[key];
    if (m == null) return {};
    if (ours[key] - m > 0) out[key] = { diff: ours[key] - m, market: m };
  }
  return out;
}

/** The market as the API sends it beside a forecast (upcoming, in play or played). */
export type Priced = {
  home: number; draw: number; away: number; over25: number | null; btts: number | null; bookmakers: number;
  prices?: Record<string, MarketPrice>;
};

/** The market beside one selection: its probability with the margin removed, and the same
 * bookmakers' actual odds (margin included). */
export type Mkt = { p: number; price?: MarketPrice; books: number };

export const mktOf = (m: Priced | null | undefined, key: "home" | "draw" | "away"): Mkt | undefined =>
  m ? { p: m[key], price: m.prices?.[key], books: m.bookmakers } : undefined;

const TWO_WAY = {
  ou: { field: "over25", yes: "Over 2.5", no: "Under 2.5", keys: ["over", "under"] },
  btts: { field: "btts", yes: "BTTS Yes", no: "BTTS No", keys: ["yes", "no"] },
} as const;
export type TwoWayKind = keyof typeof TWO_WAY;

/** A yes/no market's cell: the selection we rate above the market (else `fallback`), its
 * label, gap and market. With `noGap` (a trial forecast, D111) it is always the fallback. */
export function twoWaySide(kind: TwoWayKind, p: Prob, market: Priced | null | undefined, fallback: "yes" | "no" = "yes",
  noGap = false) {
  const t = TWO_WAY[kind];
  const price = market?.[t.field];
  const pick = twoWayPick(p, noGap ? null : price, fallback);
  const key = pick.side === "yes" ? t.keys[0] : t.keys[1];
  const mkt: Mkt | undefined = market && price != null
    ? { p: pick.side === "yes" ? price : 1 - price, price: market.prices?.[key], books: market.bookmakers } : undefined;
  return { ...pick, label: pick.side === "yes" ? t.yes : t.no, mkt };
}

/** Decimal odds as shown: two decimals. */
export const odds2 = (x: number) => x.toFixed(2);

/** The markets and selections of the bets page, shared with the played page's filters. */
export const BET_MARKETS = { "1X2": "1X2", "OU2.5": "Over/under 2.5", BTTS: "Both teams score" } as const;
export type BetMarket = keyof typeof BET_MARKETS;
export const BET_SELECTIONS: Record<string, [BetMarket, string]> = {
  home: ["1X2", "Home"], draw: ["1X2", "Draw"], away: ["1X2", "Away"],
  over: ["OU2.5", "Over 2.5"], under: ["OU2.5", "Under 2.5"], yes: ["BTTS", "BTTS Yes"], no: ["BTTS", "BTTS No"],
};

/** Decision at (D80): the forecast milestone a played match is read at, with the market when
 * that forecast was published; "" is the last forecast before kickoff and the last prices. */
export const DECISIONS: [string, string][] = [
  ["", "Last before kickoff"], ["initial", "Opening"], ["T-7d", "T-7d"], ["T-24h", "T-24h"], ["T-60m", "T-60m"],
  ["close", "Close (T-20m)"],
];
export const DECISION_HELP =
  "Which forecast to read each match at, against the market when it was published (each bookmaker's last price from 6 h "
  + "before it to 30 min after); matches without that forecast are left out. Opening: the bookmakers' first prices, against "
  + "the forecast we had in force when they opened. Last before kickoff: the last forecast and the last prices before kickoff.";
/** "the T-24h forecast and the odds when it was published", or the default's wording. */
export const decisionText = (d: string) =>
  d === "initial" ? "the forecast in force when the bookmakers opened, against their opening odds"
  : d ? `the ${DECISIONS.find(([k]) => k === d)?.[1] ?? d} forecast, against the odds quoted when it was published`
    : "the last forecast before kickoff, against the last odds before kickoff";
