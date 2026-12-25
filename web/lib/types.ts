// Mirrors adatta/api/schemas.py. Every probability is a Prob with its interval, except the
// C2 baseline model's point forecasts (D54): lo and hi null, shown without an interval.

export type Status = "ok" | "limited" | "stale" | "missing" | "not_modelled";

// drift: D157's range on a point fit's home, draw and away (curvature plus drift), checked on
// past seasons, live check July 2027; Bets and Edge still read the single number.
export interface Prob { p: number; lo: number | null; hi: number | null; point?: boolean; drift?: boolean }

export interface Selection { market: string; line: number | null; selection: string; prob: Prob
  mkt?: SelectionMarket | null; // D81: the bookmakers beside a switcher selection
  status?: string | null; // D158: checked / not_checked / failed; null before D158
}
/** The bookmakers beside one selection (never a model input): margin-free p, quoted odds. */
export interface SelectionMarket { p: number; mean: number; best: number; books: number }

export interface Component { key: string; label: string; status: Status; value: string; detail: string }

export interface Capability { capability: string; status: string; coverage: number | null }

export interface Freshness {
  tier: string; bundle: string; model_run_id: number | null; refit_as_of: string | null;
  age_days: number | null; gates_pass: boolean | null; stale: boolean;
}

export interface Headline {
  milestone: string; home: Prob; draw: Prob; away: Prob;
  over25: Prob | null; btts: Prob | null; // null where withheld (internationals)
  extra?: Selection[]; // D81: the market switcher's group, when one is asked for
  pick?: Selection | null; // correct score: of every score, the furthest above the market
}

/** The bookmakers' latest de-margined prices beside an upcoming forecast: never a model input. */
/** One selection's actual bookmaker decimal odds (margin included): their mean and the best. */
export interface MarketPrice { mean: number; best: number }

export interface MarketLine {
  home: number; draw: number; away: number; over25: number | null; btts: number | null; bookmakers: number;
  prices: Record<string, MarketPrice>; // home, draw, away, over, under, yes, no
}

export interface FixtureRow {
  match_id: number; kickoff: string; round: string | null; home: string; away: string;
  team_level: string; headline: Headline | null; no_projection_reason: string | null;
  confidence: Component[]; market?: MarketLine | null;
  overridden?: boolean; // D95: an override is in force; the headline stays the model's
  trial?: string | null; // D111: an unproven model's forecast, and why (no gap is marked)
}

export interface CompetitionGroup {
  competition_id: number; name: string; country: string; level: string; tier: string;
  capabilities: Capability[]; freshness: Freshness; fixtures: FixtureRow[];
}

export interface FixtureList { generated_at: string; start: string; end: string; competitions: CompetitionGroup[] }

export interface Weather {
  observed_at: string; lead_hours: number; temperature_c: number | null;
  precipitation_mm: number | null; wind_speed_kmh: number | null;
}

export interface Header {
  match_id: number; competition: string; competition_id: number; competition_tier: string; round: string | null; country?: string;
  kickoff: string; status: string; home: string; away: string; home_id?: number | null; away_id?: number | null; team_level: string; venue: string | null;
  weather: Weather | null; referee: string | null; capabilities: Capability[];
  result: Result | null; // finished matches: the 90-minute score
}

export interface Result { home_goals: number; away_goals: number }

export interface Milestone {
  milestone: string; generated_at: string; projection_run_id: number | null;
  model_run_id: number | null; refit_as_of: string | null; selections: Selection[];
  model?: string | null;  // D133: "lineup model J" when J served it
}

export interface Term { term: string; mean: number; lo: number; hi: number }

export interface Decomposition {
  side: "home" | "away"; team: string; cold_start: boolean; terms: Term[]; log_rate: Term; goals: Prob;
}

export interface ScoreMatrix { max_shown: number; cells: Prob[][]; rest: Prob; tail_mass: number; max_goals: number }

export interface Coherence { milestone: string; coherent: boolean; max_abs_diff: number }

export interface Unavailable { panel: string; reason: string }

export interface SquadPlayer { name: string; number: number | null; pos: string | null; player_id?: number | null }
export interface Lineup {
  observed_at: string; formation: string | null; coach: string | null; starters: SquadPlayer[]; bench: SquadPlayer[];
  pitch_formation: string | null; positional: boolean; pitch: PitchPlayer[];
}
export interface Absence { player_id: number; name: string; status: "out" | "doubtful" | string; reason: string | null; since: string }
export interface ProjectedPlayer {
  player_id?: number | null; name: string; pos: string; p_start: number | null; p_bench: number | null; emin: number | null;
  status: string | null; status_as_of: string | null; section: "xi" | "bench" | "out" | "squad";
  slot: string | null; moved: boolean; // XI: its code on the projected pitch; placed in a vacated slot
}
export interface Projection { generated_at: string; as_of: string; refit_as_of: string }
export interface FormationOption { formation: string; p: number }
export interface PitchPlayer {
  player_id?: number | null; name: string; code: string; row: number; col: number; p_start: number | null; status: string | null;
  moved: boolean; usual: string | null; // projected XI: placed in a vacated slot; usual position if not this one
}
export interface FormationView {
  generated_at: string; as_of: string; refit_as_of: string;
  options: FormationOption[]; announced: string | null; announced_p: number | null; pitch_formation: string;
  last_kickoff: string | null; positional: boolean; pitch: PitchPlayer[]; moved: number;
}
export interface LineupScore {
  xi_hits: number; xi_hits_raw: number; bench_n: number; bench_hits: number; bench_in_squad: number;
  formation: string | null; formation_p: number | null; formation_top: boolean | null;
  slot_acc: number | null; slot_acc_last: number | null;
}
export interface TeamSquad {
  team: string; lineup: Lineup | null; absences: Absence[]; projected: ProjectedPlayer[];
  bench_size: number | null; bench_limit: number | null; formation?: FormationView | null; outcome: LineupScore | null;
}
export interface Squad {
  as_of: string; status_checked_at: string | null; lineup_note: string | null; hidden_reason: string | null;
  projection: Projection | null;
  home: TeamSquad; away: TeamSquad;
}

export interface MatchView {
  generated_at: string; header: Header; freshness: Freshness; confidence: Component[];
  milestones: Milestone[]; matrix: ScoreMatrix | null; decomposition: Decomposition[];
  coherence: Coherence | null; no_projection_reason: string | null; squad: Squad | null; unavailable: Unavailable[];
  qualify?: Qualify | null;
  half_coherence?: Coherence | null; half_reason?: string | null; // P3b-2 half markets
  market?: MarketLine | null;
  edge?: EdgeStrip | null; // D80: EV and, once closed, CLV per selection
  tie?: TieStrip | null; // D94: the knockout tie this match is a leg of
  trial?: string | null; // D111: an unproven model's forecast, and why (no edge, no gap)
}

/** D94: a knockout leg's line on the match page, linking to its tracker card. */
export interface TieStrip { key: string; competition_id: number; season: number; round: string; leg: string; rule: string | null; state_text: string }

export interface QualifyLeg { match_id: number; home: string; away: string; kickoff: string; score: string | null }

/** Stage D v2: a knockout tie's P(advance) with its path (path keys home_90, home_et, home_pens, away_...). */
export interface Qualify {
  milestone: string; generated_at: string; label: string; stage: string;
  home: Prob; away: Prob; path: Record<string, Prob>; legs: QualifyLeg[]; round: string;
  trial?: string | null; // D131: a club tie's trial P(advance), and why it is one
  extra_time?: boolean; // false: the round goes straight to penalties when level
}

export interface TournamentEntry { edition: string; name: string; as_of: string }
export interface TournamentList { tournaments: TournamentEntry[] }

/** [probability, Monte Carlo SE] */
export type McProb = [number, number];
export interface TournamentTeam { team_id: number; name: string; position: McProb[]; advance: McProb; reach: Record<string, McProb>; win: McProb }
export interface TournamentView {
  edition: string; name: string; as_of: string; refit_as_of: string; model_run_id: number | null; shadow: boolean;
  label: string; n_sims: number; mc_se_max: number; finals_fixed: number; rounds: string[];
  groups: { group: string; teams: TournamentTeam[] }[]; random_groups: number; random_thirds: number;
}

export interface PlayedScores {
  log_loss_1x2: number; rps_1x2: number; brier_1x2: number;
  log_loss_ou25: number | null; log_loss_btts: number | null;
}

/** The bookmakers' de-margined view, last price before kickoff (evaluation only, principle 1). */
export interface PlayedMarket {
  home: number; draw: number; away: number; over25: number | null; btts: number | null;
  bookmakers: number; prices: Record<string, MarketPrice>; scores: PlayedScores;
  late_published_at?: string | null; // a late market: the provider's last pre-match update
}

/** Market-moved-our-way inputs (not CLV, D80): d = our first 1X2 − the market then, m = closing − that market. */
export interface PlayedClv { moved: number; gap: number; bookmakers: number }
export interface ClvSummary {
  n: number; n_moved: number;
  toward: number | null; toward_lo: number | null; toward_hi: number | null;
  closed: number | null; closed_lo: number | null; closed_hi: number | null;
}
export interface ReliabilityBin { lo: number; hi: number; n: number; predicted: number; observed: number }
export interface TrendPoint { day: string; n: number; ours: number; market: number; diff: number; diff_lo: number | null; diff_hi: number | null }

export interface PlayedMatch {
  match_id: number; kickoff: string; competition_id: number; competition: string; competition_tier: string; team_level: string;
  home: string; away: string; home_goals: number; away_goals: number;
  outcome: "home" | "draw" | "away"; milestone: string; generated_at: string; country: string;
  extra?: Selection[]; // D81: the market switcher's group
  home_goals_ht?: number | null; away_goals_ht?: number | null; // the half-time score, read with a group
  home_p: Prob; draw_p: Prob; away_p: Prob; over25: Prob | null; btts: Prob | null;
  scores: PlayedScores; market: PlayedMarket | null; clv: PlayedClv | null;
  late_market?: PlayedMarket | null; // no pre-match price captured: one fetched after kickoff (never scored)
  home_lineup: LineupScore | null; away_lineup: LineupScore | null;
}

export interface MeanScore { metric: string; n: number; mean: number; lo: number | null; hi: number | null } // no interval below two matches

export interface LineupSummary {
  n: number; xi_mean: number; xi_raw_mean: number; bench_hits: number; bench_n: number;
  n_formation: number; formation_top: number | null;
  n_slot: number; slot_acc: number | null; slot_acc_last: number | null;
}
export interface ScoreSummary {
  segment: string; competition_id: number | null; tier: string | null; country?: string | null; n: number; scores: MeanScore[];
  market_scores: MeanScore[]; vs_market: MeanScore[]; // ours minus the market's, paired (< 0: ours better)
  clv: ClvSummary | null;
  lineup: LineupSummary | null;
}

export interface PlayedList {
  generated_at: string; forecasts_since: string | null; start: string | null; end: string;
  uniform_log_loss_1x2: number; summary: ScoreSummary[]; reliability: ReliabilityBin[]; trend: TrendPoint[];
  matches: PlayedMatch[];
}

// In play (docs/DASHBOARD_TASKS.md, option 1): live score beside the pre-match projection.
export interface LiveForecast {
  milestone: string; generated_at: string; home: Prob; draw: Prob; away: Prob; over25: Prob | null; btts: Prob | null;
  extra?: Selection[]; // D81: the market switcher's group
}
export interface LiveMatch {
  team_level: string;
  match_id: number; kickoff: string; competition_id: number; competition: string; competition_tier: string; country?: string;
  home: string; away: string; status: string; elapsed: number | null; extra: number | null;
  home_goals: number | null; away_goals: number | null; forecast: LiveForecast | null;
  market: MarketLine | null; // the last price before kickoff
}
export interface LiveList { generated_at: string; fetched_at: string | null; note: string | null; matches: LiveMatch[] }

/** One selection we rated above the market before kickoff: 1 unit at the bookmakers' odds as
 * quoted (never de-margined), settled on the 90-minute score. */
export interface Bet {
  match_id: number; kickoff: string; competition_id: number; competition: string; country: string; tier: string;
  team_level: string; home: string; away: string; home_goals: number; away_goals: number;
  // the main markets ("1X2", "OU2.5", "BTTS"), or a switcher group's market name (OU1.5, HT1X2, AH-0.5, ...)
  market: string; selection: string;
  market_type?: string | null; line?: number | null; market_label?: string | null; label?: string | null; // a group's bet
  ours: number; market_p: number; gap: number; odds_mean: number; odds_best: number; bookmakers: number;
  won: boolean | null; point: boolean; milestone: string; // won null: void, the stake returned (draw no bet on a draw)
  goals_caution?: boolean; // flattered by expecting too few goals (draw, under 2.5, BTTS no); see BetList
}
// goals_caution: draws, under 2.5 and BTTS no on club matches, marked until O17 (D110) is read
export interface BetList { generated_at: string; forecasts_since: string | null; bets: Bet[]; goals_caution?: boolean }

// Edge analytics (§16.4, D80): EV, closing-line value and the calibration cross-check.
export interface EdgeInterval { mean: number; lo: number | null; hi: number | null }
export interface EdgeEce { market: string; selection: string; n: number; ece: number; limit: number; passed: boolean }
export type EdgeVerdict = "edge" | "calibration not validated" | "no edge shown" | "thin";
export interface EdgeSummary {
  key: string; label: string; n: number; matches: number; clv: EdgeInterval; roi: EdgeInterval; ev: number; edge: number;
  hit_rate: number; ours: number; hit_minus_ours: EdgeInterval; calibration: EdgeEce[]; thin: boolean; verdict: EdgeVerdict;
}
export interface EdgeSegments { dimension: string; title: string; rows: EdgeSummary[] }
export interface EdgeTrendPoint { week: string; n: number; matches: number; clv: EdgeInterval; week_n: number; week_clv: number }
export interface EdgeHistBin { lo: number; hi: number | null; n: number; clv: number | null }
export interface EdgeOption { value: string; label: string; group: string | null }
export interface EdgeTestCheck { name: string; passed: boolean; detail: string }
export interface EdgeTest {
  rule: string; milestone: string; markets: string[]; window_from: string; window_to: string; opens_after: string;
  selections: number; matches: number; status: "not started" | "open" | "ready to read" | "passed" | "failed";
  checks: EdgeTestCheck[];
}
export interface EdgeView {
  generated_at: string; odds_since: string | null; milestone: string; source: string; headline: EdgeSummary | null;
  trend: EdgeTrendPoint[]; segments: EdgeSegments[]; ev_hist: EdgeHistBin[]; test: EdgeTest;
  options: Record<string, EdgeOption[]>;
}
export interface EdgeStripRow {
  market: string; selection: string; ours: number; market_p: number; odds: number; books: number; ev: number; edge: number;
  close_p: number | null; clv: number | null; won: boolean | null; status?: string | null;
}
export interface EdgeStrip { milestone: string; generated_at: string; rows: EdgeStripRow[] }

// P4-f (D86): the model operations view (adatta/api/ops.py)
export interface OpsChampion {
  area: string; bundle: string; model: string; champion_since: string | null;
  refit_as_of: string | null; refit_status: string | null; refit_age_days: number | null;
}
export interface OpsTrend {
  window: string; segment_type: string; seg: string; metric: string; n: number;
  rel: number; rel_lo: number; rel_hi: number; alerting: boolean;
}
export interface OpsAlert { at: string; source: string; scope: string; kind: string; text: string }
export interface OpsQuota { day: string; requests: number; limit: number; share: number }
/** One Phase 1a family after C2: its champion leagues, how many are captured live, and its
 * bundles' live refits. */
export interface OpsFamily {
  family: string; name: string; leagues: number; bundles: number; captured: number;
  refitted: number; failed: number; latest_refit: string | null; oldest_age_days: number | null;
}
export interface OpsView {
  generated_at: string; champions: OpsChampion[]; families?: OpsFamily[]; trends: OpsTrend[]; alerts: OpsAlert[];
  open_problems: string[]; monitor_at: string | null; quota: OpsQuota[]; upgrade_trigger: number;
}

// ------------------------------------------------------------- backtest explorer (D88)

export type BtReport = {
  stamp: string; run: string; label: string; span: "dev" | "holdout"; models: string[];
  bundles: string[]; seasons: number[]; reference: string | null; verdict: string | null;
  holdout_run: string | null; refit_every_days: number | null;
};
export type BtRegisterRow = { n: string; date: string; item: string; window: string; result: string; verdict: string; source: string; window_kind: string; verdict_kind: string };
export type BtOpenRow = { id: string; item: string; decision: string; window: string; gate: string; read: string };
export type BtList = {
  reports: BtReport[]; not_shown: Record<string, string>; experiments: BtRegisterRow[]; open_tests: BtOpenRow[];
  metrics: string[]; segments: string[]; holdout_label: string;
};
export type BtVersus = {
  n: number; a: number | null; b: number | null; diff: number | null; lo: number | null; hi: number | null;
  rel: number | null; rel_lo: number | null; rel_hi: number | null; detectable_rel: number | null;
};
export type BtSegment = {
  segment: string; n: number; vs_reference: BtVersus; vs_naive: BtVersus; naive: number | null;
  cold_start: boolean; worse: boolean; small: boolean;
};
export type BtMonth = { month: string; n: number; model: number | null; lo: number | null; hi: number | null; reference: number | null; naive: number | null };
export type BtBin = { lo: number; hi: number; n: number; predicted: number; observed: number };
export type BtView = {
  report: BtReport; model: string; reference: string; metric: string; by: string;
  facets: Record<string, string[]>; league_names: Record<string, string>; n: number; n_cold: number;
  vs_reference: BtVersus; vs_naive: BtVersus; reference_vs_naive: BtVersus;
  breakdown: BtSegment[]; monthly: BtMonth[]; outcome: string; outcomes: string[];
  reliability: Record<"model" | "reference" | "naive", BtBin[]>;
};

// ------------------------------------------------------------------ team profile (D89)

export type TeamTerm = { mean: number; lo: number | null; hi: number | null };
export type TeamPoint = {
  as_of: string; source: "cache" | "live"; league_id: number | null; n_train: number | null; prior_dominated: boolean;
  attack: TeamTerm | null; defence: TeamTerm | null; home: TeamTerm | null; strength: TeamTerm; openness?: TeamTerm | null;
  rank_attack: number | null; rank_defence: number | null; rank_strength: number | null; n_league: number | null;
  rank_world?: number | null; n_world?: number | null;
};
export type TeamMarker = { at: string; kind: "season" | "manager"; label: string };
export type TeamResult = {
  match_id: number; kickoff: string; competition: string; venue: "home" | "away"; opponent: string;
  goals_for: number; goals_against: number; result: "W" | "D" | "L";
};
export type TeamManager = { name: string | null; since: string | null; matches: number; formations: [string, number][] };
export type TeamProfile = {
  team_id: number; name: string; country: string | null; team_level: string; bundle: string; league: string; model: string;
  kind?: "five" | "c2" | "national";
  current: TeamPoint; trajectory: TeamPoint[]; markers: TeamMarker[]; league_names: Record<string, string>;
  recent: TeamResult[]; manager: TeamManager | null; not_available: { term: string; reason: string }[]; history_note: string;
  squad?: PlayerListRow[];
};
export type TeamListRow = {
  team_id: number; name: string; bundle: string; league_id: number | null; league: string; kind?: "five" | "c2" | "national";
  rank_strength: number | null; n_league: number | null; strength: TeamTerm; as_of: string;
};
export type TeamList = { teams: TeamListRow[]; scope: string };

// Player profile (D91)
export interface PlayerRate {
  stat: string; label: string; rate: number; lo: number; hi: number;
  prior: number; prior_lo: number; prior_hi: number; weight: number;
  count: number; nineties: number; fixed: boolean; mostly_prior: boolean;
}
export interface PlayerRates { as_of: string | null; league: string | null; line: string | null; rates: PlayerRate[]; reason: string | null; note: string }
export interface PlayerSeason {
  season: number; team_id: number; team: string; competition: string; apps: number; starts: number;
  bench: number; minutes: number; goals: number; assists: number; yellow: number; red: number; lines: Record<string, number>;
}
export interface PlayerSlots { season: number; positional: boolean; slots: Record<string, number> }
export interface PlayerRamp { team: string; new_club: boolean; new_n: number | null; new_of: number; ret: boolean; ret_n: number | null; ret_of: number }
export interface PlayerNext { match_id: number; kickoff: string; home: string; away: string; p_start: number; p_bench: number; p_out: number; emin: number; status: string | null; generated_at: string }
export interface PlayerStatus { seen: string; status: string; reason: string | null; expected_return: string | null; team: string; match_id: number | null }
export interface PlayerApp { match_id: number; kickoff: string; team: string; competition: string; started: boolean; minutes: number; pos: string | null; goals: number; assists: number; yellow: number; red: number }
export interface PlayerProfile {
  player_id: number; name: string; birth_date: string | null; age: number | null; team_id: number | null; team: string | null;
  line: string | null; built_at: string | null; rates: PlayerRates; seasons: PlayerSeason[]; slots: PlayerSlots[];
  ramp: PlayerRamp | null; next: PlayerNext[]; status: PlayerStatus[]; recent: PlayerApp[]; not_available: { term: string; reason: string }[];
}
export interface PlayerListRow { player_id: number; name: string; team_id: number | null; team: string | null; competition: string | null; season: number | null; apps: number; minutes: number; line: string | null }
export interface PlayerList { q: string; players: PlayerListRow[]; note: string }

// Competition coverage (D92)
export interface CoverageCell { status: string; ratio: number | null; audited_at: string | null }
export interface CoverageCap { capability: string; label: string; cell: CoverageCell }
export interface CoverageBridge { matches: number; seasons: number[]; label: string; q_league: string }
export interface CoverageChampion { area: string; bundle: string; model: string; champion_since: string | null; refit_as_of: string | null; refit_status: string | null; refit_age_days: number | null }
export interface CoverageRow {
  competition_id: number; league_id: string; name: string; country: string; tier: string; level: string; is_national: boolean;
  group: string; config: string | null; seasons: number[]; audited_seasons: number[]; last_audited: string | null;
  latest_audited_season: number | null; latest: CoverageCap[]; matches: number; finished: number;
  bundle: string | null; serves: string; champion: CoverageChampion | null; bridge: CoverageBridge | null;
  projection?: CoverageProjection | null;
}
/** D158 part 8: the next fixtures' stored forecasts, by the label their 1X2 was written with. */
export interface CoverageProjection { status: string; fixtures: number; forecast: number; days: number }
export interface CoverageList { generated_at: string; rows: CoverageRow[]; groups: { name: string; about: string }[]; capabilities: string[]; never: string[]; bridged_min: number }
export interface CoverageSeason {
  year: number; cells: CoverageCap[]; matches: number; finished: number; results: number; team_stats: number;
  xg: number; odds: number; referee: number; lineups: number; appearances: boolean;
}
export interface CoverageStep { step: string; done: boolean; needed: boolean; state: string; how: string }
export interface CoverageDetail { row: CoverageRow; seasons: CoverageSeason[]; checklist: CoverageStep[] }

// Knockout and tournament tracker (§16.10; D94)
export interface KnockoutLeg {
  match_id: number; kind: string; kickoff: string; status: string; home: string; away: string;
  home_id: number; away_id: number; score: string | null; linked: boolean;
  forecast: Headline | null; no_forecast: string | null;
  trial?: string | null; // D111: the forecast is an unproven model's, and why
}
export interface KnockoutTie {
  key: string; competition_id: number; season: number; round: string;
  a: string; b: string; a_id: number; b_id: number; rule: string | null;
  state: string; state_text: string; aggregate: number[] | null; away_goals: number[] | null;
  winner: string | null; how: string | null; legs: KnockoutLeg[];
  qualify: Qualify | null; qualify_sides?: string[] | null; going_through: string | null;
}
export interface KnockoutRound {
  season: number; round: string; first: string; last: string; ties: number; decided: number;
  open: boolean; rule: string | null; items: KnockoutTie[];
}
export interface KnockoutCompetition {
  competition_id: number; name: string; country: string; kind: string; tier: string; season: number;
  rounds: KnockoutRound[]; note: string | null;
}
export interface KnockoutList {
  generated_at: string; competitions: KnockoutCompetition[]; tournaments: TournamentEntry[];
  not_available: Unavailable[];
}

// D95: the override drawer (§16.4)
export interface OverrideItem {
  kind: "parametric" | "structural"; override_id: number; text: string; applied_at: string; applied_by: string;
  why: string; revoked_at: string | null; revoked_by: string | null; revoke_why: string | null;
}
export interface OverrideOption { key: string; label: string; help: string }
export interface OverrideCompare { market: string; line: number | null; selection: string; model: Prob; overridden: Prob }
export interface OverridePanel {
  match_id: number; available: boolean; reason: string | null; locked: boolean;
  home: string | null; away: string | null; home_id: number | null; away_id: number | null;
  attributes: OverrideOption[]; fields: OverrideOption[]; factor_min: number; factor_max: number; additive_max: number;
  not_available: Unavailable[]; active: OverrideItem[]; log: OverrideItem[];
  milestone: string | null; base_generated_at: string | null; model_run_id: number | null;
  overridden_milestone: string | null; set_hash: string | null; generated_at: string | null;
  terms: Term[]; compare: OverrideCompare[]; note: string | null;
}

// D96: settings, notifications and audit (§16.8)
export interface AlertRoute {
  source: string; what: string; destination: string; env: string; set_here: boolean;
  workflows: string[]; switch: string; rule: string; last_sent: string | null;
}
export interface Threshold { area: string; name: string; value: string; meaning: string }
export interface SettingsView {
  generated_at: string; footer: string; routes: AlertRoute[]; thresholds: Threshold[];
  digest: string; notes: Unavailable[];
}
export interface AuditEntry {
  at: string; kind: string; who: string; what: string; competition_id: number | null;
  competition: string | null; why: string; match_id: number | null; ref: string | null;
}
export interface AuditLog {
  generated_at: string; entries: AuditEntry[]; total: number; kinds: string[];
  competitions: { value: string; label: string }[]; whos: string[];
}
export interface Digest { generated_at: string; since: string; posts: string[]; counts: Record<string, number> }

// D97: fixture congestion calendar (§16.13)
export interface CongestionFixture {
  match_id: number; kickoff: string; competition_id: number; competition: string; kind: string;
  home: boolean; opponent: string; status: string; counted: boolean;
  rest_before_days: number | null; rest_after_days: number | null; overridable: boolean;
}
export interface CongestionTeam { team_id: number; name: string; country: string; cups_captured: boolean; fixtures: CongestionFixture[]; heavy: boolean }
export interface CongestionHeavy {
  team_id: number; team: string; competition_id: number; competition: string; rule: string; hours: number; fixtures: CongestionFixture[];
}
export interface CongestionLeague { competition_id: number; name: string; country: string; tier: string; teams: number; fixtures: number }
export interface CongestionView {
  generated_at: string; start: string; end: string; rule: string; leagues: CongestionLeague[];
  competition_id: number | null; focus_team_id: number | null; teams: CongestionTeam[];
  heavy: CongestionHeavy[]; not_available: Unavailable[];
}
