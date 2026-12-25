"""Response shapes of the dashboard API (docs/DASHBOARD_TASKS.md). Every probability is a
`Prob`, which cannot exist without its interval (spec §16.1: dropping uncertainty is a bug)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Status = Literal["ok", "limited", "stale", "missing", "not_modelled"]


class Prob(BaseModel):
    """A probability with its 90% interval. Only an explicit point forecast (the C2
    baseline model, D54 choice 1a: `point`) has none; any other Prob without one is
    refused."""

    p: float  # posterior mean, or the point forecast
    lo: float | None = None  # 5th percentile of the per-draw probability
    hi: float | None = None  # 95th percentile
    point: bool = False
    # D157 served: the range is a point fit's (its curvature plus drift), not posterior draws;
    # 1X2 only, checked on past seasons, live check July 2027. Still the baseline model.
    drift: bool = False

    @model_validator(mode="after")
    def _interval(self) -> Prob:
        if self.point != (self.lo is None and self.hi is None) or (self.lo is None) != (
            self.hi is None
        ):
            raise ValueError("a probability carries its interval unless it is a point forecast")
        if self.drift and self.point:
            raise ValueError("a drift range is a range")
        return self


class SelectionMarket(BaseModel):
    """The bookmakers beside one selection (D81, never a model input): the consensus
    margin-free probability and the quoted odds (mean, best) over the bookmakers quoting the
    market whole."""

    p: float
    mean: float
    best: float
    books: int


class Selection(BaseModel):
    market: str  # 1X2 / OU / BTTS
    line: float | None
    selection: str
    prob: Prob
    mkt: SelectionMarket | None = None  # the switcher's groups (D81), where quoted
    # D158: checked / not_checked / failed when the row was written (adatta.sim.market_status);
    # None on rows from before D158 (all checked markets) and on trials (`trial` says why)
    status: str | None = None


class Component(BaseModel):
    """One named confidence component (§13.2); never collapsed into a score."""

    key: str
    label: str
    status: Status
    value: str
    detail: str


class Capability(BaseModel):
    capability: str
    status: str  # available / partial / absent / unknown
    coverage: float | None


class Freshness(BaseModel):
    tier: str  # refit tier (§12.1); every bundle is weekly for now (D11)
    bundle: str
    model_run_id: int | None
    refit_as_of: datetime | None
    age_days: float | None
    gates_pass: bool | None
    stale: bool


class Headline(BaseModel):
    milestone: str
    home: Prob
    draw: Prob
    away: Prob
    over25: Prob | None = None  # P(over 2.5 goals); None where withheld (internationals)
    btts: Prob | None = None  # P(both teams score)
    extra: list[Selection] = []  # D81: the switcher's market group, when one is asked for
    pick: Selection | None = None  # correct score: of every score, the furthest above the market


class MarketPrice(BaseModel):
    """One selection's actual bookmaker decimal odds (margin included), over the bookmakers
    the market's probabilities average: their mean and the best."""

    mean: float
    best: float
    bookmakers: int = 0  # quoting this market whole


class MarketLine(BaseModel):
    """The market beside an upcoming forecast, de-margined from each bookmaker's latest
    price: never a model input (principle 1). The page marks the selection we rate furthest
    above it per market (owner, 2026-11-27), a comparison, not a betting signal."""

    home: float
    draw: float
    away: float
    over25: float | None
    btts: float | None
    bookmakers: int  # quoting the whole 1X2
    prices: dict[str, MarketPrice] = {}  # home, draw, away, over, under, yes, no


class FixtureRow(BaseModel):
    match_id: int
    kickoff: datetime
    round: str | None
    home: str
    away: str
    team_level: str
    headline: Headline | None
    no_projection_reason: str | None
    confidence: list[Component]
    market: MarketLine | None = None  # never a model input; gap marked on the page
    overridden: bool = False  # D95: an override is in force (the headline stays the model's)
    trial: str | None = None  # D111: an unproven model's forecast, and why (no gap is marked)


class CompetitionGroup(BaseModel):
    competition_id: int
    name: str
    country: str
    level: str
    tier: str  # "1", "2", "cup", "national" (config/competitions.yml)
    capabilities: list[Capability]
    freshness: Freshness
    fixtures: list[FixtureRow]


class FixtureList(BaseModel):
    generated_at: datetime
    start: datetime
    end: datetime
    competitions: list[CompetitionGroup]


class Weather(BaseModel):
    observed_at: datetime
    lead_hours: float
    temperature_c: float | None
    precipitation_mm: float | None
    wind_speed_kmh: float | None


class Result(BaseModel):
    """A finished match's 90-minute score (the model's target), from the current result."""

    home_goals: int
    away_goals: int


class Header(BaseModel):
    match_id: int
    competition: str
    competition_id: int
    competition_tier: str
    round: str | None
    kickoff: datetime
    status: str
    country: str = ""  # the competition's country (its code beside the name)
    home: str
    away: str
    home_id: int | None = None  # links to the team profile (D89)
    away_id: int | None = None
    team_level: str  # shown with fair odds at every level (D60)
    venue: str | None
    weather: Weather | None
    referee: str | None  # None = not announced yet
    capabilities: list[Capability]
    result: Result | None = None  # finished matches only


class Milestone(BaseModel):
    milestone: str
    generated_at: datetime
    projection_run_id: int | None  # None for a trial forecast (D111), which has no run
    model_run_id: int | None
    refit_as_of: datetime | None
    selections: list[Selection]
    model: str | None = None  # D133: "lineup model J" when J served it; None: the champion


class Term(BaseModel):
    """One additive term of log lambda (§13.1), posterior mean and 90% interval."""

    term: str
    mean: float
    lo: float
    hi: float


class Decomposition(BaseModel):
    side: Literal["home", "away"]
    team: str
    cold_start: bool  # unseen team: league average of the last 52 weeks
    terms: list[Term]
    log_rate: Term  # the sum
    goals: Prob  # lambda itself (expected goals), mean and interval


class ScoreMatrix(BaseModel):
    max_shown: int  # cells 0..max_shown for each side
    cells: list[list[Prob]]  # [home goals][away goals]
    rest: Prob  # every score with a side above max_shown
    tail_mass: float  # mass beyond the max_goals truncation before renormalising (§14.5)
    max_goals: int


class Coherence(BaseModel):
    """§11.2: the matrix shown reproduces the published milestone."""

    milestone: str
    coherent: bool
    max_abs_diff: float


class Unavailable(BaseModel):
    panel: str
    reason: str


class SquadPlayer(BaseModel):
    name: str
    number: int | None
    pos: str | None
    player_id: int | None = None  # D91: links to the player profile


class Lineup(BaseModel):
    """As announced: the lineup snapshot first seen before kickoff."""

    observed_at: datetime
    formation: str | None
    coach: str | None
    starters: list[SquadPlayer]
    bench: list[SquadPlayer]
    pitch_formation: str | None = None  # from the grid, as the lineup table's formations
    positional: bool = False  # slot codes (the league-season passes the grid test), else lines
    pitch: list[PitchPlayer] = []  # empty if the grid is not a complete XI


class Absence(BaseModel):
    player_id: int  # names aren't unique: a team can list two "B. Traoré"
    name: str
    status: str  # "out" (missing) or "doubtful" (questionable)
    reason: str | None
    since: datetime  # the spell's start: when the feed first listed it


class ProjectedPlayer(BaseModel):
    """P3-b's projection for one pool player (no injury input: `status` is the feed's, shown
    beside it, not used by the model), or a registered squad player outside the pool (no
    numbers). The section is a display rule on P3-b's numbers: a player listed as out at
    the projection's as-of time is never in the XI or bench."""

    player_id: int | None = None  # D91: links to the player profile
    name: str
    pos: str
    p_start: float | None  # None: registered, not in the pool (not modelled)
    p_bench: float | None
    emin: float | None  # expected minutes overall
    status: str | None  # "out" / "doubtful" from the injury feed now, else None
    status_as_of: str | None = None  # the same at the projection's as-of time
    section: Literal["xi", "bench", "out", "squad"] = "xi"
    slot: str | None = None  # XI: the code of his slot on the projected pitch
    moved: bool = False  # XI: placed in a vacated slot of the last lineup (◆ on the pitch)


class Projection(BaseModel):
    generated_at: datetime
    as_of: datetime
    refit_as_of: datetime


class FormationOption(BaseModel):
    formation: str  # "other" for the formations outside P3-c's vocabulary
    p: float


class PitchPlayer(BaseModel):
    """One player on a pitch: the projected XI placed in the last lineup in the projected
    formation, or an announced starter."""

    player_id: int | None = None  # D91: links to the player profile
    name: str
    code: str  # slot code (LB, LCB...) if positional, else the line (G / D / M / F)
    row: int  # provider grid row, 1 = goalkeeper
    col: int
    p_start: float | None  # P3-b's, if in this fixture's projected pool
    status: str | None  # "out" / "doubtful" from the injury feed
    moved: bool = False  # projected XI: replaces a player of the last lineup in it
    usual: str | None = None  # projected XI: his usual slot (or line) if not this one


class FormationView(BaseModel):
    """P3-h: P3-c's three most likely formations, and the projected XI placed in the team's
    last lineup in the most likely named one as of the projection time."""

    generated_at: datetime
    as_of: datetime
    refit_as_of: datetime
    options: list[FormationOption]
    announced: str | None = None  # the formation of the announced lineup (from its grid)
    announced_p: float | None = None  # P3-c's probability for it ("other" if not in its list)
    pitch_formation: str
    last_kickoff: datetime | None  # None: no previous lineup in this formation (empty grid)
    positional: bool
    pitch: list[PitchPlayer]
    moved: int = 0  # projected-XI players placed in a vacated slot


class LineupScore(BaseModel):
    """How one side's projection as of kickoff - 24 h did against the announced lineup."""

    xi_hits: int  # projected XI (out rule applied) who started, of 11
    xi_hits_raw: int  # P3-b's own top XI (keeper + 10 outfield by P(start), no out rule)
    bench_n: int  # projected bench size
    bench_hits: int  # projected bench players named on the bench
    bench_in_squad: int  # projected bench players named at all (XI or bench)
    formation: str | None  # played, from the announced grid
    formation_p: float | None  # P3-c's probability for it ("other" if outside the vocabulary)
    formation_top: bool | None  # it was P3-c's top pick
    # positional grids and the announced formation the pitch's: share of the 11 slots right
    slot_acc: float | None = None  # the projected-XI pitch shown
    slot_acc_last: float | None = None  # the last lineup in that formation, unchanged


class TeamSquad(BaseModel):
    team: str
    lineup: Lineup | None
    absences: list[Absence]
    projected: list[ProjectedPlayer] = []
    bench_size: int | None = None  # projected bench places shown
    bench_limit: int | None = None  # the league's measured limit (None: not known)
    formation: FormationView | None = None
    outcome: LineupScore | None = None  # finished matches with a projection as of kickoff - 24 h


class Squad(BaseModel):
    """Captured availability and lineups as they stood at `as_of` = min(now, kickoff)."""

    as_of: datetime
    status_checked_at: datetime | None  # last successful status capture of the competition
    lineup_note: str | None  # why there is no lineup yet, when there isn't one
    hidden_reason: str | None  # set (and no players listed) for non-senior team levels
    projection: Projection | None = None  # the latest projected lineup run shown
    home: TeamSquad
    away: TeamSquad


class QualifyLeg(BaseModel):
    match_id: int
    home: str
    away: str
    kickoff: datetime
    score: str | None  # the 90' score once final (extra time and penalties after it)


class Qualify(BaseModel):
    """Stage D v2: a knockout tie's P(advance) with its path, from the latest milestone."""

    milestone: str
    generated_at: datetime
    label: str
    stage: str  # before leg 1 | between legs | single match
    home: Prob  # this match's listed home side goes through
    away: Prob
    path: dict[str, Prob]  # home_90 / home_et / home_pens / away_... (sum to 1)
    legs: list[QualifyLeg]
    round: str
    trial: str | None = None  # D131: a club tie's trial P(advance), and why it is one
    extra_time: bool = True  # False: the round goes straight to penalties when level


class TieStrip(BaseModel):
    """D94: a knockout leg's line on the match page, linking to its tracker card."""

    key: str
    competition_id: int
    season: int
    round: str
    leg: str  # "Leg 2 of 2", "Match", "Replay"
    rule: str | None
    state_text: str


class MatchView(BaseModel):
    generated_at: datetime
    header: Header
    freshness: Freshness
    confidence: list[Component]
    milestones: list[Milestone]  # oldest first; the last is the headline
    matrix: ScoreMatrix | None
    decomposition: list[Decomposition]
    coherence: Coherence | None
    no_projection_reason: str | None
    squad: Squad | None = None
    unavailable: list[Unavailable]
    qualify: Qualify | None = None  # national knockout ties; club ties' trial (D131)
    # P3b-2: the half markets (HT1X2, HTFT, HTOU) of the latest milestone recompute from
    # its refits; shown only when coherent. Otherwise `half_reason` says why there are none.
    half_coherence: Coherence | None = None
    half_reason: str | None = None
    market: MarketLine | None = None  # never a model input; gap marked on the page
    edge: EdgeStrip | None = None  # D80: EV and, once closed, CLV per selection
    tie: TieStrip | None = None  # D94: the knockout tie this match is a leg of
    trial: str | None = None  # D111: an unproven model's forecast, and why (no edge, no gap)


class TournamentEntry(BaseModel):
    edition: str
    name: str
    as_of: datetime


class TournamentList(BaseModel):
    tournaments: list[TournamentEntry]


class TournamentTeam(BaseModel):
    team_id: int
    name: str
    position: list[list[float]]  # [p, Monte Carlo SE] per finishing place
    advance: list[float]
    reach: dict[str, list[float]]
    win: list[float]


class TournamentGroup(BaseModel):
    group: str
    teams: list[TournamentTeam]


class TournamentView(BaseModel):
    """Stage D v2: a tournament forecast as served (or a past edition's shadow)."""

    edition: str
    name: str
    as_of: datetime
    refit_as_of: datetime
    model_run_id: int | None
    shadow: bool
    label: str
    n_sims: int
    mc_se_max: float
    finals_fixed: int
    rounds: list[str]
    groups: list[TournamentGroup]
    random_groups: float
    random_thirds: float


class PlayedScores(BaseModel):
    """Proper scores of one forecast against its result (adatta.eval.metrics)."""

    log_loss_1x2: float
    rps_1x2: float
    brier_1x2: float
    log_loss_ou25: float | None
    log_loss_btts: float | None


class PlayedMarket(BaseModel):
    """The bookmakers' view of a played match, for evaluation only (principle 1: odds are
    never a model input). Per bookmaker, the last price observed at or before kickoff for
    every selection of a market, de-margined proportionally; averaged over the bookmakers
    quoting the whole market."""

    home: float
    draw: float
    away: float
    over25: float | None  # P(over 2.5)
    btts: float | None  # P(both teams score)
    bookmakers: int  # quoting the whole 1X2
    prices: dict[str, MarketPrice] = {}  # home, draw, away, over, under, yes, no
    scores: PlayedScores
    # Owner, 2026-12-24: set on `late_market` only: the provider's last pre-match update of
    # prices fetched after kickoff (never scored, never in Edge or CLV)
    late_published_at: datetime | None = None


class PlayedClv(BaseModel):
    """Market-moved-our-way inputs of one played match (not CLV, D80;
    adatta.api.market.clv_inputs): with d = our first 1X2 - the market when it was published,
    m = the closing market - that opening market: moved = d.m (> 0: towards us), gap = d.d."""

    moved: float
    gap: float
    bookmakers: int


class ClvSummary(BaseModel):
    """The market's movement towards our first forecasts over a segment."""

    n: int  # matches with an opening and a later closing market
    n_moved: int  # of them, where the market moved relative to our forecast
    toward: float | None  # share of n_moved where it moved towards us
    toward_lo: float | None
    toward_hi: float | None
    closed: float | None  # share of our disagreement closed by kickoff: sum(d.m) / sum(d.d)
    closed_lo: float | None  # bootstrap 95% interval over matches
    closed_hi: float | None


class ReliabilityBin(BaseModel):
    """1X2 calibration: every outcome's forecast probability, pooled, in tenths."""

    lo: float
    hi: float
    n: int
    predicted: float  # mean forecast probability in the bin
    observed: float  # share of those outcomes that happened


class TrendPoint(BaseModel):
    """The running 1X2 log loss gap to the market, by kickoff day (cumulative)."""

    day: str  # YYYY-MM-DD, UTC
    n: int  # matches so far with a market
    ours: float
    market: float
    diff: float  # ours minus the market's (< 0: ours better)
    diff_lo: float | None
    diff_hi: float | None


class PlayedMatch(BaseModel):
    match_id: int
    kickoff: datetime
    competition_id: int
    competition: str
    competition_tier: str
    team_level: str  # shown with fair odds at every level (D60)
    home: str
    away: str
    home_goals: int
    away_goals: int
    outcome: Literal["home", "draw", "away"]
    country: str = ""  # the competition's country (the played page's filters)
    extra: list[Selection] = []  # D81: the switcher's market group, when one is asked for
    home_goals_ht: int | None = None  # the half-time score, read with a group (half-time bets)
    away_goals_ht: int | None = None
    milestone: str  # the latest milestone published before kickoff
    generated_at: datetime
    home_p: Prob
    draw_p: Prob
    away_p: Prob
    over25: Prob | None
    btts: Prob | None
    scores: PlayedScores
    market: PlayedMarket | None = None  # None without a pre-kickoff 1X2 price
    late_market: PlayedMarket | None = None  # no pre-match price: one fetched after kickoff
    clv: PlayedClv | None = None  # None without an opening and a later closing market
    home_lineup: LineupScore | None = None  # how the projection as of kickoff - 24 h did
    away_lineup: LineupScore | None = None


class MeanScore(BaseModel):
    metric: str
    n: int
    mean: float
    lo: float | None  # 95% interval of the mean; None with fewer than two matches
    hi: float | None


class LineupSummary(BaseModel):
    """Projected lineups as of kickoff - 24 h over a segment's matches (reported, not a gate)."""

    n: int  # team-matches with a stored projection and an announced lineup
    xi_mean: float  # mean projected starters who started, of 11
    xi_raw_mean: float  # the same for P3-b's own top XI without the out rule
    bench_hits: int
    bench_n: int
    n_formation: int  # team-matches with a formation projection and an announced grid
    formation_top: float | None  # share where the played formation was P3-c's top pick
    n_slot: int = 0  # team-matches with slot accuracy (positional, formation as the pitch)
    slot_acc: float | None = None  # mean slot accuracy of the projected-XI pitch shown
    slot_acc_last: float | None = None  # the same for the last lineup unchanged


class ScoreSummary(BaseModel):
    segment: str  # "all" or a competition name
    competition_id: int | None
    tier: str | None  # the competition's tier; None for "all"
    country: str | None = None  # the competition's country; None for "all"
    n: int
    scores: list[MeanScore]
    market_scores: list[MeanScore] = []  # the market's, over the matches it priced
    vs_market: list[MeanScore] = []  # ours minus the market's, paired by match (< 0: ours better)
    clv: ClvSummary | None = None
    lineup: LineupSummary | None = None


class PlayedList(BaseModel):
    generated_at: datetime
    forecasts_since: datetime | None  # first projection run; nothing earlier was forecast
    start: datetime | None
    end: datetime
    uniform_log_loss_1x2: float  # ln 3: a forecast of 1/3 each
    summary: list[ScoreSummary]
    reliability: list[ReliabilityBin] = []
    trend: list[TrendPoint] = []
    matches: list[PlayedMatch]  # newest first


class LiveForecast(BaseModel):
    """The latest projection published before kickoff: not updated in play (spec §20.1)."""

    milestone: str
    generated_at: datetime
    home: Prob
    draw: Prob
    away: Prob
    over25: Prob | None = None  # None where withheld (internationals)
    btts: Prob | None = None
    extra: list[Selection] = []  # D81: the switcher's market group, when one is asked for


class LiveMatch(BaseModel):
    match_id: int
    kickoff: datetime
    competition_id: int
    competition: str
    competition_tier: str
    team_level: str  # shown with fair odds at every level (D60)
    home: str
    away: str
    status: str  # provider short status: 1H, HT, 2H, ET, BT, P, ...
    country: str = ""  # the competition's country (its code beside the name)
    elapsed: int | None
    extra: int | None
    home_goals: int | None
    away_goals: int | None
    forecast: LiveForecast | None  # None: no projection was published before kickoff
    market: MarketLine | None = None  # the last price before kickoff; never a model input


class LiveList(BaseModel):
    generated_at: datetime
    fetched_at: datetime | None  # when the live state was read from the provider
    note: str | None  # why it may be stale or missing
    matches: list[LiveMatch]


class Bet(BaseModel):
    """One selection we rated above the market before kickoff (ours minus the de-margined
    market > 0, the dashboard's ▲), staked 1 unit at the bookmakers' odds as quoted (never
    de-margined) and settled on the 90-minute result. Evaluation only: odds never reach a
    model (principle 1)."""

    match_id: int
    kickoff: datetime
    competition_id: int
    competition: str
    country: str
    tier: str
    team_level: str
    home: str
    away: str
    home_goals: int
    away_goals: int
    # the main markets' names ("1X2", "OU2.5", "BTTS"), or a switcher group's market and line
    # (adatta.sim.derived.market_name: OU1.5, HT1X2, AH-0.5, ...)
    market: str
    selection: str  # home, draw, away, over, under, yes, no; a group's own (1X, 2-1, X/1)
    market_type: str | None = None  # a group's bet: the market type, its line and labels
    line: float | None = None
    market_label: str | None = None
    label: str | None = None
    ours: float  # our probability (the latest forecast published before kickoff)
    market_p: float  # the market's, margin removed
    gap: float  # ours - market_p, > 0
    odds_mean: float  # the bookmakers' average odds as quoted, the last before kickoff
    odds_best: float  # the best of them
    bookmakers: int
    won: bool | None  # None: void, the stake returned (draw no bet on a draw)
    point: bool  # a point forecast (the C2 baseline, D54)
    milestone: str
    # a club bet that expecting too few goals flatters (draw, under 2.5, BTTS no), marked while
    # the goal level's live test (D110, O17) is unread (display only)
    goals_caution: bool = False


class BetList(BaseModel):
    generated_at: datetime
    forecasts_since: datetime | None
    bets: list[Bet]
    goals_caution: bool = False  # the mark is in force (O17 not yet read)


# ------------------------------------------------------------------- edge analytics (D80)


class EdgeInterval(BaseModel):
    """A mean with its 95% interval clustered by match; None bounds with under two matches."""

    mean: float
    lo: float | None
    hi: float | None


class EdgeEce(BaseModel):
    """The calibration cross-check (§15.4): one outcome's ECE against its noise floor."""

    market: str
    selection: str
    n: int
    ece: float
    limit: float
    passed: bool


class EdgeSummary(BaseModel):
    """A segment of selections (EV > 0 at the decision odds), read with its calibration
    cross-check; `verdict` is "edge" only when the CLV interval is above 0, the segment is
    not thin and both checks pass."""

    key: str
    label: str
    n: int
    matches: int
    clv: EdgeInterval  # closing-line value per selection
    roi: EdgeInterval  # realised profit per unit at the price taken
    ev: float  # mean expected value at decision time
    edge: float  # mean probability edge (ours - the de-margined decision market)
    hit_rate: float
    ours: float  # our mean probability for the selections
    hit_minus_ours: EdgeInterval
    calibration: list[EdgeEce]
    thin: bool
    verdict: Literal["edge", "calibration not validated", "no edge shown", "thin"]


class EdgeSegments(BaseModel):
    dimension: str
    title: str
    rows: list[EdgeSummary]


class EdgeTrendPoint(BaseModel):
    week: str  # Monday of the kickoff week (UTC), YYYY-MM-DD
    n: int  # selections so far
    matches: int
    clv: EdgeInterval  # cumulative to the end of this week
    week_n: int
    week_clv: float


class EdgeHistBin(BaseModel):
    lo: float  # EV, as a fraction
    hi: float | None
    n: int
    clv: float | None  # the bin's mean CLV


class EdgeOption(BaseModel):
    value: str
    label: str
    group: str | None = None


class EdgeTestCheck(BaseModel):
    name: str
    passed: bool
    detail: str


class EdgeTest(BaseModel):
    """The pre-registered edge test (config/edge_live_gate.yml): counts only until read."""

    rule: str
    milestone: str
    markets: list[str]
    window_from: datetime
    window_to: datetime
    opens_after: datetime
    selections: int
    matches: int
    status: Literal["not started", "open", "ready to read", "passed", "failed"]
    checks: list[EdgeTestCheck] = []


class EdgeView(BaseModel):
    generated_at: datetime
    odds_since: datetime | None  # the first stored price; nothing earlier can be judged
    milestone: str
    source: str
    headline: EdgeSummary | None
    trend: list[EdgeTrendPoint]
    segments: list[EdgeSegments]
    ev_hist: list[EdgeHistBin]
    test: EdgeTest
    options: dict[str, list[EdgeOption]]


class EdgeStripRow(BaseModel):
    market: str
    selection: str
    ours: float
    market_p: float  # the de-margined decision consensus
    odds: float  # the consensus's mean quoted odds at decision time
    books: int
    ev: float
    edge: float
    close_p: float | None = None  # after kickoff
    clv: float | None = None
    won: bool | None = None
    status: str | None = None  # D158: the market's label (checked, not_checked, failed)


class EdgeStrip(BaseModel):
    """The match page's collapsed edge strip (§16.3): every selection at the latest milestone
    before kickoff, against the consensus at that forecast's decision time."""

    milestone: str
    generated_at: datetime
    rows: list[EdgeStripRow]


# --------------------------------------------------------------------------- P4-f operations


class OpsChampion(BaseModel):
    area: str  # five / C2 / national / half split
    bundle: str
    model: str
    champion_since: datetime | None
    refit_as_of: datetime | None
    refit_status: str | None  # ok / failed
    refit_age_days: float | None


class OpsTrend(BaseModel):
    window: str
    segment_type: str  # group / bundle / league_id
    seg: str
    metric: str
    n: int
    rel: float  # production vs its floor; negative favours production
    rel_lo: float
    rel_hi: float
    alerting: bool  # cumulative, interval above 0, n >= 50 (P4-d)


class OpsAlert(BaseModel):
    at: datetime
    source: str
    scope: str
    kind: str  # alert / missed / error
    text: str


class OpsQuota(BaseModel):
    day: str
    requests: int
    limit: int
    share: float


class OpsFamily(BaseModel):
    """One Phase 1a family after C2 (waves, women's, youth, second divisions): how many of
    its champion leagues have a live refit, and the oldest one's age."""

    family: str
    name: str
    leagues: int  # champion leagues
    bundles: int
    captured: int  # champion leagues the live capture loads
    refitted: int  # bundles with a live refit
    failed: int  # of those, refits whose status is not ok
    latest_refit: datetime | None
    oldest_age_days: float | None


class OpsView(BaseModel):
    generated_at: datetime
    champions: list[OpsChampion]
    families: list[OpsFamily] = []
    trends: list[OpsTrend]
    alerts: list[OpsAlert]
    open_problems: list[str]  # the latest monitor run's
    monitor_at: datetime | None
    quota: list[OpsQuota]
    upgrade_trigger: float


# --------------------------------------------------------------- backtest explorer (D88)


class BtReport(BaseModel):
    stamp: str
    run: str
    label: str
    span: Literal["dev", "holdout"]
    models: list[str]
    bundles: list[str]
    seasons: list[int]
    reference: str | None  # the report's own reference run, if any
    verdict: str | None
    holdout_run: str | None
    refit_every_days: int | None


class BtRegisterRow(BaseModel):
    n: str
    date: str
    item: str
    window: str
    result: str
    verdict: str
    source: str
    window_kind: str = "other"  # D143: dev, holdout, live or other
    verdict_kind: str = "partial"  # D143: pass, fail or partial


class BtOpenRow(BaseModel):
    """A registered test not yet read (D143): what it is and when it is read; no score
    field, because none exists until it is read."""

    id: str
    item: str
    decision: str
    window: str
    gate: str
    read: str


class BtList(BaseModel):
    reports: list[BtReport]
    not_shown: dict[str, str]  # stamp -> why (another scope, the live period, unopened)
    experiments: list[BtRegisterRow]  # the register's other tests: verdicts only (D88 (1))
    open_tests: list[BtOpenRow] = []  # the register's open rows, never a score (D143)
    metrics: list[str]
    segments: list[str]
    holdout_label: str


class BtVersus(BaseModel):
    """a against b on the same matches, the gate's arithmetic: negative favours a. The
    difference always carries its 95% interval (§16.1)."""

    n: int
    a: float | None
    b: float | None
    diff: float | None
    lo: float | None
    hi: float | None
    rel: float | None
    rel_lo: float | None
    rel_hi: float | None
    detectable_rel: float | None  # 80% power

    @model_validator(mode="after")
    def _interval(self) -> BtVersus:
        if self.rel is not None and (self.rel_lo is None or self.rel_hi is None):
            raise ValueError("a difference without its interval")
        return self


class BtSegment(BaseModel):
    segment: str
    n: int
    vs_reference: BtVersus
    vs_naive: BtVersus
    naive: float | None
    cold_start: bool
    worse: bool  # rel above +1.0% (D18's segment rule)
    small: bool  # a 1.0% regression is not detectable here at 80% power


class BtMonth(BaseModel):
    month: str
    n: int
    model: float | None
    lo: float | None
    hi: float | None
    reference: float | None
    naive: float | None


class BtBin(BaseModel):
    lo: float
    hi: float
    n: int
    predicted: float
    observed: float


class BtView(BaseModel):
    report: BtReport
    model: str
    reference: str
    metric: str
    by: str
    facets: dict[str, list[str]]
    league_names: dict[str, str]
    n: int
    n_cold: int
    vs_reference: BtVersus
    vs_naive: BtVersus
    reference_vs_naive: BtVersus
    breakdown: list[BtSegment]
    monthly: list[BtMonth]
    outcome: str
    outcomes: list[str]
    reliability: dict[str, list[BtBin]]  # model / reference / naive


# --------------------------------------------------------------------- team profile (D89)


class TeamTerm(BaseModel):
    """A team parameter at one refit: posterior mean with its interval (§16.1); a point fit
    (C2's Phase 1a, D54) has none, and says so (lo and hi None)."""

    mean: float
    lo: float | None
    hi: float | None


class TeamPoint(BaseModel):
    as_of: datetime
    source: Literal["cache", "live"]
    league_id: int | None  # None for national teams
    n_train: int | None
    prior_dominated: bool  # fewer than 10 training matches: the prior speaks more than data
    attack: TeamTerm | None  # clubs only
    defence: TeamTerm | None
    home: TeamTerm | None
    strength: TeamTerm  # attack + defence; national: the strength margin s
    openness: TeamTerm | None = None  # national: o
    rank_attack: int | None
    rank_defence: int | None
    rank_strength: int | None  # in the league; national: in the confederation
    n_league: int | None
    rank_world: int | None = None  # national: among all national teams
    n_world: int | None = None


class TeamMarker(BaseModel):
    at: datetime
    kind: Literal["season", "manager"]
    label: str


class TeamResult(BaseModel):
    match_id: int
    kickoff: datetime
    competition: str
    venue: Literal["home", "away"]
    opponent: str
    goals_for: int
    goals_against: int
    result: Literal["W", "D", "L"]


class TeamManager(BaseModel):
    name: str | None
    since: datetime | None
    matches: int
    formations: list[tuple[str, int]]  # over the spell's lineups, most used first


class TeamNotAvailable(BaseModel):
    term: str
    reason: str


class TeamListRow(BaseModel):
    team_id: int
    name: str
    bundle: str
    league_id: int | None
    league: str
    kind: Literal["five", "c2", "national"] = "five"
    rank_strength: int | None
    n_league: int | None
    strength: TeamTerm
    as_of: datetime


class TeamList(BaseModel):
    teams: list[TeamListRow]
    scope: str


class TeamProfile(BaseModel):
    team_id: int
    name: str
    country: str | None
    team_level: str
    bundle: str
    league: str
    model: str
    kind: Literal["five", "c2", "national"] = "five"  # D93
    current: TeamPoint
    trajectory: list[TeamPoint]
    markers: list[TeamMarker]
    league_names: dict[str, str]
    recent: list[TeamResult]
    manager: TeamManager | None
    not_available: list[TeamNotAvailable]
    history_note: str
    squad: list[PlayerListRow] = []  # D91: this season's players with minutes


# ------------------------------------------------------------------ player profile (D91)


class PlayerRate(BaseModel):
    """One statistic's rate per 90 for a 90-minute start in the player's usual line and
    latest league (no ramp), against the cold-start prior of that cell, with the data
    weight Λ/(k+Λ): 0 is the prior alone, near 1 the player's own record."""

    stat: str
    label: str
    rate: float
    lo: float
    hi: float
    prior: float
    prior_lo: float
    prior_hi: float
    weight: float
    count: int  # the statistic's total over the fit's window
    nineties: float  # exposure over the window, in 90s
    fixed: bool  # goalkeepers: no player term for this statistic
    mostly_prior: bool  # weight under 0.5


class PlayerRates(BaseModel):
    as_of: datetime | None
    league: str | None
    line: str | None
    rates: list[PlayerRate]
    reason: str | None  # why there are none
    note: str


class PlayerSeason(BaseModel):
    season: int
    team_id: int
    team: str
    competition: str
    apps: int
    starts: int
    bench: int
    minutes: int
    goals: int
    assists: int
    yellow: int
    red: int
    lines: dict[str, int]


class PlayerSlots(BaseModel):
    season: int
    positional: bool  # slot codes from the grid; else the line only
    slots: dict[str, int]


class PlayerRamp(BaseModel):
    team: str
    new_club: bool
    new_n: int | None  # the next appearance is the n-th of NEW_CLUB_N
    new_of: int
    ret: bool
    ret_n: int | None
    ret_of: int


class PlayerNext(BaseModel):
    match_id: int
    kickoff: datetime
    home: str
    away: str
    p_start: float
    p_bench: float
    p_out: float
    emin: float
    status: str | None
    generated_at: datetime


class PlayerStatus(BaseModel):
    seen: datetime
    status: str
    reason: str | None
    expected_return: datetime | None
    team: str
    match_id: int | None


class PlayerApp(BaseModel):
    match_id: int
    kickoff: datetime
    team: str
    competition: str
    started: bool
    minutes: int
    pos: str | None
    goals: int
    assists: int
    yellow: int
    red: int


class PlayerProfile(BaseModel):
    player_id: int
    name: str
    birth_date: datetime | None
    age: int | None
    team_id: int | None
    team: str | None
    line: str | None
    built_at: datetime | None
    rates: PlayerRates
    seasons: list[PlayerSeason]
    slots: list[PlayerSlots]
    ramp: PlayerRamp | None
    next: list[PlayerNext]
    status: list[PlayerStatus]
    recent: list[PlayerApp]
    not_available: list[TeamNotAvailable]


class PlayerListRow(BaseModel):
    player_id: int
    name: str
    team_id: int | None
    team: str | None
    competition: str | None
    season: int | None
    apps: int
    minutes: int
    line: str | None


class PlayerList(BaseModel):
    q: str
    players: list[PlayerListRow]
    note: str


# ---------------------------------------------------------------- competition coverage (D92)


class CoverageCell(BaseModel):
    status: str  # available / partial / absent / unknown / not audited
    ratio: float | None
    audited_at: datetime | None


class CoverageCap(BaseModel):
    capability: str
    label: str
    cell: CoverageCell


class CoverageBridge(BaseModel):
    matches: int  # UEFA matches against clubs of another league over `seasons`
    seasons: list[int]
    label: str  # bridged / thin / none
    q_league: str


class CoverageProjection(BaseModel):
    """D158 part 8: what the site shows for the competition's next fixtures, read from the
    stored forecasts (their 1X2 label as written), never from a rule about what should."""

    status: str  # checked / not_checked / failed / none (no forecast) / no_fixtures
    fixtures: int  # not-started matches kicking off within the window
    forecast: int  # of those, with a stored forecast
    days: int  # the window


class CoverageRow(BaseModel):
    competition_id: int
    league_id: str
    name: str
    country: str
    tier: str
    level: str
    is_national: bool
    group: str
    config: str | None
    seasons: list[int]
    audited_seasons: list[int]
    last_audited: datetime | None
    latest_audited_season: int | None
    latest: list[CoverageCap]
    matches: int
    finished: int
    bundle: str | None
    serves: str
    champion: OpsChampion | None
    bridge: CoverageBridge | None
    projection: CoverageProjection | None = None


class CoverageGroup(BaseModel):
    name: str
    about: str


class CoverageList(BaseModel):
    generated_at: datetime
    rows: list[CoverageRow]
    groups: list[CoverageGroup]
    capabilities: list[str]
    never: list[str]  # capabilities the provider offers nowhere
    bridged_min: int


class CoverageSeason(BaseModel):
    year: int
    cells: list[CoverageCap]
    matches: int
    finished: int
    results: int
    team_stats: int
    xg: int
    odds: int
    referee: int  # seen in a live fixture snapshot (from 2026-11); history is in R2
    lineups: int  # live lineup snapshots (from 2026-11)
    appearances: bool  # player appearances stored in R2 for this season


class CoverageStep(BaseModel):
    step: str
    done: bool
    needed: bool = True  # False: a history or calendar competition, which has no such step
    state: str
    how: str


class CoverageDetail(BaseModel):
    row: CoverageRow
    seasons: list[CoverageSeason]
    checklist: list[CoverageStep]


# ------------------------------------------------------------ knockout tracker (§16.10, D94)


class KnockoutLeg(BaseModel):
    match_id: int
    kind: str  # leg 1, leg 2, match, replay
    kickoff: datetime
    status: str
    home: str
    away: str
    home_id: int
    away_id: int
    score: str | None  # 90' (with extra time and penalties after it) once final
    linked: bool  # the match has a match page
    forecast: Headline | None  # the stored 1X2 of the latest milestone
    no_forecast: str | None
    trial: str | None = None  # D111: the forecast is an unproven model's, and why


class KnockoutTie(BaseModel):
    key: str
    competition_id: int
    season: int
    round: str
    a: str  # the home side of the single match or of leg 1
    b: str
    a_id: int
    b_id: int
    rule: str | None  # None: no written rule (results only)
    state: str
    state_text: str
    aggregate: list[int] | None  # side A, side B (two legs)
    away_goals: list[int] | None  # side A, side B, where the rule uses them
    winner: str | None
    how: str | None
    legs: list[KnockoutLeg]
    qualify: Qualify | None  # served national ties; club ties' trial (D131)
    qualify_sides: list[str] | None = None  # the listed home and away of qualify's leg
    going_through: str | None  # why there is no going-through probability


class KnockoutRound(BaseModel):
    season: int
    round: str
    first: datetime
    last: datetime
    ties: int
    decided: int
    open: bool
    rule: str | None
    items: list[KnockoutTie]  # empty for a collapsed round


class KnockoutCompetition(BaseModel):
    competition_id: int
    name: str
    country: str
    kind: str  # cup, uefa, national
    tier: str
    season: int
    rounds: list[KnockoutRound]  # newest first
    note: str | None


class KnockoutList(BaseModel):
    generated_at: datetime
    competitions: list[KnockoutCompetition]
    tournaments: list[TournamentEntry]
    not_available: list[Unavailable]


# --------------------------------------------------------------------------- overrides (D95)


class OverrideIn(BaseModel):
    """One override from the drawer (§8.5): a parametric scale factor on a team, or a
    structural field. `why` is required: the log keeps who, when, what and why."""

    kind: Literal["parametric", "structural"]
    entity_type: str = Field(max_length=16)
    entity_id: int | None = None
    attribute: str | None = Field(default=None, max_length=64)  # parametric
    mode: str | None = Field(default=None, max_length=16)  # parametric
    field: str | None = Field(default=None, max_length=64)  # structural
    value: bool | float
    why: str = Field(min_length=1, max_length=500)


class RevokeIn(BaseModel):
    why: str = Field(min_length=1, max_length=500)


class OverrideItem(BaseModel):
    kind: str  # parametric / structural
    override_id: int
    text: str
    applied_at: datetime
    applied_by: str
    why: str
    revoked_at: datetime | None = None
    revoked_by: str | None = None
    revoke_why: str | None = None


class OverrideOption(BaseModel):
    key: str
    label: str
    help: str


class OverrideCompare(BaseModel):
    market: str
    line: float | None
    selection: str
    model: Prob
    overridden: Prob


class OverridePanel(BaseModel):
    """The override drawer of one match (§16.4): what can be overridden and what cannot
    yet, the overrides in force and the full log, and the model's forecast beside the
    overridden one. The model's forecast stays the headline everywhere (D95 choice 2)."""

    match_id: int
    available: bool  # overrides can be added or revoked now
    reason: str | None = None  # why not
    locked: bool = False  # kickoff has passed
    home: str | None = None
    away: str | None = None
    home_id: int | None = None
    away_id: int | None = None
    attributes: list[OverrideOption]
    fields: list[OverrideOption]
    factor_min: float
    factor_max: float
    additive_max: float
    not_available: list[Unavailable]
    active: list[OverrideItem] = []
    log: list[OverrideItem] = []  # newest first, revoked ones included
    milestone: str | None = None  # the model's latest milestone
    base_generated_at: datetime | None = None
    model_run_id: int | None = None
    overridden_milestone: str | None = None  # the milestone it was re-simulated from
    set_hash: str | None = None
    generated_at: datetime | None = None
    terms: list[Term] = []
    compare: list[OverrideCompare] = []
    note: str | None = None


# ------------------------------------------------------- settings, notifications, audit (D96)


class AlertRoute(BaseModel):
    """One alert source and where it goes; the webhook's URL never leaves the server."""

    source: str
    what: str
    destination: Literal["alert webhook", "dashboard webhook"]
    env: str  # the variable holding the webhook (a repository secret in Actions)
    set_here: bool  # set in this machine's .env
    workflows: list[str]  # the workflows that pass that secret for this source
    switch: str  # what turns it on
    rule: str  # when it fires and how often it repeats
    last_sent: datetime | None = None  # the latest such alert in capture_log, where logged


class Threshold(BaseModel):
    """A threshold as the code uses it (`name` is module.CONSTANT)."""

    area: str
    name: str
    value: str
    meaning: str


class SettingsView(BaseModel):
    generated_at: datetime
    footer: str
    routes: list[AlertRoute]
    thresholds: list[Threshold]
    digest: str  # when and where the daily digest is posted
    notes: list[Unavailable]


AuditKind = Literal["override added", "override revoked", "promoted", "rejected", "retired"]


class AuditEntry(BaseModel):
    at: datetime
    kind: AuditKind
    who: str
    what: str
    competition_id: int | None
    competition: str | None
    why: str
    match_id: int | None = None  # an override's match (linked)
    ref: str | None = None  # a promotion's decision or judging run


class AuditOption(BaseModel):
    value: str
    label: str


class AuditLog(BaseModel):
    generated_at: datetime
    entries: list[AuditEntry]
    total: int  # before the filters
    kinds: list[str]
    competitions: list[AuditOption]
    whos: list[str]


class Digest(BaseModel):
    """The daily digest (D96): the posts in order, each at most 2,000 characters."""

    generated_at: datetime
    since: datetime
    posts: list[str]
    counts: dict[str, int]


# ------------------------------------------------------------- fixture congestion (D97)

CongestionKind = Literal["league", "domestic cup", "UEFA", "national team", "other"]


class CongestionFixture(BaseModel):
    match_id: int
    kickoff: datetime
    competition_id: int
    competition: str
    kind: CongestionKind
    home: bool
    opponent: str
    status: str
    counted: bool  # False: postponed or cancelled (no kickoff to count)
    rest_before_days: float | None  # since the team's previous counted match (any competition)
    rest_after_days: float | None  # to its next counted match
    overridable: bool  # a C1 league or cup match: the override drawer applies (D95)


class CongestionTeam(BaseModel):
    team_id: int
    name: str
    country: str
    cups_captured: bool  # the team's domestic cups are captured
    fixtures: list[CongestionFixture]
    heavy: bool


class CongestionHeavy(BaseModel):
    """A team the density rule picks, with the matches that trigger it."""

    team_id: int
    team: str
    competition_id: int  # the served league it is listed under
    competition: str
    rule: Literal["3 in 8 days", "under 72 h"]
    hours: float  # the span of the three matches, or the shortest gap
    fixtures: list[CongestionFixture]  # the triggering matches, in order


class CongestionLeague(BaseModel):
    competition_id: int
    name: str
    country: str
    tier: str
    teams: int
    fixtures: int  # in the window


class CongestionView(BaseModel):
    generated_at: datetime
    start: datetime
    end: datetime
    rule: str
    leagues: list[CongestionLeague]
    competition_id: int | None  # the league shown
    focus_team_id: int | None = None
    teams: list[CongestionTeam]
    heavy: list[CongestionHeavy]  # across every served league's teams
    not_available: list[Unavailable]
