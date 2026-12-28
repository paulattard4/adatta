# adatta — working rules

Probabilistic football forecasting platform. Reference spec: `docs/adatta_architecture_v2.pdf` (Revision 2). If code and spec disagree, stop and raise it; do not silently diverge.

## Principles (non-negotiable)
1. **Odds are never model features.** Odds are stored for Edge/CLV evaluation only, downstream of the model.
2. **Temporal contract on every fact:** `event_time`, `published_at`, `observed_at`, `ingested_at`, `valid_from/to`, `superseded_at`. No training or evaluation row may use information not observable at its as-of time (no leakage).
3. **Every row carries `source_id`.** Adapters are the only code that knows a provider's shape (API-Football, Open-Meteo, Transfermarkt for values/contracts only).
4. **Keep raw payloads** (R2/object store, >= 1 year) so any normalised table can be rebuilt.
5. **Baseline first:** results-only Dixon-Coles is the benchmark every later layer must beat on the walk-forward harness.
6. **Full-time score matrix is primary;** halves are conditional binomial-thinning splits within each draw.
7. **Lineup offset enters Layer 6 exactly once** and is in the training likelihood.
8. **Degrade gracefully:** missing capability for a competition/season (see capability table) falls back to the simpler layer, never to imputed fiction.
9. **Schema is sport-agnostic** where cheap (team_level, is_national, parent_team_id, PlayerRegistration).
10. Youth football: no restriction (owner, D60, 2026-11-27). Youth matches and players are captured, shown, forecast and priced like senior ones. Youth sides stay out of a senior model's training unless that model is built to include them (a modelling choice, not a policy).
11. **Every competition is projected (owner, D158, 2026-12-24):** a competition with a fixture list is forecast for every market on the simplest model it has, each market labelled checked, not checked, or failed and blended with base rates. Gates decide which model replaces the served one, never whether a competition is shown.

## Conventions
- Python 3.12, `uv` for env/deps, Polars for dataframes, PyMC + ArviZ for inference, SQLAlchemy + Alembic for the DB, FastAPI for the API.
- Type hints everywhere; `ruff` + `mypy` + `pytest` must pass before commit.
- UTC timestamps only. Money/odds as decimal odds.
- Migrations are forward-only Alembic revisions; never edit an applied one.
- Seeds fixed and logged; every model run writes a reproducibility manifest (code SHA, data snapshot, seed, library versions).
- No secrets in the repo. `.env` is git-ignored; provide `.env.example`.

## Working rules
- Small, reviewable steps; one Phase 0 task at a time (see `docs/PHASE0_TASKS.md`).
- Before building a layer, state its acceptance test (metric, segment, gate) first.
- Evaluation: dev window vs locked holdout vs live period. Never tune on the holdout.
- Phase 1b gate (D18): any improvement on 1X2 log loss and RPS vs Phase 1a counts, if the paired 95% interval excludes zero, no segment is worse than 1.0%, and the model is feasible (passes the inference gates, runs within the production budget).
- Promotion routes (D59, `docs/GATE_POLICY.md`): beside D18's "proven better", a challenger may pass as non-inferior (1X2 log loss and RPS better on the point estimate, each paired 95% upper bound under +0.10%; a totals form for terms acting on total goals) or as a stacked blend fitted on dev and judged once. Same safeguards; one step at a time against the served model; production must stay provably better than Phase 1a on every window (a failure is raised, not auto-reverted); every acceptance states its detectable gain; a challenger is judged once, on its group's holdout (opened or not) or its fresh window (D165, owner 2026-12-28); a changed version, or one prompted by a holdout result, goes to the fresh window; each holdout keeps a tally (99% from its fourth D165 read); a verdict is never re-judged; live windows monitor.
- Inference gates: R-hat, ESS, divergences, PPC (incl. dispersion), prior sensitivity, identifiability.
- Respect API-Football quota (Pro: ~7,500 req/day, ~300/min — verify). Every adapter goes through the quota planner; upgrade trigger ~70% sustained use.
- Ask before: spending money, adding a paid service, destructive DB operations.
