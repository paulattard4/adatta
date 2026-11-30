"""Edge and CLV (spec §16.4): downstream of the model, the only package that reads bookmaker
odds next to model outputs. Nothing in model, eval, sim or features imports it (principle 1).

- `scorers`: P3-e (f), the scorer forecasts against the anytime-goalscorer market (reads the
  kept raw odds snapshots itself).
- The Edge/CLV module of §15 (D80, docs/DASHBOARD_TASKS.md "Wave 2"), arithmetic on prices
  that `adatta.api.market` reads and `adatta.api.views` hands in:
  - `clv`: decision and closing prices, the de-margined market, EV, closing-line value;
  - `stats`: intervals clustered by match, the calibration cross-check (§15.4), summaries;
  - `gate`: the pre-registered edge test (`config/edge_live_gate.yml`), read once.
"""
