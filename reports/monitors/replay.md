# P4-b monitor replay (2026-12-02T09:15+00:00)

Captured leagues: 62. Counts only; 0 API requests.

## Freshness (since 2026-11-05)
- Late first results (> 6 h) by week: {'2026-W45': 260, '2026-W46': 86, '2026-W47': 51, '2026-W48': 4}
- Overdue now: 0
- Calendar gaps > 36 h: none; stale now: none

## Score sanity
- Live window (30 days), what would alert: nothing
- All history (listed, not fixed): {'sanity negative': 3, 'sanity half': 8, 'sanity et': 5}
- Provider gaps, never alerted: all history {'noscore': 249, 'nopens': 29}, live window {'noscore': 20, 'nopens': 5}

## Prediction drift (P4-c), consecutive refits, same fixtures
- {'fixtures_projected': 635, 'refit_pairs': 55, 'with_min_fixtures': 55, 'muted': 24, 'flagged': 0, 'max_abs_change': {'home': 0.0167, 'draw': 0.0089, 'away': 0.0197}, 'max_rel_goals': 0.0205, 'leagues': 18}

## Payload shapes (baseline before 2026-11-18)
- Baseline samples: {'/coachs': 1, '/countries': 1, '/fixtures': 39, '/injuries': 22, '/leagues': 39, '/odds': 14, '/players/squads': 6, '/sidelined': 1, '/standings': 9, '/status': 2, '/teams': 4, '/v1/archive': 18, '/v1/elevation': 3, '/v1/forecast': 27, '/v1/search': 18, '/venues': 5, 'venues': 1}
- Checked after: 250 non-empty payloads (57 empty)
- Drift: none
