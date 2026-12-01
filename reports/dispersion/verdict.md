# D82 dev check: FAIL

Fit (2019-2021, 11517 matches): delta_home 0.1405 [0.0964, 0.1851], delta_away 0.0651 [0.0172, 0.1136]; likelihood ratio 48.2.

Check (2022-2023, 7737 matches), tilted minus production:
- 1X2:log_loss: -0.035% (upper -0.004%)
- 1X2:rps: -0.054% (upper -0.015%)
- OU2.5:log_loss: -0.024% (upper +0.004%)
- total:crps: -0.003% (upper +0.030%)
- ECE, tilted − production: home -0.0036, draw -0.0023, away -0.0012, over2.5 -0.0030
- variance/mean: home tilted 0.956 (production 1.036) vs observed 0.969; away 0.989 (1.024) vs 0.972
- home scores 0: tilted 0.2409, production 0.2560, observed 0.2376: pass
- home by 2+: tilted 0.2168, production 0.2200, observed 0.2107: pass
- home by 1: tilted 0.2089, production 0.2031, observed 0.2258: FAIL
- total 0-1: tilted 0.2589, production 0.2684, observed 0.2638: pass
- total CRPS by bundle: england -0.03%, france +0.00%, germany -0.03%, italy +0.01%, spain +0.03%

Checks:
- 1 route 2T: total CRPS and O/U 2.5 better, upper bound < +0.10%: pass
- 1 route 2T: 1X2 log loss and RPS no worse: pass
- 1 route 2T: ECE within +0.005: pass
- 2 dispersion within 0.02: pass
- 3 tails calibrated: FAIL
- 4 no bundle worse than 1.0%: pass
- 5 delta_home's interval excludes 0: pass
