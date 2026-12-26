# Women's internationals served blended: the holdout (D159, O55)

1352 matches (730 competitive), 2025-01-01 to 2026-12-08 (exclusive), from 54 v2 refits; the weights as fixed on dev. The blend minus B_elo, negative is better:
- log loss: n 1352 -0.0924 [-0.1144, -0.0705] (-10.91%)
- RPS: n 1352 -0.0284 [-0.0352, -0.0216] (-15.70%)
- by segment, log loss (checked from 100): UEFA n 486 -0.0728 [-0.1007, -0.0448] (-9.14%); CONMEBOL n 82 -0.0523 [-0.1202, +0.0155] (-5.73%); CONCACAF n 110 -0.1638 [-0.2476, -0.0801] (-21.69%); CAF n 227 -0.0512 [-0.1054, +0.0030] (-5.39%); AFC n 188 -0.1743 [-0.2377, -0.1110] (-20.73%); OFC n 40 -0.0787 [-0.2379, +0.0806] (-8.69%); between confederations n 219 -0.0901 [-0.1613, -0.0189] (-10.35%); competitive n 730 -0.1045 [-0.1319, -0.0772] (-13.31%); friendlies n 622 -0.0783 [-0.1136, -0.0429] (-8.51%)
- calibration, competitive (ECE / limit): home 0.035/0.049, draw 0.009/0.031, away 0.034/0.047
- wins by 4 or more: observed 0.231, the blend 0.227 [0.211, 0.243]
- goals markets, the blend minus B_c: OU 2.5 n 1352 -0.0377 [-0.0518, -0.0235] (-5.62%); BTTS n 1352 -0.0227 [-0.0341, -0.0113] (-3.35%)
- leakage: 0 of 1352 fail

Checks: H1 beats B_elo on 1X2 log loss and RPS, intervals below 0: pass; H2 no segment of 100+ worse than B_elo by > 1.0%: pass; H3 competitive 1X2 ECE within its noise floor: pass; H4 the observed 4+ share inside the blend's 90% band: pass
Labels: 1X2 checked, OU 2.5 checked, BTTS checked; every other market not checked.
**The blend PASSES the women's holdout.**

