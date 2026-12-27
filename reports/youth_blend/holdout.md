# Men's youth internationals served blended: the holdout (D160, O56)

2816 matches (1965 competitive), 2025-01-01 to 2026-12-10 (exclusive), from 92 v2 refits; the weights as fixed on dev. The blend minus B_elo, negative is better:
- log loss: n 2816 -0.0617 [-0.0732, -0.0501] (-6.68%)
- RPS: n 2816 -0.0176 [-0.0211, -0.0141] (-8.99%)
- by segment, log loss (checked from 100): UEFA n 1396 -0.0400 [-0.0534, -0.0265] (-4.48%); CONMEBOL n 121 +0.0255 [-0.0203, +0.0714] (+2.76%); CONCACAF n 158 -0.0631 [-0.1215, -0.0047] (-7.30%); CAF n 199 -0.0069 [-0.0450, +0.0312] (-0.63%); AFC n 536 -0.1196 [-0.1493, -0.0899] (-12.94%); between confederations n 406 -0.1122 [-0.1519, -0.0724] (-11.60%); competitive n 1965 -0.0590 [-0.0729, -0.0451] (-6.66%); friendlies n 851 -0.0679 [-0.0887, -0.0471] (-6.72%); band u17 n 1145 -0.0704 [-0.0900, -0.0507] (-7.66%); band u20 n 1018 -0.0637 [-0.0820, -0.0454] (-6.67%); band u23 n 594 -0.0373 [-0.0597, -0.0149] (-4.24%)
- calibration, competitive (ECE / limit): home 0.018/0.032, draw 0.026/0.020, away 0.026/0.031
- wins by 4 or more: observed 0.163, the blend 0.170 [0.159, 0.180]
- goals markets, the blend minus B_c: OU 2.5 n 2816 -0.0189 [-0.0268, -0.0109] (-2.80%); BTTS n 2816 -0.0220 [-0.0293, -0.0147] (-3.18%)
- leakage: 0 of 2816 fail

Checks: H1 beats B_elo on 1X2 log loss and RPS, intervals below 0: pass; H2 no segment of 100+ worse than B_elo by > 1.0%: FAIL; H3 competitive 1X2 ECE within its noise floor: FAIL; H4 the observed 4+ share inside the blend's 90% band: pass
Labels: 1X2 failed, OU 2.5 failed, BTTS failed; every other market failed.
**The blend FAILS the youth internationals' holdout.**
