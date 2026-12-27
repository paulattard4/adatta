# Men's youth internationals served blended: the dev fit (D160)

1704 dev matches (2023-2024) from 70 stored v2 refits. Weights in-sample: a sanity bar, not proof.

| class | dev matches | w (raw) | blend score log loss | B_c's | 4+ share observed / blend / v2 |
|---|---|---|---|---|---|
| new-new | 116 | 0.901 (0.726) | 3.4789 | 3.9967 | 0.224 / 0.208 / 0.209 |
| new-developing | 72 | 0.974 (1.000) | 3.1694 | 3.9466 | 0.181 / 0.188 / 0.189 |
| new-established | 4 | 0.969 (1.000) | 3.0909 | 4.8969 | 0.500 / 0.268 / 0.269 |
| developing-new | 90 | 0.930 (0.802) | 3.7266 | 4.8830 | 0.344 / 0.201 / 0.193 |
| developing-developing | 464 | 0.988 (1.000) | 3.0307 | 3.3000 | 0.129 / 0.152 / 0.151 |
| developing-established | 159 | 0.979 (1.000) | 3.0007 | 3.5420 | 0.126 / 0.149 / 0.149 |
| established-new | 7 | 0.969 (1.000) | 3.4904 | 4.5567 | 0.571 / 0.335 / 0.338 |
| established-developing | 241 | 0.982 (1.000) | 2.8335 | 3.1991 | 0.237 / 0.245 / 0.244 |
| established-established | 551 | 0.959 (0.954) | 2.9351 | 3.3812 | 0.123 / 0.139 / 0.141 |

Pooled w 0.968, shrunk with 300 matches.
Reported, 1X2 (negative is better): blend vs B_elo: log loss n 1704 -0.0394 [-0.0533, -0.0255] (-4.34%), RPS n 1704 -0.0113 [-0.0157, -0.0069] (-5.92%); v2 vs B_elo: log loss n 1704 -0.0384 [-0.0526, -0.0243] (-4.24%), RPS n 1704 -0.0109 [-0.0154, -0.0064] (-5.72%); blend vs v2: log loss n 1704 -0.0010 [-0.0024, +0.0004] (-0.11%), RPS n 1704 -0.0004 [-0.0007, -0.0001] (-0.21%)
Coherence, worst |sum - 1|: matrix 6.7e-16, 1X2 6.7e-16, OU 2.5 6.7e-16, BTTS 6.7e-16
Leakage: 0 of 1704 matches fail.
By age band, 1X2 log loss, the blend minus B_elo: u17 n 577 -0.0479 [-0.0729, -0.0229] (-5.10%); u20 n 599 -0.0614 [-0.0852, -0.0377] (-6.69%); u23 n 522 -0.0064 [-0.0293, +0.0166] (-0.74%)

Checks: 1 every blend matrix and market sums to 1: pass; 2 per class of 100+ dev matches, blend score log loss no worse than B_c (a fail serves the class at w = 0): pass; leakage: every refit's training ended before it, at or before the match: pass
**The dev fit PASSES check 1.**
