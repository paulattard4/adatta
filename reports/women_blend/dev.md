# Women's internationals served blended: the dev fit (D159)

1151 dev matches (2023-2024) from 55 stored v2 refits. Weights in-sample: a sanity bar, not proof.

| class | dev matches | w (raw) | blend score log loss | B_c's | 4+ share observed / blend / v2 |
|---|---|---|---|---|---|
| new-new | 9 | 0.949 (0.698) | 3.3568 | 3.4272 | 0.222 / 0.431 / 0.437 |
| new-developing | 21 | 0.927 (0.506) | 3.6833 | 6.2890 | 0.190 / 0.422 / 0.428 |
| new-established | 5 | 0.940 (0.000) | 4.0644 | 3.7132 | 0.200 / 0.406 / 0.410 |
| developing-new | 29 | 0.921 (0.563) | 3.4972 | 3.7520 | 0.310 / 0.373 / 0.377 |
| developing-developing | 228 | 0.975 (1.000) | 3.0204 | 3.4208 | 0.175 / 0.206 / 0.205 |
| developing-established | 106 | 0.968 (1.000) | 2.8583 | 3.6894 | 0.198 / 0.194 / 0.191 |
| established-new | 10 | 0.948 (0.704) | 3.3579 | 3.5398 | 0.300 / 0.340 / 0.339 |
| established-developing | 127 | 0.901 (0.773) | 2.9344 | 3.2450 | 0.268 / 0.278 / 0.273 |
| established-established | 616 | 0.986 (1.000) | 2.8870 | 3.4461 | 0.180 / 0.186 / 0.187 |

Pooled w 0.956, shrunk with 300 matches.
Reported, 1X2 (negative is better): blend vs B_elo: log loss n 1151 -0.1028 [-0.1281, -0.0774] (-11.23%), RPS n 1151 -0.0326 [-0.0407, -0.0246] (-16.51%); v2 vs B_elo: log loss n 1151 -0.0984 [-0.1250, -0.0717] (-10.75%), RPS n 1151 -0.0315 [-0.0398, -0.0233] (-15.94%); blend vs v2: log loss n 1151 -0.0044 [-0.0071, -0.0016] (-0.54%), RPS n 1151 -0.0011 [-0.0016, -0.0006] (-0.68%)
Coherence, worst |sum - 1|: matrix 5.6e-16, 1X2 6.7e-16, OU 2.5 4.4e-16, BTTS 6.7e-16
Leakage: 0 of 1151 matches fail.

Checks: 1 every blend matrix and market sums to 1: pass; 2 per class of 100+ dev matches, blend score log loss no worse than B_c (a fail serves the class at w = 0): pass; leakage: every refit's training ended before it, at or before the match: pass
**The dev fit PASSES check 1.**
