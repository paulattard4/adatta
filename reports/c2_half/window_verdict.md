## P3b-8 window (i): FAILS (chosen S0; gating c1, c3, c4)

- targets 863, scored 863 (out of scope 0)
- 1 coherence: 0 incoherent
- 2 gates: 17/17 refits pass; served by {'S0': 17}; failed {}
- 3 HT 1X2 log loss 1.0556 vs B_clim 1.1010: -0.0454 [-0.0640, -0.0268]; RPS -0.0146 [-0.0199, -0.0094]; HT/FT log loss 1.8320 vs 1.9324: -0.1004 [-0.1249, -0.0759]
- 4 (D85): ht_home slope 1.246 [0.931, 1.561] bias -0.0040 pass (ECE 0.0295); ht_draw slope 1.229 [0.438, 2.021] bias +0.0437 FAIL (ECE 0.0612); ht_away slope 1.051 [0.738, 1.364] bias -0.0397 pass (ECE 0.0578)
- 5 worst league vs B_clim +3.17%: 88 -7.32% (n 126), 94 -6.65% (n 107), 119 -0.82% (n 96), 144 -4.26% (n 117), 179 +3.17% (n 89), 203 -6.29% (n 117), 218 -2.64% (n 84), 345 -5.27% (n 127)
- power: n 863, sd 0.278, detectable 0.0265 (2.41%)
- HT over 1.5 (not served, reported): log loss 0.6709 vs B_clim 0.6703: +0.0006 [-0.0077, +0.0088]; Brier +0.0002 [-0.0036, +0.0040]; D85 slope 0.716 [0.229, 1.204] (B_clim 1.643); deciles (p, observed): 0.258/0.310, 0.297/0.360, 0.320/0.430, 0.338/0.360, 0.355/0.407, 0.370/0.345, 0.386/0.419, 0.405/0.430, 0.429/0.442, 0.484/0.483
- served check: {'matches_equal_to_1e-9': {'portugal': 9, 'netherlands': 9, 'belgium': 9, 'austria': 6, 'scotland': 6, 'turkey': 9, 'czechia': 8, 'denmark': 6}}
- reported: conditional {'S0': 1.453699081495558}; 2H if level observed 1.591 vs implied 1.520
