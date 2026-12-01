# D78 item 3, C2: results grid vs weekly on dev: PASS

Warm top-flight matches 10780, predicted from a trigger refit 3928; trigger refits with targets: portugal 115, netherlands 26, belgium 58, austria 17, scotland 57, turkey 136, czechia 47, denmark 129

- affected, 1X2:log_loss: -0.03% (diff -0.00032 [-0.00080, +0.00016], n 3928) (needs diff <= 0)
- affected, 1X2:rps: -0.04% (diff -0.00007 [-0.00023, +0.00008], n 3928) (needs diff <= 0)
- all, 1X2:log_loss: -0.01% (diff -0.00012 [-0.00029, +0.00006], n 10780) (needs diff <= 0)
- all, 1X2:rps: -0.01% (diff -0.00003 [-0.00008, +0.00003], n 10780) (needs diff <= 0)
- ECE on affected, results - weekly (needs <= +0.005): p_home -0.0013, p_draw +0.0006, p_away +0.0016
- matches not predicted from a trigger, max |p_home| difference: 4.5e-04

Per bundle (reported):
- portugal: affected 823, log loss +0.03%, RPS +0.10%
- netherlands: affected 219, log loss -0.18%, RPS -0.33%
- belgium: affected 409, log loss -0.13%, RPS -0.18%
- austria: affected 102, log loss +0.15%, RPS +0.17%
- scotland: affected 309, log loss -0.03%, RPS -0.02%
- turkey: affected 1088, log loss -0.07%, RPS -0.11%
- czechia: affected 354, log loss +0.01%, RPS +0.07%
- denmark: affected 624, log loss +0.02%, RPS +0.03%
