# D162 holdout (cup5-20261227T155612Z): 2408 ties, the dev w fixed
blend minus class rates: 1X2 log loss -0.0092 [-0.0131, -0.0053] (-0.91%); RPS -0.0024 [-0.0035, -0.0013] (-1.09%)
cup 45: n 1660, log loss -0.37%
cup 48: n 117, log loss -3.36%
cup 66: n 351, log loss -1.44%
cup 81: n 65, log loss -6.55%
cup 137: n 11, log loss +1.64%
cup 143: n 204, log loss -1.90%
class away_higher: n 192, log loss -2.22%
class away_outside: n 57, log loss -2.47%
class both_outside: n 1681, log loss -0.10%
class home_higher: n 104, log loss -4.92%
class home_outside: n 325, log loss -3.50%
class same: n 49, log loss -1.34%
ECE home 0.0098 (limit 0.0272)
ECE draw 0.0069 (limit 0.0190)
ECE away 0.0063 (limit 0.0276)
pass: H1 beats the class rates on 1X2 log loss and RPS, intervals below 0
FAIL: H2 no cup worse than the class rates by > 1.0%
pass: H3 1X2 ECE within its noise floor
pass: leakage none
pass: tail under 0.001
labels {'1X2': 'failed'}; FAIL
