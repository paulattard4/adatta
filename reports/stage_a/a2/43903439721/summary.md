# Stage A, A2: cup terms against A1

816 dev cup ties. A1 rescored from its draws: largest probability difference from the stored A1 2.2e-16.

| term | ties moved | 1X2 log loss | RPS | 90' score log loss | worst cup segment | ECE h d a | passes |
|---|---|---|---|---|---|---|---|
| T1 | 776 | -0.03% [-0.29%, +0.24%] | -0.04% [-0.45%, +0.38%] | +0.09% [-0.04%, +0.22%] | FA Cup total:crps +0.78% | -0.0014 +0.0056 -0.0047 | no |
| T2 | 40 | -0.09% [-0.36%, +0.19%] | -0.17% [-0.58%, +0.24%] | -0.11% [-0.21%, +0.00%] | FA Cup 1X2:rps +0.38% | -0.0017 -0.0060 -0.0056 | no |
| T3 | 414 | -0.48% [-1.10%, +0.13%] | -0.72% [-1.67%, +0.22%] | +0.04% [-0.19%, +0.27%] | FA Cup total:crps +0.74% | +0.0086 +0.0083 -0.0113 | no |

- T1 fit: last posterior mean [0.024800382432029002] sd [0.028953366895391783] on 813 ties; largest edge mass 2.1e-05; prior sd 0.1 / 0.25 / 0.5 gives [[0.023191405848988628], [0.024800382432029002], [0.025048432679938705]].
- T1 predictive home / draw / away 0.450 / 0.245 / 0.304; observed 0.442 / 0.238 / 0.320.
- T2 predictive home / draw / away 0.434 / 0.251 / 0.315; observed 0.442 / 0.238 / 0.320.
- T3 fit: last posterior mean [0.06161453518055992, -0.048650192338582914] sd [0.034314259805076616, 0.04988979423465411] on 813 ties; largest edge mass 1.1e-04; prior sd 0.1 / 0.25 / 0.5 gives [[0.05620802160076627, -0.040418829952171734], [0.06161453518055992, -0.048650192338582914], [0.0624689545263914, -0.05011052921244734]].
- T3 predictive home / draw / away 0.439 / 0.244 / 0.317; observed 0.442 / 0.238 / 0.320.
