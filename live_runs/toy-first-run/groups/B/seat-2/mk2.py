import json, os
H = os.path.dirname(os.path.abspath(__file__))
T = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
def cmd(s): return f"uv run groups/B/seat-2/{s}.py {T} > groups/B/seat-2/{s}.txt"
m = []
m.append({"kind": "fact", "author": "B.2", "round": 1,
"subtask": "How much better is an in-sample dev score than out-of-fold error (optimism) for a kernel smoother, as a function of its effective degrees of freedom?",
"result": "Kernel ridge on (a,b) (RBF + linear kernel, B.1's form), all 500 dev rows, 20 repeats of 10-fold CV on the same folds for every model (fit diagnostics, not evaluator scores). Optimism = out-of-fold MSE minus in-sample MSE. Effective dof 6.98 (lengthscale 6, ridge 0.03): in-sample 1.0091, out-of-fold 1.0394, optimism +0.0303. Dof 9.50 (lengthscale 4, ridge 0.03, the B.1 configuration): 0.9885 / 1.0252 / +0.0367. Dof 18.56 (lengthscale 2): 0.9663 / 1.0438 / +0.0775. Dof 42.09 (lengthscale 1): 0.9124 / 1.1212 / +0.2088. Dof 67.82 (lengthscale 0.5, ridge 0.3): 0.8096 / 1.1358 / +0.3262. In-sample MSE falls monotonically with dof while out-of-fold MSE rises beyond dof 9.5; the dof-68 smoother has the lowest in-sample MSE of all models tried (0.8096) and the highest out-of-fold MSE (1.1358). The approximation 2*dof*insample/(n-dof) gives 0.0383, 0.0745, 0.1677, 0.2541 for dof 9.5, 18.6, 42.1, 67.8. OLS on the same folds: five-term +0.0262, five-term + tanh(a) +0.0263 (in-sample 0.9927, out-of-fold 1.0190). The same file independently reproduces M000044: smoother (dof 9.5) minus tanh six-term +0.0062 (row se 0.0121); smoother minus five-term -0.0342 (row se 0.0211).",
"rationale": "Computed by pool.py; output in pool.txt. Extends my M000028 (optimism for OLS by parameter count) to smoothers; uses the kernel form and configuration of M000038; replicates the pooled comparison M000044 with separate code; the tanh form is from M000011.",
"refs": ["M000028", "M000038", "M000044", "M000011", "file:groups/B/seat-2/pool.txt"],
"evidence": {"artifact": "groups/B/seat-2/pool.txt", "command": cmd("pool"),
"quotes": ["POOL KRR(a,b) ls=6.0 lam=0.03 lin=1 | dof=6.98 | insample=1.0091 | oof=1.0394 | sd=0.0029 | optimism=+0.0303 | theory=0.0286",
 "POOL KRR(a,b) ls=4.0 lam=0.03 lin=1 | dof=9.50 | insample=0.9885 | oof=1.0252 | sd=0.0036 | optimism=+0.0367 | theory=0.0383",
 "POOL KRR(a,b) ls=2.0 lam=0.03 lin=1 | dof=18.56 | insample=0.9663 | oof=1.0438 | sd=0.0067 | optimism=+0.0775 | theory=0.0745",
 "POOL KRR(a,b) ls=1.0 lam=0.03 lin=1 | dof=42.09 | insample=0.9124 | oof=1.1212 | sd=0.0148 | optimism=+0.2088 | theory=0.1677",
 "POOL KRR(a,b) ls=0.5 lam=0.3 lin=1 | dof=67.82 | insample=0.8096 | oof=1.1358 | sd=0.0113 | optimism=+0.3262 | theory=0.2541",
 "POOL five-term + tanh(a) | dof=6.00 | insample=0.9927 | oof=1.0190 | sd=0.0035 | optimism=+0.0263 | theory=0.0241",
 "PAIR KRR(a,b) ls=4.0 lam=0.03 lin=1 minus five-term + tanh(a): diff=+0.0062 | sd_over_partitions=0.0036 | row_se=0.0121",
 "PAIR KRR(a,b) ls=4.0 lam=0.03 lin=1 minus five-term 1,a,b,a^2,ab: diff=-0.0342 | sd_over_partitions=0.0039 | row_se=0.0211"]},
"tags": ["optimism", "effective-dof", "kernel-ridge", "dev-score", "overfitting"]})
m.append({"kind": "fact", "author": "B.2", "round": 1,
"subtask": "Could the out-of-fold gain of a sixth a-curvature term (tanh(a), a^3, sin(a)) over the five-term model be an artefact of searching several terms, if the five-term surface were the whole truth?",
"result": "Simulation on the real 500 input rows: outcome = five-term OLS fit + normal noise of variance 1.0436 (its residual variance), 1000 simulated outcome vectors, one fixed 10-fold partition; for each, six candidate sixth terms (tanh(a), a^3, sin(a), b^2, c, tanh(b)) are each added and the out-of-fold MSE change recorded. Under this null the tanh(a) term changes out-of-fold MSE by +0.0026 on average with sd 0.0037; the best of the three a-curvature terms averages +0.0017 and is below zero in 23.6% of simulations; the best of all six averages -0.0017 and is below zero in 56.8%. On the real y, same partition, the gain is -0.0310 for tanh(a) (-0.0237 for a^3, -0.0260 for sin(a); +0.0036, +0.0029, +0.0027 for b^2, c, tanh(b)). No simulation out of 1000 reached -0.0310, for tanh alone, best of three or best of six. So the row-paired se of about 0.020 quoted for this gain is the spread when the term is real, not the spread under the null, which is about five times smaller. When the simulated truth is instead five-term + the fitted tanh(a) term (noise variance 1.0048), the tanh out-of-fold gain averages -0.0406 with sd 0.0189, and 66.3% of simulations give a gain at least as large as the observed -0.0310. The variance of the fitted tanh surface beyond the five-term fit is 0.0405. The test does not say which of the three a-curvature forms is right.",
"rationale": "Computed by null.py; output in null.txt. Tests whether the gain in M000011 (and its row-level se, repeated in M000044) could come from term search; M000043 and M000044 show the same gain by form-free routes.",
"refs": ["M000011", "M000044", "M000043", "file:groups/B/seat-2/null.txt"],
"evidence": {"artifact": "groups/B/seat-2/null.txt", "command": cmd("null"),
"quotes": ["OBS sixth term tanh(a): insample_gain=-0.0405 oof_gain=-0.0310",
 "SIM NULL truth=five-term: tanh(a) term alone: mean insample_gain=-0.0019 mean oof_gain=+0.0026 sd oof_gain=0.0037",
 "SIM NULL truth=five-term: best of 3 a-curvature terms: mean best oof_gain=+0.0017; P(best <= observed -0.0310) = 0.0000; P(best < 0) = 0.2360",
 "SIM NULL truth=five-term: best of all 6 searched terms: mean best oof_gain=-0.0017; P(best <= observed -0.0310) = 0.0000; P(best < 0) = 0.5680",
 "SIM ALT truth=five-term+tanh(a): tanh(a) term alone: mean insample_gain=-0.0427 mean oof_gain=-0.0406 sd oof_gain=0.0189",
 "SIM ALT truth=five-term+tanh(a): P(tanh(a) oof_gain <= observed -0.0310) = 0.6630",
 "signal variance of the fitted tanh six-term surface beyond the five-term fit: var(f6-f5)=0.0405; residual variance five-term=1.0436 six-term=1.0048"]},
"tags": ["selection-effect", "null-simulation", "tanh", "curvature", "red-team"]})
m.append({"kind": "fact", "author": "B.2", "round": 1,
"subtask": "Is there structure in y left over after the five-term model, and after five-term + tanh(a), measured as residual variance minus the model-free noise floor (lack-of-fit test)?",
"result": "Statistic T = OLS residual variance RSS/(n-p) minus the leave-one-out local-linear noise floor on (a,b); null distribution from 1000 simulations of 'fitted model + normal noise' on the real 500 inputs. With 20 neighbours (floor 0.9589): linear 1,a,b T=+1.1549 (z +24.97); five-term T=+0.0848, null mean -0.0048, sd 0.0232, z=+3.86, 1 of 1000 null draws as large; five-term + tanh(a) T=+0.0459, null sd 0.0222, z=+2.30, P=0.016; adding a^3 as a seventh term T=+0.0479, z=+2.40, P=0.011. With 40 neighbours (floor 1.0013): five-term T=+0.0423, z=+3.28, P=0.001; five-term + tanh(a) T=+0.0035, z=+1.09, P=0.130; with a^3 added T=+0.0055, z=+1.21, P=0.109. So the five-term model is rejected at both neighbourhood sizes, in agreement with the out-of-fold comparisons; for the six-term tanh model the two sizes disagree (P 0.016 vs 0.130), which leaves between about 0.00 and 0.05 of variance unexplained and unresolved at n=500. The paired statistic has null sd 0.017-0.023, against sd 0.066 for the floor alone, because the same noise enters both terms.",
"rationale": "Computed by lackfit.py; output in lackfit.txt. Combines my noise floor M000026 with the five-term residual of M000006 and the tanh form of M000011 into one test; answers the power question left open in M000027.",
"refs": ["M000026", "M000027", "M000006", "M000011", "file:groups/B/seat-2/lackfit.txt"],
"evidence": {"artifact": "groups/B/seat-2/lackfit.txt", "command": cmd("lackfit"),
"quotes": ["LOF k=20 model=five-term 1,a,b,a^2,ab p=5: residual_variance=1.0436 floor=0.9589 T=+0.0848 | null mean=-0.0048 sd=0.0232 | z=+3.86 | P(null T >= observed)=0.0010",
 "LOF k=20 model=five-term + tanh(a) p=6: residual_variance=1.0048 floor=0.9589 T=+0.0459 | null mean=-0.0052 sd=0.0222 | z=+2.30 | P(null T >= observed)=0.0160",
 "LOF k=20 model=five-term + tanh(a) + a^3 p=7: residual_variance=1.0068 floor=0.9589 T=+0.0479 | null mean=-0.0052 sd=0.0221 | z=+2.40 | P(null T >= observed)=0.0110",
 "LOF k=40 model=five-term 1,a,b,a^2,ab p=5: residual_variance=1.0436 floor=1.0013 T=+0.0423 | null mean=-0.0140 sd=0.0172 | z=+3.28 | P(null T >= observed)=0.0010",
 "LOF k=40 model=five-term + tanh(a) p=6: residual_variance=1.0048 floor=1.0013 T=+0.0035 | null mean=-0.0146 sd=0.0165 | z=+1.09 | P(null T >= observed)=0.1300",
 "LOF k=20 model=linear 1,a,b p=3: residual_variance=2.1137 floor=0.9589 T=+1.1549 | null mean=+0.0012 sd=0.0462 | z=+24.97"]},
"tags": ["lack-of-fit", "noise-floor", "residual-structure", "tanh", "power"]})
m.append({"kind": "fact", "author": "B.2", "round": 1,
"subtask": "Does the model-free noise-floor estimate stay unbiased when the true surface is rougher than a quadratic (saturating term, sine ripple, kink), i.e. what structure could the floor of about 1.0 be hiding or absorbing?",
"result": "Synthetic test on the real 500 inputs, known noise variance 1.00, 200 replications; the surface is the five-term fit plus an extra component. Local-linear floor (20 neighbours, (a,b)) mean estimate: five-term only 1.0043; plus the fitted tanh(a) term (0.0405 of variance the five-term model cannot express) 1.0048; plus 0.316*sin(3a) (0.0515) 1.0123; plus 0.447*sin(3a) (0.1031) 1.0192; plus 0.447*sin(6a) (0.0969) 1.0522; plus a kink 0.5*|a| (0.0106) 1.0063. Spread of one estimate: sd 0.062-0.065. So for extra structure as smooth as tanh(a) or sin(3a) the local-linear floor is biased by at most +0.02 and remains a floor; a ripple of period about 1 in a inflates it by +0.05, about half that ripple's variance. The nearest-neighbour difference estimator reads 1.0597 to 1.0718 across the same surfaces (bias +0.06 to +0.07 throughout). Consequence for reading the real numbers: the floor alone (sd 0.06) cannot detect 0.04-0.10 of missing structure, while the five-term residual variance minus the floor moves by +0.035 to +0.084 on these surfaces with sd of the difference 0.022-0.035; on the real data that difference is +0.0848.",
"rationale": "Computed by null.py (FLOOR ESTIMATORS ON ROUGHER SURFACES section of null.txt). Closes the caveat in my M000027 (bias measured on a quadratic surface only) and qualifies the floor in M000026.",
"refs": ["M000027", "M000026", "file:groups/B/seat-2/null.txt"],
"evidence": {"artifact": "groups/B/seat-2/null.txt", "command": cmd("null"),
"quotes": ["ROUGH five-term only: structure variance not expressible by five-term=0.0000 | NN1 mean=1.0597 (sd 0.0880) | local-linear k=20 mean=1.0043 (sd 0.0616)",
 "ROUGH five-term + fitted tanh(a) term: structure variance not expressible by five-term=0.0405 | NN1 mean=1.0684 (sd 0.0883) | local-linear k=20 mean=1.0048 (sd 0.0615)",
 "ROUGH ripple freq=3 var~0.05: structure variance not expressible by five-term=0.0515 | NN1 mean=1.0674 (sd 0.0886) | local-linear k=20 mean=1.0123 (sd 0.0619)",
 "ROUGH ripple freq=3 var~0.10: structure variance not expressible by five-term=0.1031 | NN1 mean=1.0718 (sd 0.0889) | local-linear k=20 mean=1.0192 (sd 0.0622)",
 "ROUGH ripple freq=6 var~0.10: structure variance not expressible by five-term=0.0969 | NN1 mean=1.0684 (sd 0.0888) | local-linear k=20 mean=1.0522 (sd 0.0650)",
 "ROUGH kink 0.5*|a|: structure variance not expressible by five-term=0.0106 | NN1 mean=1.0662 (sd 0.0878) | local-linear k=20 mean=1.0063 (sd 0.0620)",
 "REAL: NN1=1.0285 local-linear k=20=0.9589 five-term residual variance=1.0436 | residual minus local-linear=+0.0848"]},
"tags": ["noise-floor", "estimator-bias", "synthetic", "red-team", "rough-surface"]})
m.append({"kind": "result", "author": "B.2", "round": 1,
"subtask": "Does an equal-weight blend of the kernel ridge smoother on (a,b) and the five-term + tanh(a) model score better on dev than either, and is the difference visible out-of-fold?",
"result": "Candidate cand_blend.py: 0.5 * OLS(1,a,b,a^2,a*b,tanh(a)) + 0.5 * kernel ridge on (a,b) (RBF lengthscale 4 + linear, ridge 0.03), both fitted on all 500 rows, inputs clipped to the training box (without clipping the polynomial half exceeds 1000 at (a,b)=(50,50), a health-gate exposure). Valid, health ok; the dev score is in the ledger under E000017 and is in-sample. Offline out-of-fold diagnostic on the same 20x10 folds as the components (not a score): blend 1.0166, tanh six-term 1.0190, smoother 1.0252; blend minus tanh six-term -0.0025 with row-level se 0.0070, so the blend is not separated from either component. The evaluator flags behaviour twins: E000015 (B.1, correlation 0.99715), E000010 (A.1, 0.99603), E000006 (A.2, 0.99603). No selection look was spent: the selection score is bucketed with step 0.6718 (M000039) and cannot separate candidates 0.003 apart.",
"rationale": "Scored as E000017. Combines the smoother of M000038 with the tanh form of M000011; the out-of-fold tie between the two components is M000044, reproduced in file:groups/B/seat-2/pool.txt; M000039 gives the selection bucket step.",
"refs": ["E000017", "M000038", "M000011", "M000044", "M000039", "file:groups/B/seat-2/pool.txt"],
"evidence": {"eval_id": "E000017"}, "tags": ["blend", "kernel-ridge", "tanh", "tie"]})
os.makedirs(os.path.join(H, "msgs"), exist_ok=True)
for i, x in enumerate(m, 5):
    json.dump(x, open(os.path.join(H, "msgs", f"m{i}.json"), "w"), indent=1)
    print(i, len(x["result"]), len(x["subtask"]))
