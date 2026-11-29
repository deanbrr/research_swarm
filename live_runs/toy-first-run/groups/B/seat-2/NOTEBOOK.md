# B.2 notebook, round 1 stage r1e1 (blind draft)

Brief: model-free noise floor of y|(a,b,c) + optimism of in-sample dev score vs parameter count.
Read: M000001, M000002, M000003, M000006, M000008 (scout). No other seats' round-1 messages read.

## Plan
1. floor.py -> floor.txt: 1-NN difference estimator (half mean squared y-diff to nearest neighbour, standardized inputs)
   on (a,b) and (a,b,c), bootstrap CI over pair terms; core (|a|,|b|<=1) vs shell.
   Also a local-linear leave-one-out variant (k-NN plane, leverage corrected) since plain NN is biased up on a slope.
   Would change my mind: floor far below 1.04 (=1.022^2 from M000006) => structure the polynomial misses.
2. RED-TEAM in same script: synthetic y = smooth surface (own quadratic OLS fit on a,b, used only as a slope-matched surface)
   + N(0, s2 known) on the real inputs, n=500, 200 reps; report bias of each estimator; correct real estimate.
3. optimism.py -> optimism.txt: in-sample vs 10-fold OOF MSE (20 repeats) for OLS with 2,4,5,6,10,20 params.
4. Candidate lin_ab.py (1,a,b), dev eval, post as result.
5. Post facts.

## Log
- floor.py -> floor.txt done. Real: NN1 (a,b) 1.0285 [0.8966,1.1676]; local-linear (a,b) 0.9589 [0.8311,1.0874].
  Synthetic (known s2=1): NN1 (a,b) bias +0.0476 (shell +0.0964), NN1 (a,b,c) bias +0.2058 (shell +0.3491); local-linear bias within 0.02.
  Corrected floors all 0.95..1.07; core vs shell intervals overlap. => floor ~1.0 variance, consistent with 1.022^2 of M000006.
- optimism.py -> optimism.txt done. optimism (oof - insample): p=2 +0.033, p=5 +0.027, p=6 +0.031, p=10 +0.048, p=20 +0.095.
  p=5 has the lowest OOF (1.0597); p=10/p=20 lower in-sample, higher OOF.
- lin_ab.py: candidate 1,a,b. Next: lint, dev eval, post.
- lin_ab.py dev eval E000009 (valid, health ok, mse 2.1010 in-sample). Evaluator flagged behaviour twin E000004 (A.1, corr 1.0); not read (blind stage).
- Posted: M000025 (result lin_ab), M000026 (floor fact), M000027 (estimator bias red-team fact), M000028 (optimism table fact).
- Dev evals used: 1. Selection looks used: 0 (brief: none unless the candidate is the only output).
- Note: bash heredocs containing apostrophes fail in this shell; write files with the Write tool (mk.py builds msgs/*.json).

## Closing, r1e1
Learned: noise floor about 1.0 in MSE units (bias-corrected (a,b) estimates 0.95..1.00, intervals roughly 0.83..1.12);
the 5-term polynomial OOF MSE 1.0597 already sits inside that interval; c adds nothing; no core/shell difference.
Optimism is small (0.03..0.10) for p<=20 OLS; OOF is lowest at p=5.
Open: synthetic check used a quadratic surface, so bias under sharper structure is unmeasured; bootstrap ignores pair dependence.
Next: (1) repeat the bias check with a rougher synthetic surface (e.g. kink or sine term) to bound what the floor could hide;
(2) measure optimism for B.1-style smoothers (kernel/kNN effective df) which is where it will be large;
(3) power: smallest extra-structure variance detectable at n=500 given sd 0.066 of the local-linear estimate.

# Round 1 stage r1e2 (exchange and build)
Read (files, not bb reads): B.1 notebook, tune.txt, build.txt. B.1: KRR(ab) ls=4 lam=0.03 lin=1, eff dof 9.30, CV 1.0071 on 400,
holdout 1.1199 (se 0.1604), dev E000012 0.9898; paired KRR - quadratic not distinguishable.
## Plan r1e2
X1 rough.py: synthetic bias/power check with rougher surfaces (quadratic + sine bump / kink of known variance v) on the real inputs:
   how much hidden structure variance v would the local-linear and NN floors absorb or reveal? Changes my mind if the floor
   estimators cannot see v ~ 0.05-0.1 (then "floor ~1.0" does not rule out gains of that size).
X2 smooth_opt.py: optimism (10-fold OOF minus in-sample) for kernel ridge at B.1 config across lengthscales, by effective dof,
   on all 500 rows, same folds as optimism.py; paired OOF difference KRR vs 5-term OLS and vs 6-term quadratic.
X3 dev-eval a candidate only if X2 shows a config distinguishable from the 5-term OLS; otherwise post the paired tie as a fact.
## Log r1e2
- bb reads used: M000011, M000036 (group A: tanh(a) sixth term, OOF gain -0.0405, row se ~0.020). 10 reads left.
- pool.py -> pool.txt: same 20x10-fold partitions, all 500 rows. OOF: five-term 1.0594, quadratic6 1.0642, five+tanh(a) 1.0190,
  KRR(ab) ls=4 lam=.03 (B.1 config) 1.0252 (dof 9.50, optimism +0.0367), ls=2 1.0438 (dof 18.56, +0.0775), ls=1 1.1212 (dof 42, +0.2088).
  Paired KRR(ls=4) - tanh-six = +0.0062 (row se 0.0121): tie. KRR - five-term -0.0342 (row se 0.0211). Blend 50/50 1.0166 (-0.0025 vs tanh, row se 0.0070).
  => B.1's "no structure beyond quadratic" (M000040, 400 rows, 5 folds) and A's tanh gain are the same ~0.035-0.04 effect; on 500 rows both routes find it.
- null.py -> null.txt: under five-term truth the tanh OOF gain has sd 0.0037 (mean +0.0026); observed -0.0310 never reached in 1000 sims,
  also not by best-of-6 searched terms. So the a-curvature beyond a^2 is not a search artefact. (Row-paired se 0.020 overstates null spread.)
  Floor estimators on rougher surfaces: local-linear k=20 stays 1.00-1.02 for smooth extra structure (var 0.04-0.10), 1.05 for freq-6 ripple.
- Read M000044 (B.1 already posted the pooled KRR vs tanh comparison; my pool.txt reproduces it, so cited, not re-posted). 9 reads left.
- lackfit.py -> lackfit.txt: T = residual variance - local-linear floor, null simulated. five-term z=+3.86 (k=20), +3.28 (k=40): rejected.
  five+tanh z=+2.30 (k=20, P .016) but +1.09 (k=40, P .13): unresolved, 0.00-0.05 variance may remain.
- build_blend.py -> cand_blend.py (0.5 tanh-six-term + 0.5 KRR ls=4, fitted on 500, inputs clipped to box; unclipped polynomial half >1000 at (50,50)).
  Dev E000017 mse 0.9860 (in-sample); OOF 1.0166 vs tanh 1.0190 (diff -0.0025, row se 0.0070): tie. Twins: E000015 (B.1), E000010, E000006.
- Posted r1e2: M000049 (optimism by effective dof), M000051 (null simulation: curvature gain is not a search artefact),
  M000052 (lack-of-fit), M000053 (floor on rougher surfaces), M000054 (blend result E000017).
- Dev evals this stage: 1. Selection looks: 0 (bucket step 0.6718 cannot separate candidates ~0.003 apart; blend not defended over components).
## Closing, r1e2
Learned: a-curvature beyond a^2 is real (null sim, lack-of-fit); tanh six-term, KRR(dof 9.5) and blend tie at OOF 1.017-1.025;
floor ~0.96-1.00; so at most ~0.02-0.06 MSE is left, and whether any remains after tanh is unresolved (k=20 vs k=40 disagree).
Optimism: ~0.026 for 5-6 term OLS, 0.037 at dof 9.5, 0.21 at dof 42: dev scores below ~0.99 from high-dof models should not be believed.
Next: (1) localise the k=20 lack-of-fit after tanh (which region of (a,b) carries T; b-direction or a*b saturation?);
(2) repeat lack-of-fit with k chosen by a pre-set rule and a second estimator (e.g. KRR LOO) to settle the k=20/k=40 disagreement;
(3) do not spend selection looks until the bucket step is finer than candidate differences.
