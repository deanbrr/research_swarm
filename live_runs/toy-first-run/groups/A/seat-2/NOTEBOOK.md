# A.2 notebook - round 1 stage r1e1 (blind draft)
Brief: decide by out-of-fold error whether a^3 / sin(a) / tanh(a) earns a place over five-term 1,a,b,a^2,a*b (M000004, M000007).
Plan (all offline in analysis.py -> analysis.txt; these are fit diagnostics, not scores):
 E1 reproduce M000007 augmented fits. Changes mind: coefficients differ from scout.
 E2 repeated 10-fold CV (50 repeats), paired OOF MSE diff vs five-term, sd across repeats. Winner needs |mean diff| > spread.
 E3 grid a in [-6,6], b in {-2,0,2}: where forms diverge by >1.
 E4 red team: drop |a|>2 (28 rows), refit, predict them; squared error per form.
 Then: candidate only if E2 passes; clip a to training range before the extra term.

## Offline outcomes (analysis.txt; fit diagnostics, not scores)
- E1 reproduces M000007 (a^3 +0.0768 t+4.08; sin -0.732; tanh -1.1756).
- E2: all three augmented forms better OOF in 50/50 repeats; diff vs five: a^3 -0.0343 (sd 0.0038), sin -0.0366 (0.0037), tanh -0.0405 (0.0033).
  Caveat E2b: row-paired SE of the diff in one partition is ~0.020, so the gain is ~2 SE over rows; larger per-row in |a|>2.
- E3: augmented forms agree within 0.52 for |a|<=3, diverge >1 from |a|=4 (spread ~2.2-2.5), ~12 at |a|=6.
- E4 red team (fit |a|<=2, predict 28 tail rows): five 1.4507; a^3 1.9575 (WORSE); sin 1.3523; tanh 0.9991.
  Without the single |a|>3 row: five 1.1296, a^3 1.9473, sin 1.4019 (worse), tanh 0.9566. Only tanh survives both.
- Decision: build tanh form, a clipped to training range inside tanh. cand_tanh/; reference cand_five/.

## Evaluations and posts (r1e1 closed)
- E000005 dev five-term reference: -1.0331917451932897 (twin of A.1 E000003). Posted M000015.
- E000006 dev tanh-clipped (cand 0002b20e656a): -0.9927113299048823, health ok. Posted M000016.
- E000007 selection look (1 of 2 used) on tanh: coarse -0.6718285301, beats incumbent by one paired se. Posted M000018.
- Facts: M000011 (CV), M000012 (grid divergence), M000014 (tanh tail red-team). Dead end: M000013 (a^3 and sin fail held-out tail).
- Red-team outcome: tanh lower on held-out tail (0.9991 vs 1.4507; 0.9566 vs 1.1296 without the |a| above 3 row) but within about 1.2 paired se.
## Next
- Gain over five-term is about 0.04 MSE, about 2 row-level se; selection buckets (0.67) cannot confirm it. Stage 2: compare with A.1 five-term; test a sign-symmetric saturating alternative (a/(1+|a|)), and whether held-out a has wider range than train.
- Code: analysis.py, cand_tanh/candidate.py, cand_five/candidate.py; messages m1..m7.json.

# Round 1 stage r1e2 (exchange and build)
Read group A headers (M000017, 19-24): A.1 independently finds five-term OOF 1.0597, a^3 -0.0340 in 20/20 repeats (M000020) - agrees with my M000011. A.1 M000023: a*b coef larger in core (0.9855 vs 0.8999).
Plan (offline -> analysis2.txt; diagnostics, not scores):
 S1 per-row dev errors E000006 vs E000005 (series files) by |a| band: is the tanh gain only in the tail? Changes mind: gain entirely in |a|>2.
 S2 other bounded forms by same CV + held-out tail: a/(1+|a|), arctan(a), tanh(k a) k in grid. Changes mind: tanh is not special / unbounded-slope forms do as well -> effect is generic saturation.
 S3 interaction saturation hinted by M000023: add b*tanh(a) (or replace a*b). Keep only if CV diff > repeat spread AND tail test passes.
 S4 residual scan of tanh model vs a, b, c bins; any leftover term must pass S2-style tests.

## r1e2 outcomes (analysis2.py -> analysis2.txt; diagnostics, not scores)
- S1 (M000029): tanh dev gain is not tail-only: |a|<=2 diff -0.0311 (se 0.0148), 72% of total gain in the core; tail -0.1993 (se 0.2109).
- S2 (M000030): softsign and arctan are indistinguishable from tanh (CV diff -0.0000 / -0.0001; tail 0.9763 / 1.0010 vs 0.9991). tanh(a/2) and sign(a) worse. The effect is generic saturation; exact form not identifiable.
- S3/S4 (M000031, dead end): no seventh term survives CV; b*tanh(a) -0.0017 (sd 0.0023) and worse on tail; residual bins flat; resid sd 1.0024 is at B.2's noise floor (M000026).
- Decision unchanged: finalist stays cand_tanh/candidate.py (cand 0002b20e656a; dev E000006, selection E000007 from r1e1).
- This stage: 0 dev evals, 0 selection looks (candidate unchanged; a repeat look on the same candidate adds nothing). 1 full read (M000026).
## Next
- Selection buckets (0.67) cannot separate tanh from five-term; only the fresh-data gate can. Risk: held-out a beyond [-3.26, 2.73], where saturating forms differ and nothing in train decides.
- If a later round wants a hedge: softsign flattens slowest, tanh fastest; all equal on train.
