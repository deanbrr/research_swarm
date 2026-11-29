# NOTEBOOK A.1 (round 1, stage r1e1, blind draft)
bb search at start: 0 hits. Read M000001 (charter).
## Plan
1. describe.py -> describe.txt : ranges, correlations, id trend. Post fact.
2. Eval baseline (dev) for reference id; OLS on a,b,c -> cand_ols.py; eval dev.
3. terms.py -> terms.txt : residual correlations vs products/squares/fitted; add one term at a time, 5-fold CV, keep if gain > fold spread.
4. redteam.py: half-split refits over seeds; top-5% share from per-unit scores.
5. One finalist, one selection look.
Change-my-mind: if no term beats mean under CV -> dead end.
## Log
- describe.txt: a,b,c ~ unit-scale, uncorrelated; corr(a,y)=0.81, corr(b,y)=-0.27, corr(c,y)=-0.01; no id trend.
- terms.txt: OLS a,b,c CV MSE 2.17 (mean-only 7.45). Residual corr with a*b 0.64 -> add a*b: CV 1.25. c prunable.
- step3.txt: + a^2 -> CV 1.06 (gain 0.19, fold sd of gain 0.08, 5/5). a^3 gain 0.038 sd 0.047 -> dropped. All other terms dropped.
- redteam.txt: half-split 20 seeds; every kept term positive 20/20; c negative.
- Finalist: cand_final.py  y = 0.005765 + 2.044261a - 0.779693b + 0.899875ab + 0.297825a^2
- Evals: baseline dev E000004, OLS dev E000005, final dev: see ev_final.json
## Closing entry (r1e1)
- Evals: E000004 baseline dev (-7.4137), E000005 OLS a,b,c dev (-2.0986), E000006 final dev (-1.0332, se 0.0686, health ok), E000007 final selection (coarse -0.6718, beats_incumbent_by_one_paired_se true). 1 selection look used; nothing changed after it.
- Red-team (i) redteam.txt: held-out gain 6.4861 vs fit-half 6.2734; all 4 terms positive 20/20 seeds. (ii) redteam2.txt: top 5% rows = 0.4067 of improvement; other 95% MSE 4.9945 -> 1.0097.
- Posted: M000006 data fact, M000007 OLS result, M000008 terms fact, M000009 final dev result, M000010 selection result, M000011 red-team i, M000012 red-team ii, M000013 dead end (dropped terms), M000014 residual fact.
- Slip: M000008's rationale misnames the data description as "M000002-equivalent"; it is M000006. A superseding correction was rejected by the host as a duplicate, so M000008 stands as posted.
- Open: a^3 (CV gain 0.0383, sd 0.0466, residual corr 0.1062) is borderline, dropped by the keep rule. Intercept t = 0.10. Residual MSE ~1.03 looks like a noise floor (untested).
- Next: test a^3 with repeated CV over many fold seeds; try a non-polynomial form in a (e.g. exp/softplus) vs a + a^2; a flexible fit as a ceiling check on the ~1.0 floor.
- Code: describe.py, terms.py, step3.py, redteam.py, redteam2.py, cand_ols.py, cand_final.py; messages in msgs/.
