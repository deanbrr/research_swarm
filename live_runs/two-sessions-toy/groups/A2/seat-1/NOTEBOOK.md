# NOTEBOOK seat A2.1, round 1 stage r1e1
Plan:
1. first_test.py -> first_test.txt: NN noise floor (1st/2nd/3rd neighbour, standardised a,b,c) vs 5-fold CV MSE of mean / linear OLS / quadratic OLS.
   Stop rule: floor not clearly below quadratic CV MSE -> dead_end, stop.
2. If gap: residual structure of quadratic fit; kNN / NW / tree by 5-fold CV; candidate; red team (half-splits x20+, LOO, top-5% share).

## Outcome (r1e1)
First test FAILED -> stop rule fired. Output: first_test.txt (script first_test.py).
- NN floor (a,b,c): 1.1720 (se 0.0732); (a,b) only: 1.0285 / 0.9997 / 1.0054 (se ~0.06-0.07).
- 5-fold CV MSE: mean 7.4724, linear 2.1490, quadratic 1.0813.
- Floor not below quadratic CV MSE. c looks irrelevant (dropping it lowers the floor); quadratic coefs dominated by a, b, a^2, a*b.
Posted: M000004 (fact, noise floor), M000005 (dead_end). Steps 2-5 NOT run. 0 dev evals, 0 selection looks, no candidate.
Next if anyone resumes: the test cannot see structure worth < ~0.1 MSE; a sharper check would be the residual-based floor
(NN differences of quadratic-OLS residuals in (a,b)), which removes the distance bias. Otherwise leave to group A (a, b, a^2, a*b formula).
