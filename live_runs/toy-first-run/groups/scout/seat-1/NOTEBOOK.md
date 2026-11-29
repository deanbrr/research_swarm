# scout.1 notebook

## Round 1 (stage r1scout): data reconnaissance on train.json

Scripts (run with `uv run <script> <path to train.json> > <output>`):
- recon.py -> recon.txt: structure, distributions, column dependence, file-order dependence, linear and quadratic OLS, leakage checks.
- recon2.py -> recon2.txt: reduced model 1,a,b,a^2,a*b, ablations, residual diagnostics, kNN leftover check, input support.
- recon3.py -> recon3.txt: a^3 / sin(a) / tanh(a) alternatives and split-half stability.
- mkmsgs.py builds msgs/m1..m8.json (asserts every quote is verbatim in its artifact).

Posted M000001..M000008 (all kind fact, all quotes verified by the host).

Notes:
- An early version of recon.py had a 5-fold CV mean-squared-error block. Removed before posting, because it estimates
  a score outside `swarm eval` (constitution rule 1). Nothing from it was posted.
- First post attempt failed on shell quoting (bash heredoc); nothing was written to the blackboard by that attempt.
- No evaluator runs, no selection looks, no web access used.

Not found: missing values, duplicates, outliers, order dependence, any signal in c, heteroscedasticity after the
a*b and a^2 terms. Not resolved: the form of the small extra curvature in a (a^3, sin, tanh fit equally).
