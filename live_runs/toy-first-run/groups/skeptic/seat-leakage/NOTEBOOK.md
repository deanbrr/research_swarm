# skeptic.leakage notebook

## Round 1, stage r1verify: target M000039 (cand 86b78d962e04, kernel ridge on a,b)
- build.py -> diag.txt: embedded constants reproduce exactly from the stated fit on 400 public rows; predict is row-wise pure; c, id, y ignored; no duplicate inputs in train.
- Dev evals: E000043 (original, cached from E000012), E000049-E000053 (five leave-100-out refits), E000054-E000055 (shuffled-y placebo refits).
- summ.py -> summ.txt: per-unit scores partitioned into fitted / never-fitted rows. Optimism about 0.045 MSE; placebo scores -7.5 / -6.9.
- Not checked (no access, by rule): overlap between public rows and sealed selection rows.
- Verdict posted: verified (leakage lens).

## Final red team, stage redteam: target M000018 (champion 0002b20e656a)
- Not repeated: everything in M000071 (invariance, constants, target shuffle, half-fits).
- rt_build.py -> rt_build.txt: pyc constants equal source; nested form selection (9-option menu, inner 10-fold CV on fitting rows) picks tanh(a) in 4 of 5 folds, tanh(2a) in 1.
- Dev evals E000060-E000074 (nest / fixed tanh / five-term, 5 folds each). rt_summ.py -> rt_summ.txt: held-out means -1.0312 / -1.0284 / -1.0592 vs champion in-sample -0.9927.
- Ledger order (rt_ledger_head.txt): E000006 dev then E000007 selection; all selection looks returned the same bucket.
- Not checked (sealed): overlap of train rows with selection / confirm / vault.
- Verdict: verified (lens redteam-leakage); see rt_verdict.json.
