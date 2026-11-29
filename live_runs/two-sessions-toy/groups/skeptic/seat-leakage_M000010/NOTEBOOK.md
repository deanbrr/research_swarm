# skeptic.leakage.M000010 (round 1, r1verify)
Target M000010 / candidate f8aa8c6814e4. Leakage lens.
- refit.py -> leakage_checks.txt: constants reproduce from OLS on public train (max diff 3.55e-07); invariance tests all 0.0.
- Evals: E000013 (snapshot copy, cached from E000006), E000014 (fit rows 0-249), E000015 (fit rows 250-499).
- oof.py -> oof.txt: cross-fit held-out -1.0829 (se 0.0717) vs in-sample -1.0332; optimism 0.0498 (se 0.0160).
- Not testable from here: overlap between public train rows and sealed selection rows.
- Verdict posted: verified.
