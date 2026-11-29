# I.3 notebook, round 1 stage ind
- Data: 500 rows; y driven by a and b; c shows no effect (CV).
- Offline scripts: explore.py, explore2.py, explore3.py (OLS + 10-fold CV).
- Dev evals: linear E000003 2.0986; full quad E000004 1.0294; sparse (a,b,a^2,ab) E000005 1.0332; +a^3 E000006 0.9995; +tanh(a) E000007 0.9927.
- Finalist c5_sparse_tanh.py, selection E000008 (bucketed -0.6718). One selection look used.
- Caveat: dev is in-sample; tanh vs a^3 vs sin not separable; residual sd ~1 looks like the noise floor.
- Next: nothing obvious; check whether the a-nonlinearity is real with more data.
