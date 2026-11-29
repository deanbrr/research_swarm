# I.1 notebook, round 1 stage ind
- Data: 500 rows, a,b,c ~ unit scale, var(y) 7.41. c uncorrelated with y.
- Dev evals (in-sample!): lin E000003 -2.0986; full quad E000004 -1.0294; sparse(1,a,b,aa,ab) E000005 -1.0332; +a^3 E000006 -0.9995; +tanh E000007 -0.9927.
- Offline CV (gen_out.txt, resid_out.txt, scan_out.txt): small odd nonlinearity in a (a^3, tanh, sin all give ~0.03 CV gain; shape not identified). Residual var ~1, kurtosis 3.2: looks like unit Gaussian noise floor.
- Finalist cand_sparse3.py, selection E000008 (1 of 2 looks used).
- Next: nothing obvious; residual is at apparent noise floor.
