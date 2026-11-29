# I.5 notebook, round 1 stage ind
Offline OLS exploration (explore*.py): y ~ 2.04a - 0.78b + 0.90ab + 0.30a^2, residual var ~1.04; c irrelevant.
Extra odd term in a (tanh/sin/a^3) has t~4, 10-fold CV 1.059 -> ~1.02. Dev split == train (in-sample), so model choice uses my own CV.
Plan: eval c1 linear, c2 quad5, c3 +tanh, c4 +a^3, c5 +sin on dev; finalist = best by CV (c3) -> selection.
Dev evals: E000003 linear -2.0986; E000004 quad5 -1.0332; E000005 +tanh -0.9927; E000006 +a^3 -0.9995; E000007 +sin -0.9968.
Finalist c3_quad5_tanh.py -> selection E000008 (bucketed -0.6718). One selection look left unused.
Next: the odd nonlinearity in a is unidentified (tanh/sin/a^3); more data or a spline would settle it. Residual var ~1 looks like the noise floor.
