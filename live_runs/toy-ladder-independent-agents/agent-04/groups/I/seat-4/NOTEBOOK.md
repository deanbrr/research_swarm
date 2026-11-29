# I.4 notebook, round 1 stage ind
Plan: (1) linear, (2) quadratic with interactions, (3) probe residual structure in a, (4) pick simplest form by CV.
Findings (offline CV on public rows, see explore*.py, fit.py, fit.txt):
- y driven by a, b, a*b and curvature in a; c irrelevant; residual variance ~1.
- Curvature is one-sided: a,b,max(a,0)^2,a*b CV 1.0112 vs symmetric a^2 1.0534; a^3 / tanh add-ons 1.02 / 1.015.
Dev evals: lin E000003, quad E000004, a3 E000005, tanh E000006, p2 E000007, p2 rounded E000008.
Finalist c_p2.py, selection E000009 (1 of 2 looks used).
Next: nothing obvious left; fits are at the noise floor (~1.0). Unresolved: exact shape of a-nonlinearity (hinge-square vs tanh) not separable with 500 rows.
