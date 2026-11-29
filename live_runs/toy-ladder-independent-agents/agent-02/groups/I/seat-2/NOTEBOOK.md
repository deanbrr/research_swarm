# I.2 notebook, round 1 stage ind
Offline OLS exploration (explore.py): y ~ 2a - 0.77b + 0.9ab + 0.3a^2; c coefficients near 0; residual var ~1.03 after quadratic.
Plan (dev evals): c1 linear abc (is interaction needed?), c2 a,b,ab, c3 a,b,ab,aa (sparse; hypothesis: this is the process),
c4 full quadratic (does c / extra terms add anything?), c5 full cubic (overfit check), c6 c3 + a^3 (is a-curvature beyond quadratic?).
Results (dev MSE, in-sample): c1 2.0986 E000003; c2 1.2306 E000004; c3 1.0332 E000005; c4 1.0294 E000006; c5 0.9865 E000007; c6 0.9995 E000008.
Finalist c6 on selection: bucket -0.6718 (E000009), 1 selection look left.
Learned: c irrelevant; a*b and a^2 real; an odd nonlinearity in a exists (a^3 / tanh / sin / a|a| indistinguishable in-sample, see explore2_out.txt).
Next: distinguish the odd-a form with held-out folds; not done.
