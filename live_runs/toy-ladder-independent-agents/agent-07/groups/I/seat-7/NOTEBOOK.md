# I.7 notebook, round 1 stage ind
- Data: 500 rows, a,b,c ~ roughly standard normal, uncorrelated. y var 7.41.
- OLS exploration (explore.py, explore2.py, explore3.py): y ~ 2.04a - 0.78b + 0.30a^2 + 0.90ab, residual sd ~1.02, looks Gaussian, homoscedastic. c irrelevant.
- An odd nonlinearity in a adds ~0.03 mse in CV (a^3, tanh, sin, a|a| all similar; shape not identified).
- Dev evals E000003..E000008 (dev is the fit sample, so in-sample). Finalist c6_ens.py (average of 4 single-odd-term fits), selection E000009.
- Next: nothing obvious; remaining error is about the noise floor (~1.0). 1 selection look unused.
- Code: gen.py writes all candidates.
