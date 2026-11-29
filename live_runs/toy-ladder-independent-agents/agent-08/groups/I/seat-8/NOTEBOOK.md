# I.8 notebook, round 1 stage ind
- Data: 500 rows, a,b,c ~ uncorrelated unit-scale. Offline scripts: explore.py, explore2.py, explore3.py.
- Structure found: y ~ 2a - 0.8b + 0.3a^2 + 0.9ab + noise (resid sd ~1). c contributes nothing; kNN on residuals finds nothing.
- An extra odd term in a helps (repeated 10-fold CV, my offline estimate, not an evaluator score); a^3, sin(a), tanh(a) indistinguishable.
- Dev evals E000003..E000008 (dev = training rows, so in-sample). Finalist c5_tanh.py, selection E000009. 1 selection look unused.
- Next: nothing obvious left; remaining error looks like irreducible noise.
