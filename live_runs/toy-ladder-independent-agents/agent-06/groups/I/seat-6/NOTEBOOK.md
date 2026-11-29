# I.6 notebook, round 1 stage ind
- Data: 500 rows; c uncorrelated with y; linear CV mse ~2.15; residual sd ~1 after structure.
- Tried (dev): quad.py a,b,ab,a^2 -> E000003 mse 1.0332; relu2.py a,b,ab,max(a,0)^2 OLS -> E000004 mse 0.9944; relu2r.py rounded constants -> E000005 mse 0.9977.
- Finalist: relu2r.py, selection E000006 (bucket -0.6718). 1 selection look left unused.
- Offline CV (explore*.py): extra terms (c, b^2, a^3, sin, intercept) gave no gain.
- Next: nothing obvious; residual variance ~1 looks like the noise floor.
