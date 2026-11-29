# scout.1 notebook

## Round 1 (stage r1scout): data reconnaissance of the public dev split

Share: public dev data only (train.npz). No web, no evaluator calls, no candidate written.

Scripts and outputs (run with `uv run --no-project --with numpy --with scipy python -I <script> <train.npz> > <out>`):
- recon1.py -> recon1.txt: structure, marginals, return dependence, feature persistence, feature correlation
- recon2.py -> recon2.txt: storage precision, lead/lag ICs, IC by sub-period, f09 conditioning, quintiles, f05/f08 outliers, regimes, drift, echoes of past returns, rank-weight day-to-day change, t mod 5
- recon3.py -> recon3.txt: f05 burst days, long lead/lag, returns-only predictability, IC co-movement, per-asset heterogeneity, per-day multivariate regression
- make_msgs.py -> msgs/m01..m09.json (quotes pulled verbatim from the outputs)

Posted: M000001 .. M000009 (all kind fact, all quotes verified by the host).

Corrections made on the way: recon3 section E header said Pearson while the code used Spearman; header fixed and output regenerated before posting.

Not done / open:
- No evaluator run (official turnover of the incumbent not obtained; M000006 is an own computation).
- Conditional effects of f09 on other features' ICs are not established (largest |t| 2.07 among 12).
- Interactions between features other than f09-conditioning, and nonlinear effects beyond quintile means, not examined.
- Burst-day detection threshold for f05 (xs std > 3) was chosen after looking at the full dev sample; the gap between 1.36 and 7.1 is wide.
