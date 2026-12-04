# Notes: livestock genetic evaluation

## Methods

### Recorded liability, normal-integral probability
- **Source:** Gianola & Foulley 1983, "Sire evaluation for ordered categorical data with a threshold model", Genet. Sel. Evol. 15:201, https://doi.org/10.1186/1297-9686-15-2-201 (full text).
- **Quote:** "It is assumed that the response process is related to an underlying continuous variable"
- **What it does, and the evidence that it works where it comes from:** A yes/no trait is a normal liability falling below a threshold: P=Φ((t−μ)/σ). Heritability on the yes/no scale is z²/(p(1−p)) times that of the liability (z: normal ordinate at the threshold; Daetwyler, below): 0.58 at 30% incidence. Simulation at ≈27% incidence, 1,000 records, 50,000 predictors, h²=0.25 (Kizilkaya et al. 2014, https://doi.org/10.1186/1297-9686-46-37): accuracy 0.28 from the continuous record, 0.15 from yes/no; 2.25 times the records sufficed to catch up. True-on-predicted slopes across h² 0.10–0.50: 0.57–1.01 continuous, 0.28–0.81 yes/no.
- **Mapping:** liability = log `multiple`; `loss` ⇔ liability < 0 (threshold known). Predict μ_i linearly (next method), then P_i=Φ((0−μ_i)/s_i). At ~30% losses, 570 `loss` records are worth about 330 `multiple` records. `add_ons`, unknown at decision time, cannot enter.
- **What must hold for it to carry over, and how to check that on the public table.** (a) Near-normal shape at the threshold: Φ(−mean/SD) of log `multiple` reproduces the loss rate, overall and within fitted-probability classes (chi-square, over 5 cases per cell; Foulley et al. 1983, https://doi.org/10.1186/1297-9686-15-3-401); a spike at zero or a heavy upper tail breaks it. (b) Cues move level, not spread: a cue's `loss` coefficient is about −0.35 times its liability coefficient (in SD units); regress squared residuals on cues.
- **How it would enter a candidate:** As the default forecast. If (a) fails, use rank-based normal scores with the threshold at the loss quantile (my adaptation); if (b) fails, predict `loss` linearly with shrinkage: equal to the threshold model at 25% incidence in sire simulations (Meijering & Gianola 1985, https://doi.org/10.1186/1297-9686-17-1-115), worse in Kizilkaya's (0.09 against 0.15).

### Mixed model equations: random proposer and cohort
- **Source:** Visscher & Goddard 1993, "Fixed and random contemporary groups", J. Dairy Sci. 76(5), https://doi.org/10.3168/jds.S0022-0302(93)77475-5 (full text).
- **Quote:** "For N > 24, accuracies scarcely changed for the range of parameters used."
- **What it does, and the evidence that it works where it comes from:** One linear system: each random effect gets λ=σ²e/σ²effect on its diagonal, shrinking a class mean by n/(n+λ). Random instead of fixed groups raised accuracy from 0.75 to 0.81–0.85 at group size 2. For many predictors kept without selection, accuracy r=√(kh²/(kh²+1)), k = records per independent predictor, h² = variance share explained (Daetwyler et al. 2008, https://doi.org/10.1371/journal.pone.0003395). Variance ratios are carried in from larger data: 19 for sires with 28 records (Gianola & Foulley); 1,000 yes/no records estimated a true h² of 0.10 as 0.56 (Kizilkaya).
- **Mapping:** `sponsor` = sire; decision `year` = contemporary group (~38 cases, above 24); cues = predictors with prior means from the twelve notes (liability coefficient −ln(odds ratio)/1.81, in s units), weighted by sample size; `sponsor_prior_quartile`, missing as a class, = group mean for sponsors without resolved deals. Sponsor weight n/(n+λ): 0.36 at n=5, 0.69 at n=20 for λ=9. A current case's cohort effect is unknown: s_i²=σ²e+σ²c+σ²s(new sponsor only)+estimation variance (inverse coefficient matrix); z-scores shrink by √(1−ρ), ρ=σ²c/(σ²c+σ²e): 0.95 at ρ=0.1, 0.89 at 0.2. Cue shrinkage ≈ r²: 0.1 at 30 resolved cases, 0.5 at 300 (30 predictors, h²=0.1), where `multiple` gives r 17% above `loss`; pending cases add nothing.
- **What must hold for it to carry over, and how to check that on the public table.** No association between sponsors and cohort effects (best sires in worst groups: accuracy −0.45 at group size 2): compare sponsor means with the means of their active years. Fix the ratios once on the 570 resolved cases; 15 cohorts pin σ²c only within about ±40%.
- **How it would enter a candidate:** Ratios and prior means fixed in `fit`; each quarter the system is solved on resolved history; the cohort variance stays in every predictive variance.

### LR forward validation
- **Source:** Legarra & Reverter 2018, "Semi-parametric estimates of population accuracy and bias of predictions of breeding values and future phenotypes using the LR method", Genet. Sel. Evol. 50:53, https://doi.org/10.1186/s12711-018-0426-6 (full text).
- **Quote:** "Thus, regression of EBV from whole on partial data informs about over/underdispersion"
- **What it does, and the evidence that it works where it comes from:** For focal individuals compare predictions from partial and whole data: bias=mean(partial)−mean(whole), expected 0; dispersion b=cov(whole,partial)/var(partial), expected 1 (below 1: overconfident); corr(partial,whole) = ratio of accuracies. Later records regressed on partial predictions also have expected slope 1. In 2,111 cattle, random halves withheld 1,000 times: b averaged 0.93–0.98, SD 0.08–0.10.
- **Mapping:** partial = μ_i issued at decision; whole = μ_i recomputed once later outcomes are in; focal set = cases of the replayed years. Outcome form: realised log `multiple` (or `loss`) regressed on the forecast, i.e. the dev calibration line.
- **What must hold for it to carry over, and how to check that on the public table.** A nearly correct model; focal sets of several hundred (smaller or related sets give b<1 even when correct). Replayed walk-forward on years 5–14, 374 cases put the SD of b near 0.15 or worse (scaled from the cattle figure): only b<0.7 is a clear signal. Judge across years; a year is one cluster.
- **How it would enter a candidate:** Design-time test for the variance ratios: if b<1, re-estimate towards more shrinkage (not by a constant: authors' advice). Too noisy for a per-quarter controller.

## Known failures and cautions
- LR understates trouble: h² set 50% too high gave true slope 0.83, LR 0.93; a trend absorbed by shrunken random groups gave true bias +0.40 SD, LR −0.12 (Macedo et al. 2020, https://doi.org/10.3168/jds.2019-16603). Also regress outcomes on forecasts.
- The accuracy formula is an upper bound for independent predictors; effects may not transfer across populations (Daetwyler): discount notes from other segments, tiny samples, unadjusted comparisons.
- BLUP is unbiased under selection only if the data selection used are in the model (Visscher & Goddard): give cues that are `NaN` when unreported a missing class.

## Looked for and not found
- Full texts of Robinson 1991 and Meuwissen et al. 2001 (fetch failed; abstract only for the latter); Mrode's textbook.
- Real data comparing a recorded liability with its dichotomy (simulations only); sources read in full on external estimates as priors, a second co-recorded trait, variance estimation with 12–15 groups.
