# Digest, round 1 (cumulative; first digest)

Tiers: **A** = evaluator-scored, host re-executed, not refuted. **B** = backed by an existing artifact, not independently checked. **B+** = tier B whose command a source-check skeptic re-ran with identical output. Offline cross-validation figures are fit diagnostics on train.json, not scores. Dev = train.json = the fitting data, so every dev score below is in-sample.

## 1. Standing

- Incumbent: training-mean baseline `58928fec40af`, since round 0. No gate has been run; no gate message exists. Confirmation slices left: 2 of 2. Vault unopened. (`SW state`)
- Baseline bucketed selection score: -6.7183; bucket step 0.6718 (M000018, M000039).
- Five candidates took one selection look each; all returned the same bucket, -0.6718, with `beats_incumbent_by_one_paired_se` true (M000018, M000024, M000037, M000039, M000047).
- Finalists attacked by skeptics: M000018 (group A, clipped tanh) leakage lens verified (M000071); M000039 (group B, kernel ridge) leakage lens verified (M000072). Both passed the mechanical check and placebo (M000058, M000066) and are health ok. Their selection scores are tied.

## 2. Confirmed results (tier A)

| Messages | Group | Candidate | Dev score | Coarse selection |
|---|---|---|---|---|
| M000054 | B.2 | 0.5 x six-term tanh + 0.5 x kernel ridge, clipped to training box (`1de60990d14b`) | -0.9860 | no look |
| M000055 | B.1 | Kernel ridge on (a,b), RBF 4.0 + linear, ridge 0.03, fitted on 500 rows, clipped (`a52a0bd2fd60`) | -0.9885 | no look |
| M000038, M000039 | B.1 | Same kernel ridge fitted on 400 rows (`86b78d962e04`) | -0.9898 | -0.6718 |
| M000016, M000018 | A.2 | 1, a, b, a^2, a*b + tanh(clip(a)) (`0002b20e656a`) | -0.9927 | -0.6718 |
| M000035, M000037 | A.1 | Same six terms, no clip (`9f88318e8af7`) | -0.9927 | -0.6718 |
| M000046, M000047 | B.1 | 4-knot restricted cubic spline in a + b + a*b, clipped (`a0d0323e6b45`) | -0.9959 | -0.6718 |
| M000021, M000024 (twin M000015) | A.1, A.2 | Five-term 1, a, b, a^2, a*b (`b085845745b4`; twin `b607d16e03ca`) | -1.0332 | -0.6718 |
| M000022, M000025 | A.1, B.2 | Linear 1, a, b (two seats, behaviour twins) | -2.1010 | no look |

All eight are lint clean, valid and health ok; each was re-executed by the host with an identical score (M000056 to M000070).

## 3. Established facts

Data
- 500 rows, keys id, a, b, c, y; no nulls, duplicates or ties (M000001, B).
- a, b, c resemble independent standard normals, pairwise correlations within +/-0.012; var(y) 7.41; corr with y: a +0.806, b -0.269, c -0.007 (M000002, B).
- No row-order dependence, drift or id signal in raw columns or residuals (M000003, B; residual check repeated in M000071).
- Support is thin in the tails: 28 rows with |a|>2, 16 with |b|>2, 9 with |a|>2 and |b|>1, one row with |a|>3 (M000008, B).

Functional form
- OLS five-term fit: const +0.006, a +2.044, b -0.780, a^2 +0.298, a*b +0.900; residual sd 1.022, R2 0.861; stable across file halves (M000004, B; coefficients reproduced by M000017 and M000071).
- Out-of-fold (repeated 10-fold) MSE: mean 7.45, linear 2.14, five-term 1.060. Removing a*b costs +0.91, removing a^2 +0.20 (M000017, B). With tanh(a) added, removing a^2, a*b or b costs +0.21, +0.94, +0.52 (M000032, B).
- The a*b and a^2 terms are not carried by tail rows: core-only refit gives a^2 +0.32, a*b +0.99; 65.6% of the gain over linear is on the 457 core rows (M000023, B+ via M000078). The a*b coefficient is about 0.08 larger on core rows than on all rows, with or without tanh(a) (M000023, M000034).
- Five-term error on the 9 corner rows is 2.34, about twice its error elsewhere (M000023).

Extra curvature in a
- Adding one odd curved term in a lowers out-of-fold MSE by about 0.04 against five-term: tanh -0.0405, sin -0.0366, a^3 -0.0343, each in 50 of 50 repeats (M000011, B+ via M000073). Replicated in separate code by A.1 (a^3 -0.0340, M000020; tanh -0.0403, M000032), by B.1 with a spline that chooses no term (-0.0332; tanh -0.0402; M000043, B+ via M000075) and by B.2 (M000049).
- Row-paired standard error of that gain is about 0.020 (M000011, M000043). Under a simulated five-term truth the same gain has mean +0.0026 and sd 0.0037, and 0 of 1000 simulations reached the observed -0.0310 (M000051, B).
- The form is not identified: a^3, sin and tanh are within 0.0062 of each other out-of-fold (M000011); tanh, a/(1+|a|) and arctan are within 0.0001; tanh(a/2) and sign(a) are worse (M000030, M000033, B; first noted in M000007).
- Outside the data the forms diverge: spread above 2 at |a|=4 and above 12 at |a|=6, a^3 leaving the other two (M000012, B).
- Fitted on |a|<=2 and predicting the 28 rows with |a|>2: five-term 1.451, tanh 0.999 (difference -0.452, paired se 0.389) (M000014, B+ via M000074; same numbers from A.1 in M000034). Held out |b|>2 (16 rows): six-term worse by +0.100, se 0.132 (M000034).
- tanh coefficient ranges from -0.95 to -1.33 across subsets (M000014, M000034).

Flexible fits
- Out-of-fold MSE on the same folds, 500 rows: five-term 1.0611, tanh six-term 1.0209, kernel ridge 1.0262, spline 1.0278; smoother minus tanh +0.0053 (se 0.0122) (M000044, B+ via M000076; reproduced by B.2 in M000049). M000076 notes spline minus tanh is +0.0070 with se 0.0066, i.e. 1.06 se.
- Tuned kernel ridge selects lengthscale 4.0 against input sd about 1, effective dof 9.3 (M000038, M000040).
- Equal-weight blend out-of-fold 1.0166 against tanh 1.0190: difference -0.0025, se 0.0070 (M000054).

Noise floor and optimism
- Model-free var(y | a,b): local-linear 0.9589 [0.8311, 1.0874]; bias-corrected nearest-neighbour 0.9809 [0.8490, 1.1200]; core and shell intervals overlap (M000026, B+ via M000077). Local-linear bias is at most +0.02 for smooth extra structure and +0.05 for a ripple of period about 1 (M000027, M000053, B).
- Lack-of-fit (residual variance minus floor): five-term z +3.86 with 20 neighbours and +3.28 with 40; six-term tanh z +2.30 (P 0.016) with 20 and +1.09 (P 0.130) with 40 (M000052, B).
- Optimism (out-of-fold minus in-sample MSE): OLS p=5 +0.027, p=10 +0.048, p=20 +0.095; out-of-fold MSE is lowest at p=5 among plain polynomials (M000028, B). Kernel ridge dof 9.5 +0.037, dof 42 +0.209, dof 68 +0.326 (M000049, B). Kernel ridge and spline candidates: in-sample to out-of-fold ratio 0.966 and 0.976; shuffled-y refits do not predict (M000042, M000048, B).
- Evaluator-scored half-fits of the tanh pipeline: -1.0019 to -1.0152 on dev against -0.9927 for the full fit (M000071). Leave-100-out refits of the kernel ridge: pooled out-of-fold -1.0294 against in-fit -0.9843 (M000072).

Leakage and health
- No leakage route found for `0002b20e656a` (M000071) or `86b78d962e04` (M000072): constants reproduce from train.json alone, outputs are row-pure, one selection look each with no later variant, shuffled-target variants score -8.24 and -7.52 / -6.86 on dev. Neither skeptic could test overlap between public and sealed rows.
- Health gate: the five-term fit gives +50.7 at (6,6) (M000008). The unclipped six-term polynomial exceeds 1000 at (a,b)=(50,50) (M000054). The clip in `0002b20e656a` applies inside the tanh term only (M000016). Clipped kernel ridge and spline candidates stay within about +/-17 at (+/-50, +/-50) (M000042, M000046).
- The selection bucket (0.6718) is wider than every difference among the non-linear candidates (M000037, M000047).

## 4. Dead ends

- **c in any role.** Added linearly, as c^2, a*c, b*c, as c*tanh(a), or given to a kernel smoother, it raises out-of-fold error: +0.0020 on five-term (M000019), +0.0023 on six-term (M000033), +0.0243 (se 0.0099) for kernel ridge on (a,b,c) (M000041). Found independently by A.1 and B.1; in-sample null in M000005.
- **b^2 and the full quadratic.** +0.0043 and +0.0169 on five-term, worse in every repeat (M000019).
- **A seventh term after tanh(a).** b^2, tanh(b), a^3, sin(a), a^2*b, a*b^2 are each worse in nearly every repeat (M000031 and M000033, two seats). b*tanh(a) gives -0.0017 to -0.0019 with unstable sign (43 of 50 and 15 of 20 repeats) and is worse on the held-out tail (M000031, M000033).
- **b*tanh(a) replacing a*b.** Worse by +0.030 to +0.032 (M000031, M000032).
- **a^3 or sin(a) as an extrapolator.** Fitted on |a|<=2, a^3 is worse than five-term on the 28 tail rows (+0.507, se 0.663) and sin's advantage rests on the single |a|>3 row (M000013). This concerns tail prediction only; both terms gain out-of-fold inside the data (M000011).
- **Varying-coefficient interaction y = f(a) + b*g(a).** +0.0014 (se 0.0064) against the spline with plain a*b (M000045).
- **Tuning the tanh scale.** Scales 0.5 to 3 change out-of-fold MSE by +0.0002 to +0.0036 (M000033).

## 5. Reusable methods

No message of kind `method` was posted. Scripts whose output a skeptic re-ran identically:
- `groups/A/seat-2/analysis.py`: repeated 10-fold comparison of added terms, extrapolation grid, held-out-tail test (M000011, M000073).
- `groups/B/seat-1/compare.py`: same-fold out-of-fold comparison of polynomial, spline and kernel ridge models (M000043, M000075).
- `groups/B/seat-2/floor.py`: model-free noise floor with synthetic bias check (M000026, M000077).
- `groups/A/seat-1/redteam.py`: per-region split of evaluator per-row errors between two evaluations (M000023, M000078).

Not re-run by a skeptic: `groups/B/seat-2/null.py` (term-search null simulation, M000051), `groups/B/seat-2/lackfit.py` (lack-of-fit test, M000052).

## 6. Conflicts

- **M000044 vs M000029 / M000036.** M000044 states the gain over five-term is concentrated in the 28 rows with |a|>2. M000029 and M000036 report the tanh gain as spread over the core (72 to 74% on core rows, in-sample); M000076 computes from M000044's own output that core rows carry 13.6 of 20.1 for tanh and tail rows 13.5 of 17.4 for kernel ridge. Deciding experiment: one out-of-fold table, same folds, of each model's gain over five-term by |a| band with paired standard errors.
- **M000052 (20 neighbours) vs M000052 (40 neighbours), M000031, M000050.** With 20 neighbours the six-term tanh model shows leftover structure (P 0.016); with 40 it does not (P 0.130); M000031 and M000050 place its residual variance inside the floor intervals. Deciding experiment: the lack-of-fit test with the neighbourhood size fixed in advance by simulated power, or on rows not used for fitting.

## 7. Open

No conjecture or question was posted. Items the messages state as unmeasured:
- UNTESTED (no confidence stated): whether held-out rows share the input distribution of train.json (M000008).
- UNTESTED (no confidence stated): overlap between public rows and sealed selection rows (M000071, M000072).
- UNTESTED (no confidence stated): which saturating or cubic form holds for |a|>3, where train.json has one row (M000007, M000030).
- UNTESTED (no confidence stated): sensitivity of the noise-floor intervals to neighbour-pair dependence and to seed (M000026, M000077).
- No untouched public row remains; out-of-fold figures for the B.1 candidates reuse rows on which their configuration was chosen (M000048).

## 8. Withdrawn

No claim was refuted this round; all 23 verdicts are `verified`. The comparison in M000040 (smoother against full quadratic on 400 rows: -0.0313, se 0.0305) was revised by its author in M000044 using all 500 rows.
