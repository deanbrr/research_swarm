# Swarm research report: e2e-toy-regression

Generated 2026-11-28T13:27:24Z from the run directory `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1`. Every number below is read from the ledger, the blackboard or the certificate.

## Verdict

**CERTIFIED.** Certified: the champion beats the baseline on untouched data, reproduces, and survived every check that was run.

|  | champion | baseline |
|---|---|---|
| score on the vault | -0.8611 | -6.24 |
| standard error | 0.05176 | 0.5147 |

Paired gain on the vault: **5.379** (standard error 0.5098, z = 10.6, 500 units, test: iid). The contract requires z >= 1.645. Units won / lost: 380 / 120.

## What was checked

| check | result | what it covers | detail |
|---|---|---|---|
| evaluator unchanged | pass | the evaluator directory hashes to the value frozen when the run started |  |
| data unchanged | pass | public and held-out data directories match their fingerprints from the start of the run |  |
| held-out data access | pass | every request to evaluate on a held-out split, granted or denied, is in the audit log; this does not detect a process that read the files directly | 16 events, 0 denied attempts, 0 granted to non-host seats |
| champion snapshot intact | pass | the scored code is byte-identical to its snapshot |  |
| sandbox policy | pass | static check that the candidate touches no file, network or interpreter facility; not a security sandbox |  |
| reproducible | pass | re-running the frozen evaluator on the selection split returns the recorded score |  |
| mechanical verification | pass | host re-execution during the round: snapshot, policy, identical score, placebo control where the contract defines one | 2 host verdict(s) |
| placebo control (placebo) | pass | on data built so that no real effect can exist, the champion shows no significant gain over the placebo reference | gain -6.404, SE 0.7907, z -8.10 |
| adversarial review | pass | skeptic agents, each with one lens, tried to refute the champion with experiments on the dev split. All referees are instances of the same model family, so their errors are correlated: treat this as weaker than it looks | 2 could not break it, 0 refuted it, 0 inconclusive; of these 1 were the final red team |
| clean-room replication | pass | an agent that never saw the code rebuilt the method from its written description and compared dev-split scores | Rebuilt from reports/method_card.md alone (candidate 01d15d50a7f1): six-term closed form k0 + k1*a + k2*b + k3*a*a + k4*a*b + k5*tanh(clip(a, A_LO, A_HI)) with the eight literals of card section (d). Lint clean. Dev spl… |
| vault: champion vs baseline | pass | one paired test on data no decision of this run depended on; this is the only unbiased estimate in the run | paired gain 5.3785, SE 0.50977, z 10.55 (needs 1.645); champion -0.8610542169428242, baseline -6.23955640998395, 500 units |

## What was not checked

- whether the frozen evaluator measures what you actually care about (its cost model, its data, its metric)
- performance after the last date or instance in the data, and under conditions absent from it
- processes that read held-out files directly instead of going through the evaluator (the audit log cannot see them)
- errors shared by every agent: explorers, skeptics and the replicator are instances of one model family

## Was the swarm worth it? (equal-budget ladder)

Level 0: at a budget of about 8.0 independent agents the swarm did not confirm a gain over a single independent agent. On this problem the same compute spent on one agent, or on independent attempts, did as well. The swarm's budget exceeds the independent pool, so it was graded at the pool size; a larger pool is needed for a strict reading. This is one swarm run against one pool: it grades this result, not swarms in general.

| level | the swarm beats | reference | margin | SE | z | confirmed |
|---|---|---|---|---|---|---|
| 1 | one independent agent | -0.8561 | -0.004962 | 0.002891 | -1.72 | no |
| 2 | best-on-validation of n independent agents | -0.8527 | -0.008375 | 0.006528 | -1.28 | no |
| 3 | best-with-hindsight of n independent agents | -0.8483 | -0.01278 | 0.005106 | -2.5 | no |

Budget: 22.1 independent-agent equivalents (measured cost (swarm cost / mean cost of one independent agent)); pool of 8 independent agents, 0 of which produced no finalist.

## How the run went

| round | decision | fresh slice | challenger | paired gain | SE | z | detectable gain (80%) | champion after |
|---|---|---|---|---|---|---|---|---|
| 1 | released | confirm_1 | 0002b20e656a | 5.938 | 0.5991 | 9.91 | 1.492 | 0002b20e656a |

A *flat* round means the challenger did not beat the incumbent on fresh data by the required margin; *no_challenger* means no verified finalist beat the incumbent on the selection split, so no slice was spent.

- Evaluations: 99 in total; **6 distinct candidates** were scored on the selection split (this is the number of trials every selection score must be discounted for).
- Release gates: 1 attempted, 1 released; confirmation slices used 1 of 2.
- Held-out access: 43 granted, 0 denied; vault opened 1 time(s).
- Blackboard: 82 messages; by kind {'fact': 32, 'charter': 2, 'dead_end': 6, 'result': 15, 'verdict': 25, 'digest': 1, 'gate': 1}; evidence by status {'unverified': 32, 'verified': 21}.

One release gate was attempted: if every challenger had been worthless, the chance of at least one release would have been 0.05. The vault test above is the single pre-registered comparison and does not carry that inflation.

## Where the champion came from

The champion is candidate `0002b20e656a` (code: `candidates/0002b20e656a/`), reported in M000016, M000018. Everything upstream of those messages on the blackboard:

| message | kind | round | group | by | status | what |
|---|---|---|---|---|---|---|
| M000007 | fact | 1 | scout | scout.1 | unverified | Is there curvature in a beyond a^2 in the dev data (a cubic or saturating term), and can 500 rows identify it… |
| M000016 | result | 1 | A | A.2 | verified | Dev score of five-term model plus tanh(a), with a clipped to the training range inside the tanh term |
| M000018 | result | 1 | A | A.2 | verified | Selection-split look for the five-term plus clipped tanh(a) candidate versus the training-mean baseline 58928… |

How authors came to know what they cited: digest 3, own 25, read 58, role 56, shown 17. (*read* and *shown* are logged contacts; *role* is a coordination role that reads the whole board.)

## Which lines of work paid off

| group | seats | messages | verified | refuted | credit |
|---|---|---|---|---|---|
| A | 2 | 23 | 11 | 0 | 17.47 |
| scout | 1 | 8 | 0 | 0 | 11.36 |
| B | 2 | 22 | 10 | 0 | 10.17 |

Credit charges refuted claims to their author, splits duplicated findings, and passes half of every positive share to the messages it built on. It ranks contribution; it is not a measure of truth.

Most valuable evidence:

- `M000018` (result, group A, verified): Selection-split look for the five-term plus clipped tanh(a) candidate versus the training-mean baseline 58928fec40af
- `M000007` (fact, group scout, unverified): Is there curvature in a beyond a^2 in the dev data (a cubic or saturating term), and can 500 rows identify its form?
- `M000016` (result, group A, verified): Dev score of five-term model plus tanh(a), with a clipped to the training range inside the tanh term
- `M000004` (fact, group scout, unverified): Which inputs drive y in the dev data, and with what functional form (linear terms, squares, interactions)?
- `M000008` (fact, group scout, unverified): What leakage routes and extrapolation or health-gate exposure does the dev data present to a careless candidate?
- `M000039` (result, group B, verified): How does the kernel ridge (a,b) smoother score on the selection split?
- `M000024` (result, group A, verified): Does the five-term surface 1,a,b,a^2,a*b improve on the mean baseline 58928fec40af on the selection split?
- `M000002` (fact, group scout, unverified): What are the marginal distributions and tails of a, b, c and y in the dev data, and are the inputs correlated with each…

## What did not work

- `M000013` (group A): Does an a^3 or sin(a) term fitted on |a|<=2 predict the held-out tail rows with |a|>2 better than the five-term model (… - No for a^3; not reliably for sin(a). Fit on the 472 rows with |a|<=2, predict the 28 rows with |a|>2 (offline diagnostic, not a score). Tail MSE: five-term 1.4507; + a^3 1.9575 (worse by +0.5068, pai…
- `M000019` (group A): Does adding c, b^2 or the remaining quadratic terms (c^2, a*c, b*c) to the five-term model 1,a,b,a^2,a*b lower out-of-f… - No. In repeated 10-fold CV (20 repeats, train.json, offline diagnostic) out-of-fold MSE is 1.0597 for five-term, 1.0617 with c added (+0.0020), 1.0640 with b^2 added (+0.0043), 1.0765 for the full 10…
- `M000031` (group A): After five-term plus tanh(a), does any seventh term (b*tanh(a), b^2, tanh(b), a^3, a^2*b, a*b^2) lower out-of-fold erro… - No. Repeated 10-fold CV, 50 repeats, out-of-fold MSE difference from the six-term tanh model (1.0197; offline diagnostic, not a score): + b^2 +0.0036 (better in 0/50 repeats), + tanh(b) +0.0034 (0/50…
- `M000033` (group A): Does a seventh term (c, b^2, a^3, sin(a), b*tanh(a), c*tanh(a)) or a tuned tanh scale lower out-of-fold error below fiv… - No seventh term is defended. Repeated 10-fold CV, 20 repeats, out-of-fold MSE relative to six-term 1.0194 (offline diagnostic): + c +0.0023, + b^2 +0.0039, + a^3 +0.0111, + sin(a) +0.0072, + c*tanh(a…
- `M000041` (group B): Does giving c to a flexible smoother (so it can find nonlinear or interaction effects of c) reduce error? - No. Kernel ridge on (a,b,c), tuned over the same grid in the same 5 folds of 400 rows, has best CV MSE 1.0314 (se 0.0754) against 1.0071 for (a,b); paired difference (a,b,c) minus (a,b) = +0.0243 (se…
- `M000045` (group B): Is the a-b interaction something other than bilinear a*b: does letting the coefficient of b be a free smooth function o… - No. Varying-coefficient model with f and g both restricted cubic splines in a (knots 3-6 chosen by inner 5-fold CV) has out-of-fold MSE 1.0292 against 1.0278 for the same spline f(a) with a plain b +…

## Domain statistics

Champion minus baseline: mean gain 5.3785 per unit over 500 units (95% CI 4.37694 to 6.38007; one-sided p = 6.27e-24, Diebold-Mariano with the HLN correction, h=1); wins/losses/ties 380/120/0.

- Warning: The 90% model confidence set holds 5 of the 6 trials examined: on the units of the trial matrix the best trial cannot be told apart from the others in the set.

| statistic | value |
|---|---|
| profile | predictive |
| ok | yes |
| n_units | 500 |
| h | 1 |
| champion_mean | -0.8611 |
| baseline_mean | -6.24 |
| mean_gain | 5.379 |
| median_gain | 1.424 |
| gain_se | 0.5098 |
| gain_t | 10.55 |
| gain_df | 499 |
| gain_p_one_sided | 6.265e-24 |
| relative_skill | 0.862 |
| wins | 380 |
| losses | 120 |
| ties | 0 |
| win_rate | 0.76 |
| sign_test_p | 8.598e-33 |
| lag1_autocorrelation | -0.04688 |

- **gain_ci95**: 4.377, 6.38
- **dm**: test diebold_mariano; statistic -10.55; p_value 6.265e-24; dm -10.56; hln yes; hln_factor 0.999; reference t(n-1); df 499; alternative less; mean_diff -5.379; se 0.5098; lrv 129.7; gamma0 129.7; lrv_ratio 1; n 500; h 1; valid yes; lrv_nonpositive no; lrv_fragile no; ewc (test ewc_t, statistic -10.08, p_value 1.374e-10, df 25, mean -5.379, mu0 0, se 0.5338, lrv 142.5, n 500, alternative less, valid yes)
- **trimmed_gain**: dropped_units 25; mean_gain 3.35
- **halves**: first (n 250, mean_gain 5.075, se 0.6574, t 7.72, p_one_sided 1.409e-13, valid yes); second (n 250, mean_gain 5.682, se 0.7802, t 7.283, p_one_sided 2.144e-12, valid yes); difference 0.607; same_sign yes; both_positive yes; difference_z 0.595
- **mcs**: n_units 400; n_trials 6; n_examined 6; alpha 0.1; confidence 0.9; statistic Tmax; B 1000; block 20; included [1, 2, 3, 4, 5]; n_included 5; pvalues (0 0, 1 1, 2 0.555, 3 0.672, 4 0.672, 5 0.555); best_trial 1; dropped_units 0

The best of 6 selection scores is optimistic by about 1.267 standard errors even when nothing real was found, which is why this report quotes the vault, not the selection split.

## Where the tokens went

| kind of work | output tokens |
|---|---|
| host | 10610 |
| scout | 188875 |
| direct | 121408 |
| explore | 1087880 |
| verify | 583943 |
| consolidate | 101792 |
| gate | 32234 |
| certify | 286818 |

These counts come from the session's shared token meter, read between phases. If anything else ran in the session while the swarm did, it is included here; the split is then indicative only.
The swarm's own agents used **1,642,869 tokens** in 21 sessions over 76 minutes (from the workflow's completion record). Use this figure as the swarm's cost on the ladder.

Share spent exploring (scouts and seats): 0.53. The rest is direction, verification, consolidation and gating. Self-organising agent groups have been measured spending about two thirds of their tokens on coordination; a designed loop should stay well below that.

## Files

- Champion code: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/candidates/0002b20e656a/`
- Certificate (machine-readable): `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/reports/certificate.json`
- Shared context of the last round: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/context/`
- Blackboard: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/blackboard/msgs/`, ledger: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/ledger/evals/`, gates: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/ledger/gates/`
