# Swarm research report: finance-signal

Generated 2026-12-01T08:17:22Z from the run directory `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1`. Every number below is read from the ledger, the blackboard or the certificate.

## Verdict

No certificate has been produced for this run yet (`swarm certify`). Nothing below is a verified result.

## Was the swarm worth it?

Not measured. Without an independent arm at the same budget, this run shows what the swarm found, not that a swarm was needed to find it. Run the equal-budget ladder to know.

## How the run went

| round | decision | fresh slice | challenger | paired gain | SE | z | detectable gain (80%) | champion after |
|---|---|---|---|---|---|---|---|---|
| 1 | released | confirm_1 | 67efb38bd4ae | 3.715 | 0.7441 | 4.99 | 1.91 | 67efb38bd4ae |

A *flat* round means the challenger did not beat the incumbent on fresh data by the required margin; *no_challenger* means no verified finalist that had not already been tested beat the incumbent on the selection split, so no slice was spent. A candidate gets one confirmation attempt.

- Evaluations: 170 in total; **8 distinct candidates** were scored on the selection split (this is the number of trials every selection score must be discounted for).
- Release gates: 1 attempted, 1 released; confirmation slices used 1 of 3.
- Audit log (host commands and requests to evaluate held-out data): 20 granted, 0 refused; vault opened 0 time(s).
- Blackboard: 139 messages; by kind {'fact': 30, 'conjecture': 7, 'charter': 2, 'result': 52, 'dead_end': 7, 'method': 6, 'question': 5, 'verdict': 28, 'digest': 1, 'gate': 1}; evidence by status {'unverified': 68, 'verified': 26, 'open': 12, 'superseded': 1}.

## How different the lines were

| round | first drafts: seats | how alike | distinct lines | end of round: seats | how alike | distinct lines |
|---|---|---|---|---|---|---|
| 1 | 4 | -0.02 to 0.90 (mean 0.18) | 3: A.1 A.2; B.1; B.2 | 4 | 0.04 to 0.83 (mean 0.26) | 3: B.1 B.2; A.1; A.2 |

A round keeps the best of its lines, which helps only if the lines differ. Each seat is represented by the candidate it last brought to the selection split (its best on the dev split if it brought none). *Alike* is how closely two such candidates move together, unit by unit on the dev split, once what each shares with the incumbent has been regressed out; seats joined by pairs at 0.8 or more are counted as one line. First drafts are the blind stage, in which the host withholds the other seats' messages of the round. This describes behaviour on open data: it does not say which line is right, and 0.8 is a convention, not a test.

- Round 1, first drafts: 4 seats; with what each shares with the incumbent taken out, their candidates are -0.02 to 0.90 alike unit by unit (mean 0.18). Counting pairs at 0.8 or more as one line, that is 3 distinct lines: A.1 A.2; B.1; B.2. The closest two lines are 0.17 alike.
- Round 1, end of round: 4 seats; with what each shares with the incumbent taken out, their candidates are 0.04 to 0.83 alike unit by unit (mean 0.26). Counting pairs at 0.8 or more as one line, that is 3 distinct lines: B.1 B.2; A.1; A.2. The closest two lines are 0.31 alike.

## Where the champion came from

The champion is candidate `67efb38bd4ae` (code: `candidates/67efb38bd4ae/`), reported in M000074, M000091. Everything upstream of those messages on the blackboard:

| message | kind | round | group | by | status | what |
|---|---|---|---|---|---|---|
| M000001 | fact | 1 | scout | scout.1 | unverified | What is in the public dev file train.npz: shape, coverage, missing or non-finite values, duplicates, stale va… |
| M000002 | fact | 1 | scout | scout.1 | unverified | How are the daily returns (the labels) distributed in the dev split, and how do they depend on each other acr… |
| M000003 | fact | 1 | scout | scout.1 | verified | How persistent is each of the 12 features over time, and how much does the cross-sectional ordering of each f… |
| M000004 | fact | 1 | scout | scout.1 | verified | Which of the 12 features rank the next-day return across assets in the dev split, how strongly, for how many… |
| M000005 | fact | 1 | scout | scout.1 | verified | Why does f05 have extreme tails (range +/-36, excess kurtosis 35), when do its large values occur, can they b… |
| M000006 | fact | 1 | scout | scout.1 | verified | Do any features relate to the next-day return only in combination (an interaction), although each alone shows… |
| M000007 | fact | 1 | scout | scout.1 | verified | Are the relations between the features and the next-day return stable across the dev period, and is there a r… |
| M000008 | fact | 1 | scout | scout.1 | verified | In what ways could a careless candidate leak information or fool itself on the dev split (alignment of featur… |
| M000010 | conjecture | 1 | global | synthesist | open | Should the daily book be scaled to gross 1 at all? Would forecast-proportional weights at one fixed scale (or… |
| M000011 | conjecture | 1 | global | synthesist | open | Is the cost-optimal trading rule here a per-asset no-trade band (the solution of the proportional-cost contro… |
| M000020 | result | 1 | B | B.1 | verified | What does an f01-free book score on dev: a 2-day EMA of f03 as the slow carrier plus f05 on its burst days, r… |
| M000021 | result | 1 | B | B.1 | verified | First test of M000010 on an f01-free forecast (2-day EMA of f03 plus f05 on burst days): does one fixed scale… |
| M000023 | fact | 1 | B | B.2 | unverified | What does the scalar trading-control solver behind M000011 predict at the regime of the f07*f10 forecast (cos… |
| M000024 | result | 1 | B | B.2 | verified | First test of M000011 on an f01-free forecast (f07*f10 slow target plus f05 burst days): does one per-asset n… |
| M000025 | result | 1 | B | B.1 | verified | Red team of the M000010 first test: is the gain of the fixed-scale book over daily gross 1 anything more than… |
| M000026 | dead_end | 1 | B | B.1 | unverified | Does gross proportional to the day's forecast (one fixed K, as M000010 proposes) add anything over a constant… |
| M000030 | result | 1 | B | B.1 | unverified | Follow-up of the M000010 first test: over ordinary-day gross 0.6 to 0.9, is the optimum of the fixed-scale bo… |
| M000033 | result | 1 | B | B.1 | unverified | Red team of M000010 (size): does the dev Sharpe of the fixed-scale book keep rising as the ordinary book shri… |
| M000034 | result | 1 | B | B.1 | unverified | Red team of M000010 (accounting): does a book scaled to a constant gross of 0.7 on every day reproduce the Sh… |
| M000042 | fact | 1 | B | B.1 | unverified | In the f01-free book (2-day EMA of f03 plus f05 on burst days), how much of the dev net return comes from the… |
| M000043 | result | 1 | B | B.1 | verified | Does group B's f01-free book with fixed-scale sizing (2-day EMA of f03, f05 on burst days, ordinary-day gross… |
| M000046 | result | 1 | B | B.2 | unverified | Red-team of the band-against-EMA first test (M000011, f01-free forecast): is the band's dev lead explained by… |
| M000047 | result | 1 | B | B.2 | unverified | Does a no-trade band on the slow leg alone (the f07*f10 product), with the f05 burst day kept as a separate o… |
| M000051 | dead_end | 1 | B | B.2 | unverified | Does putting the f05 burst day inside the one no-trade band, instead of a separate one-day burst leg, add to… |
| M000053 | result | 1 | B | B.2 | unverified | How much of a per-asset no-trade band's turnover is created by the evaluator subtracting the mean of the weig… |
| M000059 | fact | 1 | B | B.2 | unverified | In an f01-free gross-1 book (f07*f10 carrier plus a one-day f05 burst leg), how much of the dev net return an… |
| M000060 | result | 1 | B | B.2 | verified | Selection-split look of an f01-free one-band book: f07*f10 slow target plus f05 burst days under a per-asset… |
| M000073 | result | 1 | B | B.1 | verified | What does group B's merged f01-free control book score on dev: a 2-day EMA of f03 plus a 2.75-day EMA of f07*… |
| M000074 | result | 1 | B | B.1 | verified | Does the sizing gain of M000010 shrink on a stronger carrier, as its formula says? Two-level book (ordinary d… |
| M000075 | result | 1 | B | B.1 | unverified | First test of M000010 repeated on group B's merged carrier (f03 with f07*f10, f05 burst days): does the fixed… |
| M000077 | result | 1 | B | B.1 | unverified | On group B's merged carrier (f03 with f07*f10, f05 burst days), where is the best ordinary-day gross of the t… |
| M000089 | fact | 1 | B | B.1 | unverified | How much does the dev sizing gain of group B's two-level book (ordinary days at gross 0.7, f05 burst days at… |
| M000091 | result | 1 | B | B.1 | verified | Does group B's merged f01-free book with two-level sizing (2-day EMA of f03 plus 2.75-day EMA of f07*f10, f05… |

How authors came to know what they cited: own 281, read 158, role 65, shown 74, unseen 1. (*read* and *shown* are logged contacts; *role* is a coordination role that reads the whole board.)

Citations by a seat or reviewer with no recorded contact (1): M000020 cites M000008. These are allowed but mean the lineage is not fully logged.

## Which lines of work paid off

| group | seats | messages | verified | refuted | credit |
|---|---|---|---|---|---|
| B | 2 | 47 | 9 | 0 | 19.46 |
| A | 2 | 49 | 11 | 0 | 15.93 |
| scout | 1 | 9 | 6 | 0 | 13.94 |
| global | 1 | 2 | 0 | 0 | 3.771 |

Credit charges refuted claims to their author, splits duplicated findings, and passes half of every positive share to the messages it built on. It ranks contribution; it is not a measure of truth.

Most valuable evidence:

- `M000004` (fact, group scout, verified): Which of the 12 features rank the next-day return across assets in the dev split, how strongly, for how many days ahead…
- `M000074` (result, group B, verified): Does the sizing gain of M000010 shrink on a stronger carrier, as its formula says? Two-level book (ordinary days at gro…
- `M000091` (result, group B, verified): Does group B's merged f01-free book with two-level sizing (2-day EMA of f03 plus 2.75-day EMA of f07*f10, f05 on burst…
- `M000014` (result, group A, verified): What does the unchanged incumbent (rank of today's f03, gross 1, rebuilt daily; candidate ed42f8a4f1e8) score on the de…
- `M000003` (fact, group scout, verified): How persistent is each of the 12 features over time, and how much does the cross-sectional ordering of each feature cha…
- `M000005` (fact, group scout, verified): Why does f05 have extreme tails (range +/-36, excess kurtosis 35), when do its large values occur, can they be anticipa…
- `M000010` (conjecture, group global, open): Should the daily book be scaled to gross 1 at all? Would forecast-proportional weights at one fixed scale (ordinary-day…
- `M000073` (result, group B, verified): What does group B's merged f01-free control book score on dev: a 2-day EMA of f03 plus a 2.75-day EMA of f07*f10 as the…

## What did not work

- `M000019` (group A): Does smoothing f01 with a half-life longer than about 4 days (towards the feature's own 13-day persistence) pay at the… - No. Rank of EMA(f01) with half-life 6 days, dev, E000009: net Sharpe 4.5659 against 4.7234 at 4 days (E000008) and 4.7332 at 3 days (E000006). Paired sharpe_diff_test (ewc) on the evaluator's daily s…
- `M000026` (group B): Does gross proportional to the day's forecast (one fixed K, as M000010 proposes) add anything over a constant ordinary-… - No gain found. Arm B (weights F / K, mean ordinary gross 0.70, E000011, dev net Sharpe 2.740) against the two-level control with the same burst book and a constant ordinary gross of 0.7 (E000025, 2.7…
- `M000037` (group A): Does a 250-day memory for the learned weight of f03 beside f01 do better than learning it on all past days, in particul… - No, on dev. c5_two_signal_250d.py is the two-signal book of E000019 with the regression restricted to the last 250 past days (same 250-day warm-up on z(f01) alone). Dev: net Sharpe 4.6803 (se 0.4208)…
- `M000051` (group B): Does putting the f05 burst day inside the one no-trade band, instead of a separate one-day burst leg, add to the band's… - No, on this forecast at the solver's half-width. Arm B (one band around the whole gross-1 target, burst day included; E000029) scores 3.0307. Arm C (the same band on the slow book, the f05 leg added…
- `M000066` (group A): Is the failure of an f01 book on the selection split (days 1505-1859) specific to one construction (z-score shape, dail… - Both fail. Two seats, working blind, each took one f01 book to the selection split, and the two books differ on both axes of this group. (1) Seat A.1, E000018 (M000022): within-day RANK of a causal E…
- `M000085` (group A): Does a shorter memory (125 days in place of 250) make a rule that re-estimates the slopes of smoothed f01 and f03 from… - No, in neither case. c12_learned_ema3_m125.py is the rule of M000080 with MEMORY = 125 and nothing else changed. Dev as it is, E000066: net Sharpe 5.1953 (se 0.4171), gross 5.7346, turnover 0.12717;…
- `M000094` (group B): Does the dollar-neutral no-trade band around a 1-day-smoothed slow target (burst leg separate; conjecture M000065) pass… - No: it fails the first clause. The rule of M000065, restated in this seat's notebook before any run on this carrier: the band is ahead of the best EMA plus burst leg in the paired test at the actual…

## Where the tokens went

| kind of work | output tokens |
|---|---|
| host | 0 |
| scout | 0 |
| direct | 480542 |
| explore | 1499347 |
| verify | 569196 |
| consolidate | 185006 |
| gate | 823 |
| certify | 0 |

These counts come from the session's shared token meter, read between phases. If anything else ran in the session while the swarm did, it is included here; the split is then indicative only.
The swarm's own agents used **5,987,392 tokens** in 20 sessions over 287 minutes (from the workflow's completion record). Use this figure as the swarm's cost on the ladder.

Share spent exploring (scouts and seats): 0.55. The rest is direction, verification, consolidation and gating. Self-organising agent groups have been measured spending about two thirds of their tokens on coordination; a designed loop should stay well below that.

## Files

- Champion code: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/candidates/67efb38bd4ae/`
- Certificate (machine-readable): `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/reports/certificate.json`
- Shared context of the last round: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/context/`
- Blackboard: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/blackboard/msgs/`, ledger: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/ledger/evals/`, gates: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/ledger/gates/`
