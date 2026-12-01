# Notebook: skeptic.leakage.M000091 (round 1, stage r1verify)

Target: M000091 (group B, seat B.1), candidate 67efb38bd4ae: merged f01-free book, two-level sizing
(2-day EMA of f03 + 2.75-day EMA of f07*f10, f05 on burst days; ordinary days gross 0.7, burst days
gross 1). Claim: one selection look, coarse 2.53, beats the incumbent by one paired se. Lens: leakage.

## What the snapshot is (read, not taken from the description)

- One file, no `fit`, no module state, imports numpy and `scipy.signal.lfilter` only.
- Reads `features_hist` columns 3, 5, 7, 10; never touches `returns_hist`.
- EMA: `lfilter([a], [1, -(1-a)], x, axis=0, zi=(1-a)*x[0])`, one-sided, started at row 0.
- Burst rule: today's cross-sectional sd of f05 above `min(3, 3 * median(sd over rows 0..t-1))`.
  Today's row is not in the median. The 3 is a constant read off dev.
- Hard-coded from dev: slopes 5.1, 5.8, 4.9; half-lives 2 and 2.75; 0.7.
- sha256 of the snapshot starts 67efb38bd4ae, i.e. the candidate id is the content hash, and the
  dev evaluation (E000065) and the selection look (E000093) carry the same id: the file scored on
  selection is the file scored on dev.

## Evaluator (read evaluator/evaluate.py and worker.py; not edited)

Same loop for every split: FIT with the dev rows, HISTORY with rows before the first scored day,
then one STEP per scored day that appends features[t] and fwd[t-1] and calls positions(). The
worker process never holds a row later than t (buffers are zeros beyond). Weights of day t are
booked against fwd[t].

## Evaluations (all on dev = train; none on selection)

| eval | variant | score | thirds | note |
|---|---|---|---|---|
| E000139 | v0 snapshot (cached from E000065) | 3.8772355431701557 | 3.675 4.765 3.217 | baseline |
| E000146 | v7 snapshot + point-in-time assertions | 3.8772355431701557 | same | valid: every assertion held on all 1500 calls |
| E000147 | v4 burst rule without the constant 3 | 3.8772355431701557 | same | constant is immaterial |
| E000152 | v5 walk-forward slopes (from day 250) | 3.8578 | 3.666 4.745 3.195 | in-sample slopes are worth about 0.02 |
| E000153 | v6 slopes from days 0-499 | 3.8767 | 3.670 4.769 3.216 | nil |
| E000148 | v1 every feature row one day older | 2.2073 | 2.276 2.598 1.767 | -43% |
| E000149 | v2 f05 one day late, carrier on time | 2.3388 | 2.344 2.886 1.821 | worse than no f05 |
| E000150 | v3 no f05, carrier at 0.7 | 3.0764 | 3.040 3.874 2.369 | |
| E000151 | v3b no f05, lag 1 | 2.9464 | 2.981 3.552 2.338 | carrier loses 4% per day of lag |
| E000164 | v3c no f05, lag 5 | 1.9562 | 2.055 2.209 1.610 | smooth decay |
| E000156 | B.1's r1e1 finalist 923eb638f682 (cached from E000011) | 2.7401 | | for its daily series |
| E000158 | B.2's r1e1 finalist b81d6817f22a (cached from E000029) | 3.0307 | | for its daily series |
| E000157 | incumbent ed42f8a4f1e8 (cached from E000001) | 0.2671 | | reference |

## Local tests (out/leakage_evidence.txt, rebuilt by run_all.py; nothing in them is a score)

- T2 replay on truncated history reproduces the evaluator's daily series: max difference 3.5e-18.
- T3 stateless: 1500 of 1500 days identical when called in random order; returns_hist ignored.
- T4 future-perturbation invariance: 3105 of 3105 (cut, perturbation, day) cases bitwise identical;
  control changes in 35 of 36 (the 36th is the reversal of a single row at cut 1498, a no-op).
- T5 EMA row s from history truncated at s equals row s from the full history, bitwise.
- T6 burst rule: constant alone, past median alone and the candidate's rule flag the same 84 days;
  gap between 1.355 (largest ordinary sd) and 7.148 (smallest burst sd).
- T7/T10 is f05 a copy of the label? Label variance on burst days 1.0775 x other days (95% 1.009 to
  1.150); predicted 1.069 if label = usual + slope x f05, 1.000 if f05 copies the label. Dose-response
  slope 25.7 (se 12.3) against 24.1 and 0. Mean of f05 on burst days against next market return:
  +0.035 (se 0.11), about +0.63 expected for a copy of total returns. So: a copy of total returns is
  excluded; a copy of the idiosyncratic part is disfavoured at about 2 se only.
- T9 reads only f03, f05, f07, f10.
- T11 the claim's dev daily series has R2 0.949 on the two earlier group-B finalists' series
  (correlations 0.747 and 0.739; those two with each other 0.164).
- T12 burst days earn 37.0% of the claim's dev net return, days after -5.5%, other days 68.5%.
- T13 f07*f10 is rank 1 of the 78 scanned terms at every cut day from 60 on.

## What did not work / was not done

- One `eval` call with a wrong path (candidates/b81d6817f22a/strategy.py; the snapshot there is
  called armB_band.py) returned "candidate does not exist", exit 2. No evaluation was recorded.
  Repeated with the right file name (E000158).
- A shell command that would have read seat B.1's private files (its pre-registration file, its
  saved selection reply) and diffed its candidate file against the snapshot was refused by the
  tool's permission layer. I did not retry. Consequence: I have NOT checked the pre-registration
  file that M000074 and M000091 cite; that the finalist rule was written before the dev
  evaluations of the merged book is the author's statement, unverified by me. What I did see in a
  directory listing: the candidate file is dated 10:36:33, the prediction file 10:37:18, the dev
  replies of the merged arms 10:38:50 onwards, the selection reply 10:50:30, and B.1's first
  selection reply (stage r1e1) 10:13:32.
- Nothing was run on the selection split (not allowed, not needed).
- Not covered: half-lives (2, 2.75) and the choice of legs remain in-sample on dev; the slow legs'
  timestamps cannot be tested (and matter little: 4% per day of lag).

## Verdict

verified (leakage), posted as M000130 (msgs/verdict_M000091.json; host reply in out/post_verdict.json),
with the f05 timestamp named as the biggest assumption. Evidence: eval E000146 plus
out/leakage_evidence.txt with eight quotes, all verified by the host (artifact sha256 cf63fc0d...).

Do NOT re-run run_all.py over the posted artifact: PART 5 (smoke.py) prints wall-clock times, so the
bytes of the file differ from run to run and the hash the host recorded would no longer match. The
quoted lines and every other number are deterministic (fixed seeds); a re-run into another file
reproduces them. out/t4_exception.txt (written after the artifact) shows that the one unchanged
control case of T4 is cut 1498, where a single row follows the cut and reversing it is a no-op.

Biggest assumption named in the return: that f05's burst-day values are known and tradable at the
very close they are stamped with. One day of delay on f05 alone takes dev from 3.877 to 2.339
(E000149), below the 3.076 of the same book without f05 (E000150); burst days earn 37.0% of the dev
net return. The run cannot test the timestamp; the label-dispersion check agrees with it at about
2 standard errors.
