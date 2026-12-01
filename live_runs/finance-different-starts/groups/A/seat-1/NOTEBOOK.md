# NOTEBOOK - seat A.1 (group A, the time axis)

## Round 1, stage r1e1 (blind draft) - opened

Read so far: CONSTITUTION.md, TOOLS.md, explorer.md, PROBLEM.md, CANDIDATE.md, groups/A/charter-r1.md.
Still to read before computing: incumbent strategy.py, scout facts F3/F4/F8 (M000003, M000004, M000008),
references/verification-finance.md, DATA_DICTIONARY.md.

### Plan (written before any computation)

Budget: about 4 dev experiments, at most ONE selection look (charter ground rule 5), and only after
the red-team test on dev.

| # | experiment | hypothesis | what would change my mind |
|---|---|---|---|
| E0 | incumbent ed42f8a4f1e8 on dev, by candidate id | reference series; expect cached reply | not cached / differs from my replica -> my replica is wrong, fix before scanning |
| E1 | control: incumbent file, f01 in place of f03, nothing else | net Sharpe well above incumbent, turnover about 0.30 (M000003) | advantage gone at 2x cost, or only in one third -> dead_end for the line |
| E2 | causal per-asset EMA of f01 before ranking, 2-3 half-lives confirmed by evaluator after a private scan 1..13 | smoothing cuts turnover faster than IC, so net Sharpe rises then flattens | no neighbouring pair differs by > 1 paired SE -> plateau is wide: report it, pick the middle |
| E3 | red team: finalist with every feature row lagged one more day | costs a little (IC 0.054 vs 0.058), not nothing, not everything | same/higher score or collapse -> alignment is not what I think |

Private replica = a way to think, never posted as a score.

### Rules I am holding myself to
- pure function of features_hist (cold first call at t=1505 must give the same weights as a call in sequence)
- f01 and f03 only; no f05 burst days, no f07*f10
- every reported run: turnover < 0.5, active_fraction = 1.0
- say which numbers are hard-coded and where they came from (half-life = in-sample on dev)

### Files (all in this seat directory)
- `cand/control_f01.py` - the control (incumbent file, FEATURE = 1).
- `cand/ema_f01_template.py` + `make_cand.py <half_life> <lag>` -> `cand/ema_f01_h<h>[_lag1].py` (the smoothing candidates).
- `replica.py` - PRIVATE replica of the scoring arithmetic (`validate`, `scan`, `coldstart`). Not evidence.
- `paired_tools.py` + `paired.sh` - paired sharpe_diff_test on the EVALUATOR's series through `SW stats`
  (`SW="<prefix>" bash paired.sh <challenger E-id> <incumbent E-id> "<label>"`); lines accumulate in `out/paired_tests.txt`.
- `evals/*.json` - every evaluator reply, verbatim. `msgs/*.json` - every message posted.
- `out/replica_scan_private.txt` - the private scan (half-lives 0.25 .. 30, cost x1/x2/x3, thirds, lag 1).
- Added later in the stage: `cand/ema_rank_template.py` + `make_cand2.py <feature> <half_life> <lag>`
  (any feature; used for `cand/ema_f03_h<h>.py`); `cand/adaptive_template.py`,
  `cand/adaptive_f01_f03_m125.py`, `make_adaptive_lag.py` (the trailing-return rule and its lag variant);
  `replica2.py` (`f03scan`, `blocks <E-ids>`), `replica3.py` (`adaptive`, `check <file>`);
  `mk_table.py`, `mk_table_f03.py` (tables of evaluator replies); `out/replica_scan_f03_private.txt`,
  `out/replica_adaptive_private.txt` (private scans), `out/replica_validate_all.txt` (replica against the
  evaluator's series for all eleven scored files), `out/paired_tests_f03.txt`,
  `out/paired_tests_adaptive.txt`, `out/coldstart_*.txt`, `out/adaptive_alignment_check.txt`.
- Run Python with `uv run --no-project --python 3.12 --with numpy --with scipy python <file> ...`
  (run replica2.py / replica3.py from this directory: they import replica.py).

### Log

**E0 incumbent (done).** E000004 (cached from E000001): net 0.2671, gross 2.2414, turnover 0.42311,
x2 cost -1.708, thirds 0.240 / 1.129 / -0.561. Posted M000014.

**Replica validated.** `out/replica_validate_incumbent.txt`: max abs difference of the daily net return
against E000004's series = 3.5e-18, same Sharpe to 10 digits (sample sd, n-1). So the replica IS the
evaluator's arithmetic; evaluator runs are for the record, the replica for scanning.

**E1 control (done).** E000005: net 4.2932, gross 5.6809, turnover 0.30167, x2 cost 2.903,
thirds 4.498 / 3.742 / 4.611, best-5-days share 0.043. Paired vs incumbent: delta +4.0274, se 0.5626,
z +7.16. Posted M000015.

**Private scan (not evidence), what it says to send to the evaluator.** Net Sharpe (x1 cost) rises from
4.29 (raw) to about 4.72-4.74 for half-lives 1.5 to 4, then falls (4.65 at 5, 4.57 at 6, 4.36 at 8,
4.04 at 13). Neighbouring pairs within one paired SE: 1.5-2-2.5-3-3.5-4. Best at x1 cost: h=2; best at
x2 cost: h=4 (x2 curve is flat over 3..6). Middle of both: h=3. Lag test at h=3 in the replica: one
extra day costs about 0.26 Sharpe, gross return ratio 0.95.
Decision: confirm h = 2, 3, 4 (on the plateau) and 6 (above it) with the evaluator; the control is the
point below it. Finalist if the evaluator agrees: h = 3. Then the lag test on h = 3.

**E2 smoothing (done; evaluator numbers, table in `out/plateau_table.txt`, FROZEN: cited by M000017).**

| half-life | eval | net x1 | gross | turnover | net x2 | net x3 | thirds |
|---|---|---|---|---|---|---|---|
| raw | E000005 | 4.2932 | 5.6809 | 0.30167 | 2.9030 | 1.5117 | 4.498 / 3.742 / 4.611 |
| 1 | E000012 | 4.6448 | 5.4940 | 0.18413 | 3.7953 | 2.9459 | 4.836 / 4.115 / 4.956 |
| 2 | E000007 | 4.7408 | 5.3742 | 0.13654 | 4.1076 | 3.4750 | 4.873 / 4.208 / 5.112 |
| 3 | E000006 | 4.7332 | 5.2630 | 0.11445 | 4.2032 | 3.6733 | 4.953 / 4.180 / 5.031 |
| 4 | E000008 | 4.7234 | 5.1881 | 0.10078 | 4.2584 | 3.7933 | 5.011 / 4.146 / 4.975 |
| 6 | E000009 | 4.5659 | 4.9532 | 0.08432 | 4.1784 | 3.7906 | 4.958 / 3.771 / 4.913 |

Paired (sharpe_diff_test on evaluator series): 3v2 -0.0076 (se 0.0572); 4v3 -0.0098 (se 0.0590);
4v2 -0.0173 (se 0.0994); 2v1 +0.0960 (se 0.0800, z +1.20); 6v4 -0.1576 (se 0.0693, z -2.27);
h3 v control +0.4402 (se 0.1778, z +2.48); h3 v incumbent +4.4676 (se 0.5693, z +7.85).
Plateau: 2 to 4 days. Lower edge between 1 and 2, upper edge between 4 and 6. Best at x1 = 2, best at
x2 = 4 -> finalist = 3 (middle; best at neither). Posted M000016 (h=3 result), M000017 (plateau fact),
M000019 (dead end: half-life 6 and longer).

**E3 red team (done).**
- (a) timing: E000013, h=3 with every feature row one day older: net 4.4728; paired vs unlagged -0.2605
  (se 0.0635, z -4.10); gross bp 10.834 vs 11.400; still +4.2071 over the incumbent (z +7.36).
  Costs a little, not everything, not nothing. Posted M000018.
- (b) half-life fitted to the cost rate: yes for the peak (2 at x1, 4 at x2), so the finalist is the
  middle (3), which is inside the flat range at both cost rates. In M000017.
- (c) period: h=3 thirds 4.953 / 4.180 / 5.031 against the incumbent's 0.240 / 1.129 / -0.561; best-5-days
  share 0.0394. In M000016.

**SELECTION LOOK (done, the one look of this stage).** E000018, finalist `cand/ema_f01_h3.py`
(cand id 802ee7ef802b): coarse score 0.0 (step 0.8418), `beats_incumbent_by_one_paired_se = false`,
valid, health ok. Incumbent's coarse selection score: -0.8418. Dev score of the same file: 4.7332.
So the f01 book that led the incumbent by +4.47 on dev did NOT show that on days 1505-1859: its
selection score is 4.6 to 6.6 slice standard errors (0.84) below its dev score. Posted M000022.
- Not mechanical: pure function, valid reply, health ok.
- I will NOT spend the host's second look and will not tune anything against this reply (charter rule 5).
- What it means for the line: every dev test (thirds, x2 cost, lag) passed and could not have warned.
  The f01 relation is a dev-period property as far as one coarse look can tell.

**Where this leaves the seat (plan for the rest of the stage, dev only):**
- E4: the same time-axis change on the incumbent's OWN feature f03 (EMA before ranking). Hypothesis: the
  smoothing gain is a cost saving (turnover), not something special to f01, so it should be there on
  f03 too, and it does not depend on f01 holding. Scout numbers (M000003) suggest the incumbent's
  turnover 0.42 falls to about 0.19 at half-life 2 with no loss of IC (0.0246 raw, 0.0259 at h=1,
  0.0243 at h=2). What would change my mind: paired gain over the incumbent below one SE, or gain only
  at x1 cost.
- Idea for stage 2 (not run yet): a rule that learns from returns_hist which signal is working (trailing
  IC over a window), so that a relation that stops after day 1499 is dropped by the rule itself.

**E4 the time axis on the incumbent's own f03 (done; f01 not used).** Same EMA code
(`cand/ema_rank_template.py`, FEATURE = 3; files `cand/ema_f03_h<h>.py` via `make_cand2.py`).

| half-life | eval | net x1 | gross | turnover | net x2 | net x3 | thirds | paired vs incumbent |
|---|---|---|---|---|---|---|---|---|
| raw (incumbent) | E000004 | 0.2671 | 2.2414 | 0.42311 | -1.7076 | -3.6798 | 0.240 / 1.129 / -0.561 | - |
| 2 | E000033 | 1.4728 | 2.3646 | 0.19101 | 0.5801 | -0.3130 | 1.280 / 2.072 / 1.057 | +1.2061 (se 0.1652, z +7.30) |
| 3 | E000032 | 1.4456 | 2.1884 | 0.15892 | 0.7023 | -0.0412 | 1.264 / 1.968 / 1.088 | +1.1789 (se 0.2175, z +5.42) |
| 4 | E000034 | 1.4349 | 2.0888 | 0.13927 | 0.7809 | 0.1270 | 1.336 / 1.900 / 1.051 | +1.1682 (se 0.2473, z +4.72) |
| 3, lag 1 | E000035 | 1.3474 | 2.0922 | 0.15883 | 0.6024 | -0.1425 | 1.188 / 1.768 / 1.076 | +1.0807 (se 0.2676, z +4.04) |

- Same flat range (2-4 days) as on f01: 3v2 -0.0272 (se 0.0816), 4v3 -0.0107 (se 0.0575).
- The gain is a COST SAVING: gross 4.803 -> 4.679 bp a day, cost 4.231 -> 1.589 bp. It does not need f03
  to keep predicting; it needs f03's ordering to stay as persistent as on dev.
- Honest caveat: f03 fades at the end of dev. Last 250 days: EMA(f03) h=3 net Sharpe +0.01, incumbent
  -1.11 (`out/dev_blocks.txt`). So expect a LEVEL near zero on fresh days and a GAP of about +1.1 to the
  incumbent. The incumbent's coarse selection score (-0.84) fits that picture.
- Paired z against the incumbent is highest at the SHORT end (2 days: 7.30) because a short average
  tracks the incumbent more closely. Scaled to one 355-day slice (x 2.06 on the se): expected z about
  3.6 / 2.6 / 2.3 at 2 / 3 / 4 days. If the aim is to pass the paired gate, 2 days is the safer file;
  if the aim is robustness to a higher cost, 4 days. 3 was fixed before f03 was looked at.
- Posted M000032 (result, h=3), M000035 (fact: f03 plateau, lag, paired z), M000040 (fact: no warning of
  the f01 failure inside dev; f03 does fade inside dev), M000039 (method: replica + paired tools).
- NOT taken to selection: the charter allows one look per seat per stage and it went to the f01 book.
  This is the natural finalist for stage 2 if the group wants an f01-free line.

Slip, corrected: while generating the f03 files I overwrote `cand/ema_f01_h3.py` (the finalist) twice
with the generic-template version (same code, different docstring). Restored both times with
`make_cand.py 3 0`; `cmp` and sha256 against the ledger snapshot `candidates/802ee7ef802b/ema_f01_h3.py`
say identical. `make_cand2.py` now refuses to overwrite a file with other content. No evaluation was
run on the wrong bytes (all eleven evaluated files were re-checked against their snapshots / series:
`out/replica_validate_all.txt`).

FROZEN files (cited by posted messages, sha256 stored by the host): `out/plateau_table.txt`,
`out/f03_table.txt`, `out/dev_blocks.txt`, `replica.py`; also leave `out/paired_tests.txt` and
`out/paired_tests_f03.txt` as they are. New scans go into NEW files (`replica3.py`, new table names).

NOTE for whoever continues: `out/plateau_table.txt` and `out/paired_tests.txt` are cited by posted
messages (the host stored the sha256 of the first). Do not regenerate or append to them. New paired
tests go to `out/paired_tests_more.txt` (paired.sh does this by default); a new table needs a new name.

**E5 a rule that re-tests its signals (done on dev; an extension made because of the selection look).**
`cand/adaptive_f01_f03_m125.py` (from `cand/adaptive_template.py`): the smoothed f01 book and the
smoothed f03 book (half-life 3), each weighted by the mean gross return it realised over the last 125
days, floored at zero; equal weights when neither is positive and in the first 20 days; gross 1. Pure
function of the history. Alignment checked in code (`out/adaptive_alignment_check.txt`: book weights
equal a slow per-day reconstruction to 2.2e-19; cold call = call in sequence).
- Dev E000049: net 4.8006, gross 5.4616, turnover 0.14691, x2 4.1398, thirds 4.816 / 4.656 / 4.930.
  Paired: vs fixed EMA(f01) +0.0674 (se 0.1978); vs fixed EMA(f03) +3.3561 (se 0.4631); vs incumbent
  +4.5350 (se 0.4731, z +9.59). Posted M000048.
- Lag red team E000050: net 4.5216; paired vs unlagged -0.2790 (se 0.0658, z -4.24); still +4.2560 over
  the incumbent. Posted M000057.
- PRIVATE stress test, not evidence (`out/replica_adaptive_private.txt`, `replica3.py adaptive`): on a
  made-up panel where every asset's f01 is another asset's f01 path from day 750 on, the 355 days after
  the break give: fixed f01 book -1.04, fixed f03 book +1.51, rule +1.47 / +0.77 / +0.45 with memory
  60 / 125 / 250. f01's share of the weight: 0.69 at the break, 0.28 after 60 days, 0.00 after 90.
  Weakness: f03 is too weak to detect on 125 days (mean about 1.5 se of a 125-day mean), so when its
  trailing return is <= 0 a dead f01 book can take the whole weight by chance (share 1.00 on the last day).
- Memory 125 is a judgement and cannot be fitted on dev (dev is stationary for f01; on the real dev panel
  memory 60 / 125 / 250 gives 4.680 / 4.801 / 4.950 in the replica, i.e. "longer is better", which is
  exactly what would be wrong after a break).
- Posted the open claim as conjecture M000049 (probability 0.45 that the rule beats fixed smoothed f03
  on the next fresh slice).

## Stage r1e1 closed

**Verdict: partial.** The briefed idea (a conventional, smoothed rank book on f01) passed every dev
test and then did not beat the incumbent by one paired SE on the selection split. What stands is the
time-axis mechanism itself (a causal EMA before ranking, half-life 2-4 days), which is a cost saving and
transfers unchanged to the incumbent's own f03, and two candidates that have not been to selection.

Evaluations (15): dev E000004 (incumbent, from cache), E000005, E000006, E000007, E000008, E000009,
E000012, E000013, E000032, E000033, E000034, E000035, E000049, E000050; selection E000018 (1 look; the
host would allow a second this stage, the charter does not, and it was not used).

Messages (14): M000014 incumbent on dev; M000015 f01 control; M000016 EMA(f01) h=3; M000017 fact, f01
plateau 2-4 days and cost-rate dependence; M000018 lag red team; M000019 dead end, half-life 6;
M000022 SELECTION LOOK of the f01 finalist (bucket 0.0, bit false); M000032 EMA(f03) h=3; M000035 fact,
f03 plateau / lag / paired z; M000039 method, replica + paired tools; M000040 fact, no warning inside
dev; M000048 adaptive rule on dev; M000049 conjecture; M000057 adaptive rule, lag red team.

**What I learned**
1. f01 on dev: +4.03 over the incumbent raw, +4.47 smoothed; stable in every 100-day block; survives
   lag, x2 and x3 cost. None of that carried to days 1505-1859. Dev could not have warned.
2. Smoothing (EMA before ranking) is worth +0.44 on f01 (se 0.18) and +1.18 on f03 (se 0.22) on dev,
   flat for half-lives 2-4 on both features; best half-life moves from 2 to 4 as the cost rate doubles.
3. On f03 the gain is almost entirely cost (gross unchanged, cost down from 4.23 to 1.59 bp a day).
4. A rule that weights books by trailing realised return costs nothing on dev and, in a private stress
   test, drops a dead f01 within about 60-90 days.

**What I would do next (stage 2 / next round)**
1. Read A.2's posts first: did A.2's finalist contain f01 and what was its selection bit? Two f01 books
   failing independently would settle that the look was not a quirk of this construction.
2. Take ONE f01-free finalist to selection: `cand/ema_f03_h3.py` (pre-fixed half-life) or
   `cand/ema_f03_h2.py` (highest paired z against the incumbent, E000033). Decide BEFORE the look and
   say which criterion was used. Expect a level near zero and a gap of about +1.1 to the incumbent.
3. Put A.2's shape (z-score, volatility scaling) on the smoothed f03 book and on the adaptive rule;
   judge with paired.sh on evaluator series.
4. Adaptive rule: add a noise guard (give a book weight only if its trailing mean exceeds about one
   standard error) and re-run the altered-panel test; do NOT tune the memory on dev.
5. Ask the director for a 12-feature version of the adaptive rule next round (outside this group's
   share now): PROBLEM.md says a rule may keep learning from data as it arrives.

**Could not check**
- Whether f01's relation after day 1499 is absent, weaker, reversed or at another horizon (one coarse
  bucket and one bit; no gross return, turnover or sub-period on that split).
- Whether the cost saving of the smoothed f03 book carries to held-out days (not taken to selection).
- How the adaptive rule behaves on real data when a signal stops (dev has no such stretch for f01).
- Paired tests at twice the cost (the ledger keeps the daily series at the stated cost only).
- Half-lives between and beyond the evaluated ones (replica only).
- Whether f01 as supplied is built from information dated after the close (the lag test checks the
  candidate's alignment, not the feature's construction).
- Whether the selection bucket is a rounding or a floor (true score known only to within one step).
- What A.2 and group B found (blind stage).

**The assumption the conclusion leans on most:** that the selection slice shows a change in f01's
relation that later slices share, and not something peculiar to days 1505-1859.

---

## Round 1, stage r1e2 (exchange and build) - opened

Re-read at the start of this stage: CONSTITUTION.md, TOOLS.md, explorer.md, charter-r1.md, PROBLEM.md,
CANDIDATE.md, this notebook. Nothing computed yet in this stage.

Budget this stage: about 4 dev experiments; the harness allows 2 selection looks, the charter (ground
rule 5) ONE per seat per stage and only after the red-team test on dev. I hold to the charter: one look.

### Plan (written before reading A.2's posts and before any computation)

| # | step | hypothesis | what would change my mind |
|---|---|---|---|
| S0 | `bb search --channel A --round 1 --not-mine`; read the headers that matter (12 full reads) | A.2 took an f01 book to selection too | A.2's f01 book got bit = true -> my look was about my construction, not f01: replicate before relying on either |
| S1 | A.2's shape on my smoothing (brief step 6): z-score / volatility scaling on EMA half-life 3, f03 and f01 | the two gains add (shape is worth something at equal turnover) | paired gain below one SE -> shape adds nothing on top of smoothing: post as dead end, keep rank |
| S2 | red team of whatever becomes the finalist: lag 1, x2 cost, thirds, best five days, cold start | passes as the f03 book did (E000035) | fails -> no look |
| S3 | ONE selection look, candidate fixed in this notebook BEFORE the look, with the criterion | f01-free smoothed f03 book beats the incumbent by one paired SE (cost saving, dev gap +1.18, se 0.22) | bit false -> post it; no second look, no tuning |

Open decision to make before S3 (to be written here before the look): which file. Default from the
stage-1 notebook: `cand/ema_f03_h3.py` (half-life fixed at 3 before f03 was looked at).

### S0 done: what the board says (headers of 49 messages; full reads M000050, M000061, M000031, M000043, M000055: 5 of 12)

- **A.2 took an f01 book to selection too and it failed** (M000050, E000046): unsmoothed z-score of f01,
  dev 4.4386, selection bucket -0.84 (the incumbent's own bucket), bit false. Mine (M000022, E000018):
  rank of EMA(f01, 3 days), dev 4.7332, bucket 0.0, bit false. Two shapes, two speeds, two seats, same bit.
- A.2's conjecture M000055 (p = 0.8: f01's gross return on days 1505-1859 is below a quarter of dev) names
  two alternatives it could not exclude: (i) more turnover on those days, (ii) out-of-range f01 values
  concentrating a z-score book "where a rank book would be unaffected", and says what would settle it: "the
  selection outcome of a rank-based or smoothed f01 book (seat A.1's finalist)". That look exists (E000018):
  a rank book (no concentration possible) with a third of the turnover (0.114 on dev) also has bit false.
  -> post this combination; neither seat had it alone.
- A.2's shape result: z-score in place of rank is +0.1455 (se 0.1090) on raw f01 (M000031) and +0.2098
  (se 0.0888, z 2.36) on raw f03 (M000061, E000051: net 0.4769, turnover 0.4517). Both unsmoothed.
- **Group B has two f01-free books at selection bucket +1.68, bit true**: B.1 (M000043, E000045): forecast =
  5.1 x 2-day EMA of demeaned f03 + 4.9 x demeaned f05 on burst days, fixed scale (ordinary gross 0.7);
  B.2 (M000060): f07*f10 slow target + f05 burst days under a no-trade band. B.1's carrier is exactly this
  seat's object: a 2-day EMA of f03, linear (z-like) shape. B.1 says its slice score "rests on few events"
  (about 20 burst days; burst events earn 45% of its dev net return, M000042).
- So what my one look can add that nobody has: the smoothed f03 book WITHOUT the f05 leg on the selection
  days = a held-out ablation of B.1's finalist (carrier alone) and the out-of-sample test of the time-axis
  mechanism on the incumbent's own feature.

### Plan for the dev work of this stage (written before any computation of this stage)

| # | experiment | evaluations | hypothesis | what would change my mind |
|---|---|---|---|---|
| X1 | shape x smoothing on f03: z-shape on EMA(f03, 3) against rank on EMA(f03, 3) (E000032); own replication of A.2's raw z book on f03 | 2 | the shape gain A.2 measured on raw f03 (+0.21) is still there after smoothing (gains add) | paired z-minus-rank below one SE at half-life 3 -> shape adds nothing to the smoothed book: dead end, keep rank |
| X2 | same on f01 (the brief's step 6 as written; for the record, f01 has failed two looks) | 1 | same | same |
| X3 | red team of the finalist: one more day of lag, twice the cost, thirds, best five days, cold start | 0-1 | costs a little | collapse or gain -> no look |
| X4 | ONE selection look, f01-free | 1 look | bit true (dev gap +1.18, se 0.22 at 1500 days -> about 2.6 se at 355 days) | bit false -> post, stop |

**Finalist rule, fixed now (before the scan):** the finalist is `cand/ema_f03_h3.py` (rank, half-life 3,
E000032, red team E000035 done) UNLESS the z-shape on the same smoothing beats it on dev by at least one
paired standard error on the evaluator's series AND is ahead in each third AND is ahead at twice the cost
rate; in that case the finalist is the z-shape file at the same half-life 3, after its own lag test.
Half-life stays 3 (fixed in stage 1 before f03 was looked at); no half-life is re-chosen in this stage.

### Files added in this stage
- `replica4.py scan` -> `out/replica_shape_scan_private.txt` (PRIVATE scan: rank / linear ("z") shape x half-life
  0, 1, 2, 3, 4, 6, for f03 and f01; paired, thirds, interaction, lag). Not evidence.
- `cand/ema_lin_template.py` + `make_cand3.py <feature> <half_life> <lag>` -> `cand/zema_f<ff>_h<h>[_lag1].py`
  (weights linear in the causal EMA of one feature: A.2's shape on this seat's smoothing).
- `cand/z_f03_raw.py`: the incumbent's file with linear weights (my own copy of A.2's c9_z_f03.py).
- `paired2.sh` + `paired_tools2.py`: paired sharpe_diff_test through `SW stats`, with `thirds` mode and
  comma-separated ids for a blend (interaction test); lines accumulate in `out/paired_tests_s2.txt`.
  Usage: `export SW='<prefix without quotes around the paths>'; bash paired2.sh <E> <E> "<label>" [thirds]`.
- `msglen.py <msg.json>`: field lengths against the host limits. `msgs/s2_*.json`: messages of this stage.
- `evals/s2_*.json`: evaluator replies of this stage, verbatim (`s2_sel_zema_f03_h3.json` = the selection look).
- `cand/z_f01_raw.py`: my own copy of A.2's raw z-score book on f01 (for the f01 interaction test).
- `mk_table_s2.py` -> `out/s2_shape_table.txt` (every evaluator line and paired line of this stage; FROZEN, M000071).
- `concentration.py` -> `out/s2_concentration.txt` (weights only, no returns; FROZEN, M000076).
- `out/s2_dev_blocks.txt` (`replica2.py blocks E000054 E000032 E000004 E000055`; FROZEN, M000078).
- `out/s2_replica_validate.txt` (replica against the evaluator's series for this stage's seven files).
- `out/s2_search_*.json`, `out/s2_read_43_55.json`, `out/s2_ledger_evals.json`: board searches / reads / ledger list.
- FROZEN in this stage (cited by posted messages; do not regenerate or append): `out/s2_shape_table.txt`,
  `out/s2_concentration.txt`, `out/s2_dev_blocks.txt`, `out/paired_tests_s2.txt`, `out/paired_tests_s2_lag.txt`,
  `out/paired_tests_s2_plateau.txt`, `out/paired_tests_s2_f01.txt`, and every `cand/*.py` that was evaluated.
  New paired tests: set `PAIRED_OUT` to a NEW file name.
- Heredocs with apostrophes inside a long Bash command failed once here (odd number of quotes): write message
  files with the Write tool instead.

### Log of this stage

**M000066 posted (dead_end, evidence E000018):** the f01 book fails the selection bit in both constructions
(my smoothed rank book, A.2's raw z-score book); addresses the two alternatives of A.2's conjecture M000055.

**X1 done (f03, shape x smoothing).** Private scan first, then the evaluator:
- E000053 `cand/z_f03_raw.py`: net 0.47686843559229475, turnover 0.45170: identical to A.2's E000051 (host:
  behaviour twin, correlation 1.0). Posted M000067 (replication).
- E000054 `cand/zema_f03_h3.py`: net 1.7619 (se 0.4071), gross 2.4429, turnover 0.15691, x2 1.0803, x3 0.3983,
  thirds 1.751 / 2.316 / 1.216, best-5 share 0.1025. Posted M000068.
- Paired on evaluator series (`out/paired_tests_s2.txt`): linear-EMA3 vs rank-EMA3 +0.3164 (se 0.1118, z +2.83),
  thirds +0.4871 / +0.3485 / +0.1278; linear raw vs incumbent +0.2098 (se 0.0888); linear-EMA3 vs linear raw
  +1.2855 (se 0.2027); linear-EMA3 vs incumbent +1.4953 (se 0.2093, z +7.14), thirds +1.5119 / +1.1890 / +1.7783;
  interaction (blend test) +0.1014 (se 0.0557, z +1.82).
- **Finalist rule applied:** linear beats rank at the same smoothing by 2.83 paired SE (>= 1), ahead in each
  third, ahead at twice the cost (1.0803 vs 0.7023) -> the finalist is `cand/zema_f03_h3.py`, pending its own
  lag test (X3). Cold start check: `out/coldstart_zema_f03_h3.txt` (max |cold - in-sequence| = 0).
- Note: B.1's carrier (M000043) is this form with half-life 2 ("5.1 x 2-day EMA of demeaned f03"), plus an
  f05 leg and a fixed scale. My file is that carrier at half-life 3, alone, at gross 1.

**X1 neighbours (plateau under the linear shape; half-life NOT re-chosen).** E000058 `zema_f03_h2.py` 1.7081
(turnover 0.19178, x2 0.8790, x3 0.0495); E000054 h=3 1.7619; E000059 `zema_f03_h4.py` 1.7376 (turnover 0.13592,
x2 1.1444, x3 0.5509). Paired: 3v2 +0.0539 (se 0.0581), 4v3 -0.0243 (se 0.0476), 4v2 +0.0296 (se 0.1044): flat
over 2-4. Best at x1 = 3, at x2 and x3 = 4. vs incumbent: +1.4414 (z 8.31) / +1.4953 (z 7.14) / +1.4710 (z 6.12).
Shape gain at h = 2 / 3 / 4: +0.2354 (z 2.43) / +0.3164 (z 2.83) / +0.3028 (z 2.74). Posted M000071 (fact,
artifact `out/s2_shape_table.txt`, FROZEN now together with `out/paired_tests_s2*.txt`).

**X2 done (f01, for the record).** E000056 `zema_f01_h3.py`: net 4.9609, turnover 0.10936, x2 4.4993, thirds
5.254 / 4.290 / 5.302. E000057 `z_f01_raw.py` 4.438627877518766 = A.2's E000016 (twin, correlation 1.0).
Paired: shape|smoothed +0.2277 (se 0.1216, z 1.87); shape|raw +0.1455 (se 0.1090); smoothing|linear +0.5224
(se 0.1497); both +0.6679 (se 0.1963) against a sum of 0.5857; interaction blend +0.0740 (se 0.0482, z 1.54).
Posted M000070. NOT a finalist: f01 failed two looks.

**Answer to the brief's step 6 (do the two gains add?):** yes on both features, with a small positive surplus
that is not established on either (z +1.82 on f03, z +1.54 on f01).

**X3 red team of the finalist `cand/zema_f03_h3.py` (done).**
- (a) timing: E000055 (every feature row one day older): net 1.6261; lagged minus unlagged -0.1359 (se 0.0615,
  z -2.21); by third -0.0952 / -0.3366 / +0.0231; still +1.3594 (se 0.2631, z +5.17) over the incumbent, positive
  in each third (+1.4167 / +0.8524 / +1.8015). Costs a little; not nothing, not everything. Posted M000069.
- (b) half-life fitted to the cost rate: best at x1 is 3, best at x2 and x3 is 4; 3 was fixed beforehand and sits
  inside the flat range 2-4 (no neighbouring pair differs by one SE at x1). At x2: 0.8790 / 1.0803 / 1.1444.
- (c) period: ahead of the incumbent in each third (+1.5119 / +1.1890 / +1.7783); best-five-days share 0.1025.
- shape red team (A.2's "turnover in disguise"): turnover 0.15691 against 0.15892 for rank at the same
  smoothing; ahead at twice the cost (1.0803 against 0.7023) and three times (0.3983 against -0.0412).
- cold start: `out/coldstart_zema_f03_h3.txt`, max |cold - in-sequence| weight difference 0.
- limits: turnover 0.157 (limit 0.5), active_fraction 1.0 (limit 0.8).

### FINALIST, FIXED BEFORE THE LOOK
`cand/zema_f03_h3.py` (candidate id 3643665e5ffa, dev E000054): weight = causal EMA of f03 (half-life 3 days)
minus its cross-sectional mean, gross 1. f03 only; no f01, no f05, no f07*f10; no returns; nothing estimated.
- Criterion: the rule written above before the scan (rank file unless linear beats it by >= 1 paired SE, in
  each third, and at twice the cost). All three hold on the evaluator's numbers, so the linear file it is.
- Hard-coded: FEATURE = 3 (the incumbent's), HALF_LIFE = 3 (stage 1, chosen on f01's plateau before f03 was
  looked at), the linear shape (chosen on dev, A.2 on f01 first, then replicated on f03).
- Disclosure: this is the seat's SECOND selection look of the round and it follows a failed first one (E000018,
  f01). Dropping f01 is a response to that look; nothing else about this file was chosen with selection
  feedback (file form, half-life and the rule were fixed on dev).
- Prediction written before the look: bit true with probability about 0.9; coarse score 0.0 or +0.84 (the
  incumbent's bucket is -0.84). What I will NOT do whatever comes back: tune anything, or look again.

### SELECTION LOOK (done; the one look of this stage, the seat's second of the round)
E000071, `cand/zema_f03_h3.py` (cand 3643665e5ffa, sha256 3643665e5ffa1b9a... = the bytes scored on dev as
E000054): **coarse score +0.8418, `beats_incumbent_by_one_paired_se = true`**, valid, health ok.
run_best_before 1.6835 (group B's). Incumbent's bucket -0.8418. Selection budget after it: per_stage 2 used 1;
per_round 8 used 2. Posted M000072. Board checked just before the look: no other f03-only smoothed book had
been taken to selection (A.2 had posted nothing in this stage yet).
- No second look, nothing tuned. The rank file `cand/ema_f03_h3.py` and the other half-lives were NOT looked at
  on selection.
- What it means: the incumbent's own signal, traded slowly and with linear weights, clears the incumbent on
  held-out days without f01 and without the f05 leg that group B's books carry.

**After the look (dev only, nothing changed in any candidate):**
- `out/s2_replica_validate.txt`: replica against the evaluator's series for all seven files of this stage
  (max abs difference of the daily net return 3.5e-18 to 6.9e-18); `cmp` of the finalist against the ledger
  snapshot `candidates/3643665e5ffa/zema_f03_h3.py`: identical.
- `concentration.py` -> `out/s2_concentration.txt` (FROZEN, M000076): the linear book's largest weight is 0.0769
  on an average day and 0.1204 at most on dev (rank: 0.0488 always); largest |z| of f03 on dev is 3.617. A value
  at 10 sd would take a weight of 0.2343 in a linear book. Dev cannot show what happens beyond 3.6 sd.
- `out/s2_dev_blocks.txt` (FROZEN, M000078): the finalist by 250-day block +1.50 +1.98 +2.29 +2.34 +2.19 +0.26,
  incumbent -0.09 +0.54 +0.97 +1.29 +0.03 -1.11. The GAP is in every block (1.05 to 2.16); the LEVEL fades to
  +0.26 at the end of dev.
- M000079 (question for the director): is an f03-only finalist inside the charter's success line; should the
  line continue apart from group B's carrier of the same form.
- Paired tests at other cost rates (closes a gap named in stage 1): `reprice.py` + `reprice.sh` replay each
  file, price it at k x the cost rate, check the replay against the evaluator's own Sharpe at each multiple
  (largest difference 6.661e-16) and run the host's sharpe_diff_test. `out/s2_costmult_table.txt` (FROZEN,
  M000084; parts: `out/s2_reprice_check.txt`, `out/s2_paired_costmult.txt`). At 2x: 3v2 +0.2014 (se 0.0581,
  z +3.46), 4v3 +0.0641 (se 0.0475, z +1.35); at 3x: 4v3 +0.1526 (z +3.21). So the flat range moves up with
  the cost rate; 3 is the highest of 2/3/4 at 1x and 1.35 se behind 4 at 2x. vs incumbent at 2x +2.7889
  (z 12.69). Before costs: linear EMA3 minus incumbent +0.2015 (se 0.2035), rank EMA3 minus incumbent -0.0531
  (se 0.2114): the lead at the stated cost is mostly cost, and neither smoothed book gives up gross return.
- A.2's exchange-stage posts, read after my look (reads 6 and 7 of 12): M000080, learned slopes (memory 250)
  on the smoothed f01 and f03, dev 5.3088, +0.5083 (se 0.1130) over my adaptive rule E000049; it "enters a
  held-out split as an f01 book" (b1 +12.10 bp, b3 +0.57 bp on the last dev day). M000082, a break stress
  through the evaluator (f01 made uninformative from day 750): the memory-250 rule is above the incumbent in
  the 355 days after the break in three draws and 0.0 to 0.7 below "a book that never held f01", which is my
  `zema_f03_h3.py` (scored by A.2 by candidate id). No disagreement between the seats to settle. A.2's rule
  supersedes my adaptive rule (M000048) as the group's learning line on dev.

## Stage r1e2 closed

**Verdict: viable.** `cand/zema_f03_h3.py` (weights linear in a causal EMA of f03, half-life 3 days, gross 1;
f03 only) passed the three red-team tests on dev and has `beats_incumbent_by_one_paired_se = true` on the
selection split (E000071, coarse +0.8418 against the incumbent's -0.8418). It is NOT built on f01 (the charter's
success line says "built on f01 (with or without f03)"): both f01 finalists failed the bit (M000066). Flagged
to the director in M000079.

Evaluations this stage (8): dev E000053 (z raw f03, replication of A.2), E000054 (finalist), E000055 (finalist,
lag 1), E000056 (linear EMA3 on f01), E000057 (z raw f01, replication of A.2), E000058 / E000059 (finalist's
neighbours, half-lives 2 and 4); selection E000071 (1 look; the host allows 2 per stage, the charter 1).
Reading budget: 7 of 12 used (M000050, M000061, M000031, M000043, M000055, M000080, M000082).

Messages this stage (11): M000066 dead_end, f01 fails the selection bit in two constructions; M000067
replication of A.2's raw z book on f03; M000068 shape x smoothing on f03 (gains add); M000069 lag red team;
M000070 the same four cells on f01 (for the record); M000071 fact, plateau 2-4 days for the linear shape,
cost-rate dependence, shape gain by half-life; M000072 SELECTION LOOK of the finalist (bit true); M000076 fact,
concentration of the linear book; M000078 fact, sub-periods (gap in every block, level fades); M000079
question to the director (scope, overlap with group B); M000084 fact, paired tests at 0x / 2x / 3x the cost
rate (half-life against cost rate; before costs the book is not behind the incumbent).

Slips, as they happened: (1) the first post of M000072 was rejected by the host (the rationale did not name
E000018); corrected and posted. (2) one multi-heredoc Bash command failed on quoting before anything ran;
the three message files were then written with the Write tool. Nothing was evaluated or posted wrongly.

**What I learned in this stage**
1. f01's failure on selection is not a matter of construction: rank + smoothed + low turnover (mine) and
   z-score + raw (A.2's) both have bit false.
2. A.2's shape and my smoothing add, on both features, with a small positive surplus that is not established
   (blend test z +1.82 on f03, +1.54 on f01). On f03: incumbent 0.2671 -> shape alone 0.4769 -> smoothing alone
   1.4456 -> both 1.7619.
3. The linear shape does not cost turnover once the signal is smoothed (0.15691 against 0.15892); its gain on
   f03 is mostly gross return (5.623 against 4.679 bp a day at 5.80% against 5.39% volatility).
4. The plateau of half-lives is 2-4 days for both shapes and both features; the best half-life moves from 3
   to 4 as the cost rate doubles.
5. The f03 carrier alone, without group B's f05 leg, beats the incumbent on the selection days (one bit).

**What I would do next (round 2)**
1. Hand the carrier evidence to group B (their book of M000043 carries the same form at half-life 2): a paired
   dev test of half-life 3 against 2 inside their merged book costs them two evaluations.
2. If the director charters it: a rule that re-tests its signals on trailing data over more features (M000048,
   M000049, A.2's M000056). The selection slice starts right after f01 stops working, so it is the hard case
   for such a rule: a rule that carries f01 and still gets bit = true there would be real evidence. Decide the
   memory length before any look; it cannot be fitted on dev (dev has no break for f01).
3. Paired tests at twice the cost by replaying candidates and re-pricing (group B's method, M000062).
4. Not to do: more selection looks at variants of this book (rank version, other half-lives) to "confirm" it.
   That would be fitting the selection split. The next information about this book should come from the gate.

**Could not check**
- How the selection gap divides between lower cost, the shape, and f03's own relation after day 1499 (one
  coarse score and one bit; no turnover, gross return or sub-period on that split).
- Whether the rank version (`cand/ema_f03_h3.py`) or half-lives 2 and 4 would have the same bit (not looked at).
- f03's level after day 1499: a bucket at +0.84 does not say whether the book earns anything net of costs
  beyond the next slice; on the last 250 dev days its Sharpe was +0.26.
- Paired tests at twice the cost on the EVALUATOR's series (the ledger keeps the 1x series only); done on
  replayed series that reproduce the evaluator's Sharpe at each multiple (M000084), for five files only.
- Half-lives beyond 4 days at the linear shape (at 2x and 3x the longest evaluated, 4, is the best).
- What a linear book does if f03 takes values beyond the dev range (3.6 sd) on held-out days.
- The host's placebo split (host only). A book whose lead is mostly lower cost has a negative expected net
  return there, not a gain; I could not run it.
- Whether f03's day-to-day persistence (the source of the cost saving) is the same on confirm slices.
- Whether A.2's learned-slope rule (M000080), which enters a held-out split as an f01 book, would have the
  selection bit (not looked at by anyone when I closed); I did not replicate A.2's break stress (M000082).
- How the carrier interacts with group B's legs (outside this group's share this round).

**The assumption the conclusion leans on most:** that f03 keeps its day-to-day persistence and a relation to
the next-day return that is not negative on fresh days; the lead over the incumbent rests on the first, the
level of the book on the second.
