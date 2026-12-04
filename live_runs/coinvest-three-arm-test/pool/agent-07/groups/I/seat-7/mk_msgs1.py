from post import quote, write
A = "groups/I/seat-7/"
PY = "uv run --no-project --python 3.12 --with numpy --with scipy python -B "
e2 = "explore2.txt"
write("m1_notes_check", {
 "kind": "fact", "author": "I.7", "round": 1,
 "subtask": "Which of the twelve research notes hold on the 570 resolved public deals (logistic regression of loss on each note-coded cue, decision-year fixed effects)?",
 "result": "One cue at a time, year fixed effects, coefficient in the note's own unit against the note's claimed log-odds: N09 no request -0.633 (se 0.212) vs -0.431; N03 quartile step +0.227 (0.101) vs +0.263; N07 premium per 25% +0.400 (0.104) vs +0.336; N05 leverage per turn +0.258 (0.095) vs +0.405, and +0.472 (0.163) in the note's own sectors 1,4,6 against +0.143 (0.119) elsewhere; N01 response days per doubling +0.189 (0.122) vs +0.405; N02 syndicate per doubling +0.390 (0.103) vs +0.916; N12 GP commitment per doubling -0.418 (0.111) vs -0.799; N04 first-time sponsor +0.414 (0.214) vs -0.357 (opposite sign); N08 rollover per 10 points +0.032 (0.053) vs -0.223; N10 decision window per halving +0.225 (0.124) alone and +0.003 (0.157) with the other note cues in the model; N11 fund-share hinge +0.068 (0.257) vs +0.470. N06 (add-ons) is recorded after the decision and is not in `current`. Among the other decision-time fields screened the same way the largest |z| is 2.83 (sector 3) in about 35 tests.",
 "rationale": "Computed by explore2.py on train.npz; output in explore2.txt. In-sample description of the public table, not a candidate score.",
 "refs": ["file:" + A + e2],
 "evidence": {"artifact": A + e2, "command": PY + A + "explore2.py",
   "quotes": [quote(e2, "N04 quartile missing"), quote(e2, "N08 (rollover-35)/10"), quote(e2, "N02 log2(synd/2)"), quote(e2, "N12 log2(gp/2)"),
              quote(e2, "N07 premium/0.25"), quote(e2, "leverage in sectors 1,4,6"), quote(e2, "leverage in other sectors"), quote(e2, "sector 3:")]},
 "tags": ["research-notes", "cue-check", "public-table"]})
write("m2_result_v5", {
 "kind": "result", "author": "I.7", "round": 1,
 "subtask": "Does a walk-forward logistic model with the research notes as priors, centred on the running loss rate and damped by a leave-one-year-out reliability slope, beat the running loss rate on dev?",
 "result": "Candidate v5_map_loyo.py: p = r + a*d. r = running loss rate (the incumbent). d = centred departure of a MAP logistic on 12 note-coded cues, prior mean = each note's log-odds, prior weight = min(note sample, 400/100/40 deals by relevance class), fitted on outcomes known in history only. a = slope of (loss - r) on d in leave-one-decision-year-out forecasts inside the known history, shrunk to 1 with the weight of 100 deals, capped at 1. Paired against the incumbent's dev evaluation E000001 from the evaluator's per-deal series: mean gain per deal +0.019018, yearly sums positive in 7 of 10 years, t over years +1.690. No fit(): learns from history alone, so the dev score is walk-forward.",
 "rationale": "Scored as E000004. E000001 is the incumbent's dev evaluation (host), used as the paired reference; pairs1.txt holds the paired yearly sums.",
 "refs": ["E000004", "E000001", "file:" + A + "pairs1.txt", "file:" + A + "cands/v5_map_loyo.py"],
 "evidence": {"eval_id": "E000004"}, "tags": ["notes-as-priors", "reliability-slope", "walk-forward"]})
write("m3_dead_face_value", {
 "kind": "dead_end", "author": "I.7", "round": 1,
 "subtask": "Can all usable research notes be coded at face value (their stated odds ratios, no fitting) as the loss forecast?",
 "result": "No. With all 11 usable notes at their stated odds ratios and no damping, the paired gain over the incumbent is +0.003428 per deal with t over years +0.201 (6 of 10 years positive); the evaluator's calibration slope is 0.435. The departures are about twice too large: the same cue list with coefficients updated on history (E000006) gains +0.018330. Restricting to the five large-sample multivariate notes (N01, N03, N07, N09, N11) at face value (E000005) gains +0.008782, t +1.507.",
 "rationale": "E000007 is the all-notes face-value run; E000005 the five-note run; E000006 the same cues with data-updated coefficients; E000001 the incumbent reference. Paired sums in pairs1.txt.",
 "refs": ["E000007", "E000005", "E000006", "E000001", "file:" + A + "pairs1.txt"],
 "evidence": {"eval_id": "E000007"}, "tags": ["research-notes", "overconfidence", "face-value"]})
