from mkmsg import build
build("m10_deadend_facevalue_corrected", {
 "kind": "dead_end", "author": "I.9", "round": 1,
 "subtask": "Does a forecaster that takes every usable research note at face value (fixed odds ratios, intercept learned from history) beat the running loss rate, and is it calibrated?",
 "result": "Correction of M000002, which compared with the wrong reference number (-0.21329 is the incumbent's coarse selection score, not its dev score). Eleven notes as fixed log-odds slopes (N06 left out: add_ons is recorded after the decision), intercept refitted each quarter on the known outcomes: dev -0.21222 (se 0.01204). The incumbent on dev is -0.21708 (se 0.01596, E000016), so face-value notes are 0.0049 ahead of it; I did not compute a paired standard error for that difference. The probabilities are badly calibrated: calibration slope 0.453, AUC 0.687; deals given 0.8-0.9 lost 57% of the time and deals given 0.1-0.2 lost 32%. The same regression with notes weighted by the kind of sample behind them scores -0.19418 with fixed slopes (E000005), 0.018 better. Face-value use of the notes is the dead end; the notes themselves are not.",
 "rationale": "E000004 is the face-value run (c01_allnotes_fixed.py); E000016 is the incumbent on the dev split (served from the host's cached E000001); E000005 the trust-weighted fixed slopes. Supersedes M000002, whose incumbent figure was wrong.",
 "refs": ["E000004", "E000016", "E000005", "M000002", "file:groups/I/seat-9/c01_allnotes_fixed.py"],
 "evidence": {"eval_id": "E000004"},
 "supersedes": ["M000002"],
 "tags": ["notes", "calibration", "control", "correction"]})
