from mkmsg import write
write("m5_class_dead_end", {
 "kind": "dead_end", "author": "I.8", "round": 1,
 "subtask": "Does a RiskCalc-style scorecard (each field replaced by its own loss-frequency class from matured history, equal weights, one fitted multiplier and the level) beat the running loss rate walk-forward?",
 "result": "No. 26 characteristics cut in terciles of the matured deals (a missing class for response_days and sponsor_prior_quartile, the average value for other missing fields), class log-odds smoothed with 20 pseudo-deals, multiplier fitted on leave-one-out scores: dev walk-forward AUC 0.5095, calibration slope -0.067, per-deal scores correlated 0.986 with the incumbent's. Paired gain over the incumbent's dev run (E000001) +0.001261 with year-cluster standard error 0.001375; identical to the incumbent until year 11. With 17 to about 390 known outcomes, empirical classes carry too little; the forms have to come from outside the table.",
 "rationale": "E000006 is the class scorecard on the dev split; the paired figures come from the evaluator's per-deal score files of E000006 and E000001 (groups/I/seat-8/paired_wf.txt). M000004 shows the tercile tables it is built from are unstable.",
 "refs": ["E000006", "M000004"], "evidence": {"eval_id": "E000006"}, "tags": ["riskcalc", "classing", "walk-forward"]})
write("m6_face_dead_end", {
 "kind": "dead_end", "author": "I.8", "round": 1,
 "subtask": "Do the research notes, taken at face value as fixed log-odds weights with the level matched to the running loss rate, beat the running loss rate?",
 "result": "No. The eleven decision-time notes at their stated odds ratios rank deals (dev walk-forward AUC 0.6861) but are far too extreme: calibration slope 0.435, expected calibration error 0.1235. Paired gain over the incumbent's dev run (E000001) +0.004012 with year-cluster standard error 0.016307, 6 of 10 years better.",
 "rationale": "E000004 is the face-value scorecard on the dev split. M000001 shows which notes are overstated or absent in the table (N02, N12 about half size; N04, N08, N10 not there).",
 "refs": ["E000004", "M000001"], "evidence": {"eval_id": "E000004"}, "tags": ["research-notes", "face-value"]})
write("m7_provenance_result", {
 "kind": "result", "author": "I.8", "round": 1,
 "subtask": "How far do the research notes go as a fixed scorecard when each note is weighted by its provenance instead of taken at face value?",
 "result": "Fixed weights, nothing fitted but the level: notes from large multi-variable samples at face value (N01, N03, N07, N09, N11), small-sample notes halved (N02, N12), other-segment, survey and one-variable notes at zero (N04, N08, N10), leverage (N05) only in sectors 1, 4, 6. Dev walk-forward AUC 0.6973, calibration slope 0.750. Paired gain over the incumbent's dev run (E000001) +0.021857 with year-cluster standard error 0.013128, 7 of 10 years better. The weighting was chosen after looking at all 570 matured outcomes, so on the dev split it is partly in-sample.",
 "rationale": "Scored as E000005. Differs from the face-value scorecard E000004 (M000006) only in the weights; the weighting follows the estimates in M000001.",
 "refs": ["E000005", "E000004", "M000001", "M000006"], "evidence": {"eval_id": "E000005"}, "tags": ["research-notes", "provenance", "scorecard"]})
write("m8_loyo_fact", {
 "kind": "fact", "author": "I.8", "round": 1,
 "subtask": "With about 530 training outcomes (leave one decision year out of the public table), does updating the note weights on data beat leaving them fixed, and do a sector effect and a tighter prior help?",
 "result": "Diagnostic candidates whose fit() table drops the decision year being scored (dev split; not walk-forward, later years train earlier ones). Fixed provenance-weighted notes: -0.190283 (E000010). Average of the index and flag members with those notes as prior: -0.191473 (E000011); paired difference to fixed -0.001190, year-cluster standard error 0.002135. Adding a shrunk sector effect: -0.189712 (E000012); +0.001761 against without it (se 0.001822, 6 of 10 years). Prior standard deviations times 0.6: -0.188872 (E000013); +0.000841 against scale 1 (se 0.000601, 6 of 10 years). Calibration slope 0.870 fixed, 0.946 and 0.948 updated. No difference reaches two standard errors.",
 "rationale": "E000010 to E000013 are the four diagnostic runs; paired figures from the evaluator's per-deal score files (groups/I/seat-8/paired_loyo.txt, paired_loyo2.txt, paired_ps06.txt). The fixed weights are those of M000007.",
 "refs": ["E000010", "E000011", "E000012", "E000013", "M000007"], "evidence": {"eval_id": "E000013"}, "tags": ["leave-one-year-out", "prior-strength", "sector"]})
write("m9_redteam", {
 "kind": "result", "author": "I.8", "round": 1,
 "subtask": "Red-team test: does the scorecard learner still beat the running loss rate walk-forward when the notes' odds ratios are removed from its prior (prior means zero)?",
 "result": "Yes, at about 60% of the gain. Same transformed characteristics, same two members and sector effect, prior means zero and prior standard deviations twice the base values: dev walk-forward AUC 0.6522, calibration slope 0.768. Paired gain over the incumbent's dev run (E000001) +0.014703 with year-cluster standard error 0.009352, 6 of 10 years better, against +0.024756 (se 0.013325, 7 of 10 years) for the same learner with the notes as prior (E000014). The functional forms still come from the notes, and the feature list was chosen with all 570 matured outcomes in view.",
 "rationale": "Scored as E000015; E000014 is the learner with the provenance-weighted prior of M000007. Paired figures in groups/I/seat-8/paired_final.txt.",
 "refs": ["E000015", "E000014", "M000007"], "evidence": {"eval_id": "E000015"}, "tags": ["red-team", "prior", "walk-forward"]})
