from post_tools import *
A = "I.3"
# M1 notes vs table
write("m01_notes_vs_table.json", {
 "kind": "fact", "author": A, "round": 1,
 "subtask": "Which of the twelve research notes agree with the public table? (joint logistic regression of loss on the note signals, 570 known outcomes)",
 "result": ("Joint logit on the 570 known outcomes: log-odds coefficient (se), the note's value in brackets. "
            "Agree: N09 no information request -0.560 (0.223) [-0.431]; N03 sponsor quartile per step 0.181 (0.103) [0.263]; N07 log(entry multiple / sector median) 1.302 (0.465) [1.508]. "
            "Right sign, about half the note: N02 syndicate breadth per doubling 0.370 (0.114) [0.916, from 64 deals]; N12 GP commitment per doubling -0.420 (0.114) [-0.799, from 48 deals]; N05 leverage per turn 0.175 (0.099) [0.405, from three sectors]. "
            "Weaker than the note: N01 response days per doubling 0.099 (0.135) [0.405]; N11 share of fund above 10% 0.005 (0.261) [0.470]. "
            "Not supported: N04 first-time sponsor +0.514 (0.277) against a top-quartile sponsor, where the note says fewer losses; N08 management rollover per 10 points +0.031 (0.054) [-0.223]; N10 decision window per doubling of days -0.015 (0.151) jointly, -0.232 (0.120) on its own. "
            "N06 uses add_ons, which is recorded after the decision."),
 "rationale": "Computed by eda2.py on the public train.npz; output in eda2.txt. The quotes are the lines of the joint model for N02, N12, N07, N01, N11, N04, N08 and N10.",
 "refs": ["file:groups/I/seat-3/eda2.py"],
 "evidence": {"artifact": REL + "eda2.txt", "command": CMD % ("eda2.py", "eda2.txt"),
              "quotes": [quote("eda2.txt", "N02 log2(synd/2)", "z=  3.26"), quote("eda2.txt", "N12 log2(gp/2)", "z= -3.70"), quote("eda2.txt", "N07 log(entry/secmed)", "z=  2.80"),
                         quote("eda2.txt", "N01 log2(resp/6)", "z=  0.73"), quote("eda2.txt", "N11 clip", "z=  0.02"), quote("eda2.txt", "N04 q missing", "z=  1.85"),
                         quote("eda2.txt", "N08 rollover/10", "z=  0.57"), quote("eda2.txt", "N10 log2(days/15)", "z= -0.10")]},
 "tags": ["research-notes", "logit", "public-table"]})
# M2 face value dead end
write("m02_face_value.json", {
 "kind": "dead_end", "author": A, "round": 1,
 "subtask": "Do the research notes taken at face value, with only the intercept learned from outcomes, beat the running loss rate walk-forward?",
 "result": ("No. Eleven usable notes at face value (N06 left out because add_ons is recorded after the decision), intercept refitted every quarter on the known outcomes. "
            "Dev score -0.21261 against -0.21708 for the incumbent: paired difference +0.00446 with a year-clustered standard error of 0.01670, ahead in 6 of 10 years. "
            "AUC 0.687, but calibration slope 0.443 and expected calibration error 0.123: the notes rank deals usefully and their probabilities are more than twice too extreme."),
 "rationale": "E000004 is the walk-forward evaluation of c01_notes_face_value.py; E000001 is the incumbent on the same dev deals. The paired difference comes from the evaluator's per-deal files (paired.py, paired_1.txt).",
 "refs": ["E000004", "E000001", "file:groups/I/seat-3/c01_notes_face_value.py", "file:groups/I/seat-3/paired_1.txt"],
 "evidence": {"eval_id": "E000004"}, "tags": ["research-notes", "calibration"]})
# M3 leverage by sector group
write("m03_leverage_sectors.json", {
 "kind": "fact", "author": A, "round": 1,
 "subtask": "Does leverage raise the odds of a loss in every sector, or only in the sectors of note N05's sample (industrials, consumer discretionary, energy and materials)?",
 "result": ("Only inside them, as far as 570 outcomes can tell. Logit with leverage split by sector group and the other note signals: inside sectors 1, 4, 6 the coefficient per turn is 0.452 (se 0.167; the note says 0.405), outside 0.019 (0.124). "
            "On log(multiple) the same split gives -0.093 (0.045), t=-2.07 inside and -0.014 (0.036), t=-0.39 outside. Per single sector the slopes are noisy: sector 6 alone shows none."),
 "rationale": "Computed by eda4.py; output in eda4.txt (quotes: the two logit lines and the two OLS lines). eda3.txt holds the per-sector slopes and the interaction form.",
 "refs": ["file:groups/I/seat-3/eda4.py", "file:groups/I/seat-3/eda3.txt"],
 "evidence": {"artifact": REL + "eda4.txt", "command": CMD % ("eda4.py", "eda4.txt"),
              "quotes": [quote("eda4.txt", "lev_cyc", "z="), quote("eda4.txt", "lev_oth", "z="), quote("eda4.txt", "lev_cyc", "t="), quote("eda4.txt", "lev_oth", "t=")]},
 "tags": ["leverage", "N05", "sector"]})
# M4 continuous outcome structure
write("m04_multiple_structure.json", {
 "kind": "fact", "author": A, "round": 1,
 "subtask": "How is the five-year multiple related to the loss indicator: one latent scale with the same coefficients at every threshold, or something else?",
 "result": ("log(multiple) is unimodal and continuous through multiple = 1. A location model with logistic noise fits it better than normal noise (log-likelihood -543.06 against -562.52; Student-t -540.59 with 4.10 degrees of freedom), and its scale 0.346 turns the regression coefficients into loss log-odds close to the binary logit's: syndicate 0.35, GP commitment -0.32, premium 1.40, no request -0.53. "
            "Binary logits of 1[multiple < c] for c from 0.6 to 3.5 give similar coefficients for syndicate breadth (0.23 to 0.43) and for the entry premium, but not for the sponsor quartile: 0.16 to 0.23 per step for c up to 1.15, then 0.55, 0.46, 0.51 for c = 1.35, 1.6, 2.0. Proportional odds holds near multiple = 1 and fails for the sponsor quartile on the upside."),
 "rationale": "Computed by eda5.py; output in eda5.txt. Quotes: the three location-model fits and the threshold rows for c = 1.00 and c = 1.35 (columns lresp, respmiss, lsynd, qstep in that order).",
 "refs": ["file:groups/I/seat-3/eda5.py"],
 "evidence": {"artifact": REL + "eda5.txt", "command": CMD % ("eda5.py", "eda5.txt"),
              "quotes": [quote("eda5.txt", "location model logistic", end="scale 0.346"), quote("eda5.txt", "location model normal", end="scale 0.649"), quote("eda5.txt", "location model t ", end="df=4.10"),
                         quote("eda5.txt", "1.00  0.31", end="0.18(0.10)"), quote("eda5.txt", "1.35  0.50", end="0.55(0.10)")]},
 "tags": ["multiple", "proportional-odds"]})
