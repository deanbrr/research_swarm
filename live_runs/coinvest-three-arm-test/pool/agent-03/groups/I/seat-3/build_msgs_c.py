from post_tools import *
A = "I.3"
write("m13_wf_dev.json", {
 "kind": "result", "author": A, "round": 1,
 "subtask": "What does a binary logit with note-centred priors and sector effects, refitted from history every quarter, score walk-forward on the dev split?",
 "result": ("c10_wf_binary_sector_p2.py, walk-forward on dev years 5 to 14 (17 outcomes known at the first quarter). Against the incumbent on the same deals: paired difference +0.02389, year-clustered se 0.01291, ahead in 7 of 10 years; "
            "behind in y005 (-0.0103), y010 (-0.0103) and y012 (-0.0601), a vintage in which 0.179 of the deals lost although they looked riskier than average. "
            "AUC 0.701. Calibration slope 0.819: still too extreme while outcomes are scarce; the same specification trained on about 530 outcomes has slope 0.955."),
 "rationale": ("E000013 is this evaluation; E000001 is the incumbent on the same deals (paired numbers in paired_all.txt, by year in byyear_final.txt). E000012 is the same specification trained outside the scored year. "
               "M000012 backs the choice of priors, M000010 the sector effects, M000003 the leverage split."),
 "refs": ["E000013", "E000001", "E000012", "M000012", "M000010", "M000003", "file:groups/I/seat-3/paired_all.txt", "file:groups/I/seat-3/byyear_final.txt"],
 "evidence": {"eval_id": "E000013"}, "tags": ["walk-forward", "dev"]})
write("m14_finalist.json", {
 "kind": "result", "author": A, "round": 1,
 "subtask": "Finalist of seat I.3 on the selection split: loss probability from a logistic model whose coefficients start at the research notes and are corrected by the outcomes known so far",
 "result": ("Finalist: c10_wf_binary_sector_p2.py, the candidate of E000013, unchanged. P(loss) = logistic(b0 + x.beta + sector effect) with ten features from nine notes: response days and a no-request flag (N01, N09), syndicate breadth (N02), "
            "sponsor quartile and a first-time flag (N03, N04), leverage split by the sectors of N05's sample, entry premium over the sector median (N07), share of fund above 10% (N11), GP commitment (N12). "
            "Gaussian priors centred on the note values, with sceptical means for the two small-sample notes; sector effects with prior sd 0.3; maximum a posteriori refit at every quarter from the outcomes known in history. "
            "No fit(), no sponsor identity, and nothing recorded after the decision except the loss of resolved deals. Left out on the public table's evidence: N08 rollover and N10 decision window; N06 is not available at decision time. "
            "Selection: health ok, feedback beats_incumbent_by_one_paired_se = true. One of two selection looks used; nothing was changed after the look."),
 "rationale": ("E000015 is the selection evaluation of the finalist; E000013 is the same file walk-forward on dev. "
               "The finalist rests on the note signals that the public table confirms (M000001: syndicate breadth, GP commitment, entry premium, no information request, sponsor quartile; M000003: leverage in N05's sectors), "
               "used as priors that the known outcomes correct (M000012), and on those coefficients staying constant after year 19 (M000009 found no drift in years 0 to 14). "
               "M000010 backs the sector effects. M000005, M000006, M000007 and M000008 are what was tried and left out; M000002 shows the notes alone are too extreme; M000011 is the code and the validation method."),
 "refs": ["E000015", "E000013", "M000001", "M000003", "M000012", "M000009", "M000010", "M000005", "M000006", "M000007", "M000008", "M000002", "M000011", "file:groups/I/seat-3/c10_wf_binary_sector_p2.py"],
 "evidence": {"eval_id": "E000015"}, "tags": ["finalist", "selection"]})
