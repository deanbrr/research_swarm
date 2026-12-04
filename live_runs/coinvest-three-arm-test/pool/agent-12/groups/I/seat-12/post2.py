import json
msgs = {}
msgs["m09_cv_prior_width"] = {
    "kind": "fact", "author": "I.12", "round": 1,
    "subtask": "With about 530 known outcomes to learn from (the selection-split regime), should the note priors of the logistic model be looser or tighter than in cand_L1.py?",
    "result": "Leave-one-year-out diagnostic scored by the evaluator on the dev deals: fit() keeps the public table and the deals of decision year y are predicted from the outcomes of every other public year (cross-validated, NOT walk-forward; a diagnostic, not a finalist). "
              "Against the run with the cand_L1.py prior sds (E000011): prior sd doubled -0.00181 per deal (year-cluster se 0.00120); prior sd halved +0.00074 (0.00116). "
              "Calibration slope of E000011 is 0.983. Caveat: the prior means were chosen after seeing these outcomes, which flatters tight priors.",
    "rationale": "E000011 is the reference (prior sd x1), E000012 the run with sd x2, E000013 the run with sd x0.5; paired differences computed from the evaluator's per-deal series with pairdiff.py. Extends M000006, which found the same direction walk-forward with 17 to about 390 outcomes.",
    "refs": ["E000011", "E000012", "E000013", "M000006", "file:groups/I/seat-12/cv_sd1.py"],
    "evidence": {"eval_id": "E000011"}, "tags": ["prior-strength", "leave-one-year-out", "diagnostic"]}
msgs["m10_cv_n11"] = {
    "kind": "fact", "author": "I.12", "round": 1,
    "subtask": "Does the deal-to-fund hinge of note N11 help when the model is trained on about 530 outcomes (leave-one-year-out on the public table)?",
    "result": "No. In the leave-one-year-out diagnostic (cross-validated, not walk-forward) removing the hinge changes the score by +0.00038 per deal (year-cluster se 0.00037) against the run that keeps it with prior mean 0.35, sd 0.25.",
    "rationale": "E000014 is the diagnostic without the hinge, E000011 the diagnostic with it. Replicates M000007 (walk-forward ablation, +0.00052) in the data-rich regime.",
    "refs": ["E000014", "E000011", "M000007"],
    "evidence": {"eval_id": "E000014"}, "tags": ["N11", "leave-one-year-out", "diagnostic"]}
msgs["m11_cv_sector"] = {
    "kind": "fact", "author": "I.12", "round": 1,
    "subtask": "Do shrunk sector effects help when the model is trained on about 530 outcomes (leave-one-year-out on the public table)?",
    "result": "Yes, by more than in the walk-forward run: without sector effects the leave-one-year-out diagnostic (cross-validated, not walk-forward) is lower by 0.00164 per deal (year-cluster se 0.00142), lower in 7 of 10 decision years.",
    "rationale": "E000015 is the diagnostic without sector effects, E000011 the diagnostic with them. Extends M000008 (walk-forward ablation, 0.00114).",
    "refs": ["E000015", "E000011", "M000008"],
    "evidence": {"eval_id": "E000015"}, "tags": ["sector", "leave-one-year-out", "diagnostic"]}
msgs["m12_finalist"] = {
    "kind": "result", "author": "I.12", "round": 1,
    "subtask": "Finalist of seat I.12 on the selection split: walk-forward logistic model of loss with priors from discounted research notes",
    "result": "finalist.py: a logistic model of loss refitted at every decision quarter on the outcomes known in `history` (posterior mode, no fit()), nine note features and eight shrunk sector effects, features winsorised, probabilities clipped to [0.02, 0.98]. "
              "Selection split: health gates passed, 480 deals, feedback bit beats_incumbent_by_one_paired_se = true; one selection look used. "
              "The same file on the dev split is E000016 (walk-forward, behaviour twin of E000007). "
              "Not checked: whether the size of the discounts (chosen after seeing the public outcomes) holds on fresh data beyond this one coarse look; drift after year 19; whether log(multiple) could sharpen the estimates.",
    "rationale": "Scored on the selection split as E000017; E000016 is its dev evaluation. The finalist rests on notes N01, N03, N05 (in the sectors of its sample), N07 and N09 at face value and N02 and N12 at half size, used as Gaussian priors of a logistic model that keeps learning from the outcomes known so far, plus shrunk sector effects; N04, N06, N08, N10 and N11 are not used. "
                 "M000001 is the notes-against-data table behind the discounts, M000005 the face-value control, M000004 the leverage split, M000007 the N11 ablation, M000008 the sector ablation, M000002 the first version of the model.",
    "refs": ["E000017", "E000016", "M000001", "M000002", "M000004", "M000005", "M000007", "M000008", "file:groups/I/seat-12/finalist.py"],
    "evidence": {"eval_id": "E000017"}, "tags": ["finalist", "selection", "map-logit", "note-priors"]}
for k, m in msgs.items():
    json.dump(m, open("msgs/%s.json" % k, "w"), indent=1)
    print(k, len(m["result"]), len(m["subtask"]), len(m["rationale"]))
