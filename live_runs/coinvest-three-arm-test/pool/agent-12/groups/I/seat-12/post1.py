import json

def lines(path, prefixes):
    out = []
    for ln in open(path).read().splitlines():
        for p in prefixes:
            if ln.startswith(p):
                out.append(ln.strip())
    return out

q = lines("explore2.txt", ["lrd  ", "lsb  ", "first  ", "prem  ", "roll  ", "ldd  ", "dfr  ", "lgp  "])[:8]
assert len(q) == 8, q
msgs = {}
msgs["m01_notes_vs_data"] = {
    "kind": "fact", "author": "I.12", "round": 1,
    "subtask": "Which of the twelve research notes does the public table (570 known outcomes, years 0-14) support, and at what size?",
    "result": "Multivariate logit of loss on the eleven decision-time note signals, coefficient (se) against the note's log odds ratio: "
              "response_days per doubling 0.099 (0.135) vs 0.405; no request -0.560 (0.223) vs -0.431; syndicate breadth per doubling 0.370 (0.114) vs 0.916; "
              "prior quartile bottom-vs-top 0.544 (0.308) vs 0.788; first-time sponsor +0.241 (0.221) vs -0.357; leverage per turn 0.175 (0.099) vs 0.405; "
              "entry premium per 25% 0.291 (0.104) vs 0.336; rollover per 10 points +0.031 (0.054) vs -0.223; decision window per halving 0.015 (0.151) vs 0.336; "
              "deal-to-fund hinge 0.005 (0.261) vs 0.470; GP commitment per doubling -0.420 (0.114) vs -0.799. "
              "Columns of the quoted lines: coefficient, se, z, note value, (coefficient - note)/se. N06 (add_ons) is recorded after the decision and is not in `current`.",
    "rationale": "Computed by explore2.py on train.npz; output in explore2.txt. In-sample coefficients, not a score.",
    "refs": ["file:groups/I/seat-12/explore2.py"],
    "evidence": {"artifact": "groups/I/seat-12/explore2.txt",
                 "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-12/explore2.py",
                 "quotes": q},
    "tags": ["notes", "logit", "public-table"]}
msgs["m02_L1"] = {
    "kind": "result", "author": "I.12", "round": 1,
    "subtask": "Does a walk-forward MAP logistic model with Gaussian priors centred on discounted research notes beat the running loss rate?",
    "result": "cand_L1.py: logistic model of loss refitted at every quarter on the outcomes known in `history` (no fit()), ten note features plus eight shrunk sector effects. "
              "Prior means: N01, N03, N05 (sectors 1/4/6), N07, N09 at face value; N02 and N12 halved; N05 halved outside its sample sectors; N04 set to 0; N11 at 0.75; N08, N10 left out. "
              "Dev: beats the incumbent's dev evaluation E000001 in 7 of 10 decision years (paired gain per year from +0.100 in year 6 to -0.059 in year 12).",
    "rationale": "Scored as E000004. E000001 is the incumbent on the dev split (host's evaluation), used for the paired by-year comparison computed with pairdiff.py from the evaluator's per-deal series.",
    "refs": ["E000004", "E000001", "file:groups/I/seat-12/cand_L1.py"],
    "evidence": {"eval_id": "E000004"}, "tags": ["map-logit", "note-priors", "walk-forward"]}
msgs["m03_L0"] = {
    "kind": "result", "author": "I.12", "round": 1,
    "subtask": "How much of the dev gain of the note-prior logistic model comes from the prior alone, with no learning of slopes from history?",
    "result": "cand_L0.py: the slopes of cand_L1.py frozen at their prior means, no sector effects, only the intercept learned from history. "
              "Paired difference to the learning version E000004 on dev: -0.00096 per deal (year-cluster se 0.00158). Calibration slope 0.80 against 0.91 for E000004.",
    "rationale": "Scored as E000005; E000004 is the learning version it is compared with.",
    "refs": ["E000005", "E000004", "file:groups/I/seat-12/cand_L0.py"],
    "evidence": {"eval_id": "E000005"}, "tags": ["note-priors", "ablation"]}
msgs["m04_poollev"] = {
    "kind": "dead_end", "author": "I.12", "round": 1,
    "subtask": "Should the leverage effect of note N05 be applied to every sector, or only to the sectors of its sample (industrials, consumer discretionary, energy and materials)?",
    "result": "Pooling leverage into one slope for all sectors (prior 0.405) lowers the dev score: paired difference to the sector-conditional version E000004 is -0.00272 per deal (year-cluster se 0.00128), worse in 6 of 10 years. "
              "In the public table the logit slope of leverage is 0.452 (se 0.167) inside sectors 1/4/6 and 0.019 (se 0.124) outside.",
    "rationale": "E000008 is the pooled run, E000004 the run with separate slopes. Slopes by sector group from explore3.txt.",
    "refs": ["E000008", "E000004", "file:groups/I/seat-12/explore3.txt"],
    "evidence": {"eval_id": "E000008"}, "tags": ["leverage", "N05", "ablation"]}
msgs["m05_face"] = {
    "kind": "dead_end", "author": "I.12", "round": 1,
    "subtask": "Red-team control: does the gain of the note-prior model depend on discounting the notes, or does it survive taking every usable note at face value?",
    "result": "cand_face.py: all eleven decision-time notes at face value as prior means (N02 0.916, N04 -0.357, N05 pooled, N08 -0.223, N10 0.336, N11 0.470, N12 -0.799), same learning, no sector effects. "
              "Paired difference to the discounted version E000004: -0.00751 per deal (year-cluster se 0.00326); calibration slope 0.67. It still scores above the incumbent's dev evaluation E000001, "
              "so most of the gain does not rest on the discounts, which were chosen after looking at the public outcomes.",
    "rationale": "E000010 is the face-value run, E000004 the discounted run, E000001 the incumbent on dev.",
    "refs": ["E000010", "E000004", "E000001", "file:groups/I/seat-12/cand_face.py"],
    "evidence": {"eval_id": "E000010"}, "tags": ["notes", "red-team", "control"]}
msgs["m06_sd2"] = {
    "kind": "dead_end", "author": "I.12", "round": 1,
    "subtask": "Does loosening the note priors (prior sd doubled) help the walk-forward logistic model on the dev split?",
    "result": "No. With every prior sd doubled the paired difference to E000004 is -0.00309 per deal (year-cluster se 0.00186). The dev split starts with 17 known outcomes and ends near 390, so the data alone are too thin there.",
    "rationale": "E000009 is the run with doubled prior sd, E000004 the reference.",
    "refs": ["E000009", "E000004"],
    "evidence": {"eval_id": "E000009"}, "tags": ["prior-strength", "ablation"]}
msgs["m07_nodfr"] = {
    "kind": "fact", "author": "I.12", "round": 1,
    "subtask": "Does the deal-to-fund hinge of note N11 (no effect to 10% of the fund, 1.6x odds per 5 points up to 20%) help on the dev split?",
    "result": "Not measurably. Removing the hinge from cand_L1.py changes the dev score by +0.00052 per deal (year-cluster se 0.00050). In the public table the hinge coefficient is 0.005 (se 0.261) against the note's 0.470; 117 of 570 known deals are above 10% of the fund.",
    "rationale": "E000007 is the run without the hinge, E000004 the run with it (prior mean 0.35, sd 0.25).",
    "refs": ["E000007", "E000004"],
    "evidence": {"eval_id": "E000007"}, "tags": ["N11", "ablation"]}
msgs["m08_nosec"] = {
    "kind": "fact", "author": "I.12", "round": 1,
    "subtask": "Do shrunk sector effects (prior sd 0.25 on the log odds) add to the note-prior logistic model on the dev split?",
    "result": "A little. Without sector effects the dev score is lower by 0.00114 per deal (year-cluster se 0.00073), lower in 9 of 10 years. In the public table the sector block has p=0.0586 in the logit of loss and p=0.0044 in a regression of log(multiple).",
    "rationale": "E000006 is the run without sector effects, E000004 the run with them. Sector tests from explore3.txt and explore4.txt.",
    "refs": ["E000006", "E000004", "file:groups/I/seat-12/explore3.txt", "file:groups/I/seat-12/explore4.txt"],
    "evidence": {"eval_id": "E000006"}, "tags": ["sector", "ablation"]}
for k, m in msgs.items():
    json.dump(m, open("msgs/%s.json" % k, "w"), indent=1)
    print(k, len(m["result"]), len(m["subtask"]))
