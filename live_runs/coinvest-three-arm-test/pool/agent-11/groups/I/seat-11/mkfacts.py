import json

def lines(path):
    return open(path, encoding="utf-8").read().split("\n")

def pick(path, starts):
    out = []
    for st in starts:
        hit = [l for l in lines(path) if l.startswith(st)]
        assert len(hit) >= 1, (path, st)
        out.append(hit[-1] if st.startswith("sd ") or st.startswith("fixed") else hit[0])
    return out

UV = "uv run --no-project --python 3.12 --with numpy --with scipy python -B "
DATA = " <problem>/data/public/train.npz"

a = {"kind": "fact", "author": "I.11", "round": 1,
     "subtask": "Which of the research notes hold on the 570 known outcomes of the public table, and at what size against the stated odds ratio?",
     "result": ("Joint logistic regression of loss on the eleven usable note signals, each on its note's scale (slope, standard error, then the note's stated log odds ratio). "
                "Hold near the stated size: N07 entry premium +0.290 (0.104) against +0.336; N03 prior quartile +0.558 (0.308) against +0.788; N09 no request -0.556 (0.223) against -0.431. "
                "Right sign at about half or less: N02 syndicate +0.369 (0.113) against +0.916; N12 GP commitment -0.423 (0.113) against -0.799; N05 leverage +0.180 (0.099) against +0.405; N01 response days +0.118 (0.134) against +0.405. "
                "Not visible: N08 rollover +0.032 (0.055) against -0.223; N10 decision window -0.006 (0.150) against +0.336 (alone it is +0.232 (0.120): it is correlated +0.454 with N01 and +0.344 with N02); N11 deal share of fund -0.020 (0.260) against +0.470. "
                "Wrong sign: N04 first-time sponsors +0.532 (0.276) against the top quartile, where the note says -0.357 against established sponsors (loss rate 0.375 first-time, 0.293 established). "
                "N06 is not usable: add_ons is recorded after the decision. Likelihood ratio of the joint model 61.54 on 11 df. "
                "Of 25 other decision-time fields tested on the residual of log multiple, none passes a Bonferroni threshold (smallest p: sector 0.0084)."),
     "rationale": "audit2.py fits the joint model (output audit2.txt); audit1.txt holds the one-signal fits and the two halves; audit4.txt the test of the remaining fields.",
     "refs": ["file:groups/I/seat-11/audit2.txt", "file:groups/I/seat-11/audit1.txt", "file:groups/I/seat-11/audit4.txt"],
     "evidence": {"artifact": "groups/I/seat-11/audit2.txt", "command": UV + "audit2.py" + DATA,
                  "quotes": pick("audit2.txt", ["N01 ", "N02 ", "N04 ", "N07 ", "N08 ", "N10 ", "N11 ", "N12 "])},
     "tags": ["notes", "public-table", "audit"]}
json.dump(a, open("msgs/f1.json", "w", encoding="utf-8"), indent=1)

b = {"kind": "fact", "author": "I.11", "round": 1,
     "subtask": "With 570 outcomes known, how wide should the prior around the haircut note slopes be, and which box, if the slopes are refitted from history?",
     "result": ("A model-based risk, not a score: the expected squared error of a design's probabilities against the true ones (x 1e4), averaged over the 773 public deals and over the posterior of the logistic model given the 570 outcomes, for six beliefs s0 about how far the haircut schedule may be off (0.03 to 0.25 log odds per standard deviation of a signal). "
                "Regret against the best design under each belief: fixed haircut slopes 0.00, 4.08, 11.76, 21.03, 36.12, 51.33; prior sd 0.10 with the box from zero to the note's face value 10.56, 5.06, 1.03, 0.74, 3.90, 8.75; prior sd 0.15 with the box from zero to the haircut slope 17.68, 11.16, 5.75, 4.14, 5.55, 8.67; prior sd 0.075 with the face-value box 5.08, 1.61, 0.06, 1.81, 7.65, 14.82. "
                "Fixed slopes are best only if the schedule is nearly exact (s0 0.03); for s0 from 0.05 to 0.15 the sd 0.10 face-value box stays within 5.06 (0.0005 in Brier units) of the best. The analysis describes the state at the first quarter after year 19 and assumes a normal belief; it does not use any held-out outcome."),
     "rationale": "risk.py computes the table (output risk.txt) from the public table with the fitting code of the candidates; slopes.txt lists the slopes each design holds at that state.",
     "refs": ["file:groups/I/seat-11/risk.txt", "file:groups/I/seat-11/slopes.txt"],
     "evidence": {"artifact": "groups/I/seat-11/risk.txt", "command": UV + "risk.py" + DATA,
                  "quotes": pick("risk.txt", ["fixed haircut (E2)", "sd 0.100 box [0,face]", "sd 0.150 box [0,haircut]", "sd 0.075 box [0,face]"])},
     "tags": ["prior-width", "decision-analysis", "not-a-score"]}
json.dump(b, open("msgs/f2.json", "w", encoding="utf-8"), indent=1)
for f in ("msgs/f1.json", "msgs/f2.json"):
    m = json.load(open(f, encoding="utf-8"))
    print(f, len(m["subtask"]), len(m["result"]), len(m["rationale"]), [len(q) for q in m["evidence"]["quotes"]])
    for q in m["evidence"]["quotes"]:
        print("   |%s|" % q)
