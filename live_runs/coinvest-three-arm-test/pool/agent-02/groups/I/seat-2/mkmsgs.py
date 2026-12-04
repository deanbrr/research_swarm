"""Builds the remaining blackboard messages; every artifact quote is checked to be verbatim before the file is written."""
import json
ART = "groups/I/seat-2/"
CMD = "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-2/%s > groups/I/seat-2/%s"


def lines(name):
    return [l.strip() for l in open(name, encoding="utf-8").read().splitlines()]


def pick(name, *nums):
    ls = open(name, encoding="utf-8").read().splitlines()
    return [ls[n - 1].strip() for n in nums]


def check(name, quotes):
    text = open(name, encoding="utf-8").read()
    for q in quotes:
        assert q in text, (name, q)
        assert 6 <= len(q) <= 300, (len(q), q)
    return quotes


msgs = {}
q2 = check("explore2.txt", pick("explore2.txt", 65, 66, 67, 71, 72, 74, 75, 76))
msgs["08"] = {"kind": "fact", "author": "I.2", "round": 1,
 "subtask": "Which of the research notes N01-N12 hold on the public table (decision years 0-14, 570 known outcomes) when their signals are fitted jointly in one logit of the loss?",
 "result": "Joint logit of the eleven notes usable at decision time (N06, add-ons, is known only after the decision). Log-odds per unit of each note's own scale, se, and the note's claim in brackets: N01 response time per doubling +0.099 se 0.135 [+0.405]; N09 no request -0.560 se 0.223 [-0.431]; N02 syndicate per doubling +0.370 se 0.114 [+0.916]; N07 price premium per 25% +0.291 se 0.104 [+0.336]; N08 rollover per 10 points +0.031 se 0.054 [-0.223]; N10 window per halving +0.015 se 0.151 [+0.336]; N11 fund-share hinge per 5 points +0.005 se 0.261 [+0.470]; N12 GP commitment per doubling -0.420 se 0.114 [-0.799]. LR against the constant 62.99 on 12 df. At about the stated size: N07, N09. Stated direction at about half the size or less: N02, N12, N01. Not visible: N08, N11, and N10, which is +0.232 (se 0.120) alone and vanishes beside response time and syndicate breadth (its correlations with them are 0.44 and 0.37).",
 "rationale": "Computed by explore2.py on train.npz; output in explore2.txt (block 'all usable notes jointly').",
 "evidence": {"artifact": ART + "explore2.txt", "command": CMD % ("explore2.py", "explore2.txt"), "quotes": q2},
 "tags": ["research-notes", "public-table", "logit"]}

q3 = check("explore2.txt", pick("explore2.txt", 18, 19, 20, 21, 24, 28))
msgs["09"] = {"kind": "fact", "author": "I.2", "round": 1,
 "subtask": "What shape does the previous-fund quartile have on the public table: equal steps (N03), a bottom-quartile step (field notes), and are first-time sponsors safer (N04)?",
 "result": "Neither a bottom step nor safer first-timers. Logit of the loss on quartile dummies, years 0-14, against the top quartile: quartile 2 +0.546 (se 0.326), quartile 3 +0.869 (se 0.311), quartile 4 +0.653 (se 0.324), no previous fund +0.911 (se 0.298). A bottom-quartile indicator alone (with the missing indicator) is +0.146 (se 0.247); a top-quartile indicator alone is -0.700 (se 0.271). Loss rates by quartile 1..4: 0.194, 0.294, 0.365, 0.317; no previous fund 0.375. The break is between the top quartile and the rest; sponsors without a previous fund lose at least as often as established ones, against the 0.7 odds of N04.",
 "rationale": "Computed by explore2.py on train.npz; output in explore2.txt (blocks 'quartile dummies vs q1', 'bottom step', 'top step'). Loss rates by level are in explore1.txt.",
 "evidence": {"artifact": ART + "explore2.txt", "command": CMD % ("explore2.py", "explore2.txt"), "quotes": q3},
 "tags": ["sponsor-quartile", "N03", "N04", "field-notes"]}

t3 = open("explore3.txt", encoding="utf-8").read()
def find(sub, upto=None):
    for l in t3.splitlines():
        if sub in l:
            s = l.strip()
            if upto is not None:
                s = s[: s.index(upto) + len(upto)]
            return s
    raise KeyError(sub)
q4 = check("explore3.txt", [find("deals with at least 1 known sponsor outcome"), find("shrunk sponsor loss rate (prior weight  4)"), find("shrunk sponsor loss rate (prior weight 24)"),
                            find("shrunk sponsor RESIDUAL record (prior weight 24)"), find("sponsors: 17 corr"), find("sum of squared standardised residual totals", "81.2")])
msgs["10"] = {"kind": "dead_end", "author": "I.2", "round": 1,
 "subtask": "Does a sponsor's own record of known losses (shrunk to the pooled rate, as the variance-components literature suggests) predict its next deal's loss on the public table?",
 "result": "No. For the 570 deals of years 0-14, the sponsor's loss rate among its outcomes already known at the decision (211 deals have at least one, 132 at least three), shrunk to 0.31 with prior weights 4 to 48 and added to the eight-term logit: coefficient per 10 points -0.082 (z -0.46) at weight 4, -0.044 (z -0.07) at weight 24. The same record built from residuals of the model: +0.252 (z +0.39) at weight 24. Sponsor loss rates in years 0-9 against years 10-14, 17 sponsors with at least three known deals in each: correlation -0.024. Over-dispersion of sponsor totals: 81.2 against about 68 expected without a sponsor effect, 68 sponsors. The record carries nothing measurable here, which agrees with a sponsor share of deal outcomes of a few percent; the previous-fund quartile, not the realised record, is what separates sponsors.",
 "rationale": "Computed by explore3.py on train.npz; output in explore3.txt (block 'sponsor record known at decision time'). No candidate with a sponsor-record term was scored.",
 "evidence": {"artifact": ART + "explore3.txt", "command": CMD % ("explore3.py", "explore3.txt"), "quotes": q4},
 "tags": ["sponsor-record", "variance-components", "field-notes"]}

q5 = check("explore3.txt", [find("sum z^2", "15 years"), find("lag-1 autocorrelation of yearly z"), find("corr(yearly z, year mean leverage)"), find("corr(yearly z, year mean sector multiple)"), find("corr(yearly z, year mean entry multiple)")])
msgs["11"] = {"kind": "dead_end", "author": "I.2", "round": 1,
 "subtask": "Can the loss rate of a decision year be shifted by the year's credit-cycle level (year-mean leverage, year-mean sector multiple), as the leverage literature suggests?",
 "result": "Not on 15 known years. Yearly residuals of the eight-term logit (observed minus expected losses, standardised): sum of squares 24.64 on 15 years, so the year matters (best year sd about 0.3 on the log-odds), but the residuals do not follow the level of the year: correlation +0.232 with the year's mean leverage, -0.367 with its mean sector multiple and -0.418 with its mean entry multiple (expensive years lost less, the opposite of the buy-high reading). Lag-1 autocorrelation of the yearly residuals -0.465, and outcomes arrive five years late, so nothing about the current year is knowable from the last one either. No year-level term went into any candidate.",
 "rationale": "Computed by explore3.py on train.npz; output in explore3.txt (block 'year effect').",
 "evidence": {"artifact": ART + "explore3.txt", "command": CMD % ("explore3.py", "explore3.txt"), "quotes": q5},
 "tags": ["year-effect", "credit-cycle", "field-notes"]}

msgs["12"] = {"kind": "result", "author": "I.2", "round": 1,
 "subtask": "How does the Bayesian logit score on dev when it keeps only the notes that survived the public-table check (N01, N02, N03, N04 at zero, N05 in cyclical sectors, N07, N09, N12) plus sector effects and sponsor deal flow?",
 "result": "Dev -0.18838 (se 0.00879), AUC 0.7168, calibration slope 1.075. Paired against the model with all weighted notes, sectors and pace (E000010): +0.00582, se 0.00193 from yearly sums (t +3.02); years 5-9 +0.00734, years 10-14 +0.00414, years 12, 13, 14: -0.0004, -0.0006, +0.0008. Paired against the incumbent: +0.02869, se 0.01411 (t +2.03). Changes from E000010: N08, N10, N11, leverage outside cyclical sectors and the quartile-4 step removed; N07 at the note's size (+0.336) instead of zero; quartile linear at +0.60. These choices were made on the public table, which contains the dev outcomes, so this gain is partly in-sample; it is gone once about 300 outcomes are known.",
 "rationale": "E000011 is cand_e8_survivors.py; E000010 the model before pruning; E000002 the incumbent on dev. M000008 and M000009 are the public-table checks behind the pruning.",
 "refs": ["E000011", "E000010", "E000002"], "evidence": {"eval_id": "E000011"}, "tags": ["pruning", "priors", "in-sample-caution"]}

msgs["13"] = {"kind": "dead_end", "author": "I.2", "round": 1,
 "subtask": "Is leverage better entered for all sectors, as note N05 states it, or only inside the cyclical sectors of its sample (industrials, consumer discretionary, energy and materials)?",
 "result": "Pooled leverage is worse. Same model as E000011 with one leverage term for all sectors (prior +0.405, sd 0.20) in place of leverage inside sectors 1, 4, 6: dev -0.19136 (se 0.00867), AUC 0.7030. Paired against E000011: -0.00298, se 0.00136 from yearly sums (t -2.19); years 5-9 -0.00321, years 10-14 -0.00272; lower in 6 of 10 decision years. On the public table the leverage slope is +0.497 (se 0.158) per turn inside sectors 1, 4, 6 and +0.110 (se 0.114) elsewhere. The reading taken from the field notes (turns of leverage count inside the cyclical sectors only) holds walk-forward.",
 "rationale": "E000013 is cand_e10_levpooled.py; E000011 the same model with the cyclical-only term. Slopes are in explore2.txt (block 'N05 by sector group').",
 "refs": ["E000013", "E000011"], "evidence": {"eval_id": "E000013"}, "tags": ["leverage", "N05", "field-notes", "red-team"]}

msgs["14"] = {"kind": "dead_end", "author": "I.2", "round": 1,
 "subtask": "Does note N11 (deal size above 10% of the sponsor's fund, odds 1.6 per further 5 points up to 20%) hold walk-forward on dev?",
 "result": "No. The hinge of N11 with its stated size as prior (+0.470, sd 0.235) added to E000011: dev -0.18939 (se 0.00900). Paired against E000011: -0.00100, se 0.00067 from yearly sums (t -1.51); lower in 6 of 10 decision years. On the public table the hinge is +0.005 (se 0.261) in the joint logit and the loss rate is 0.333 for the 21 deals between 15% and 20% of the fund and 0.250 for the 8 above 20%, against 0.314 overall; only 117 of 570 deals are above 10%.",
 "rationale": "E000014 is cand_e11_fundshare.py; E000011 the same model without the hinge. Public-table figures are in explore2.txt (blocks 'all usable notes jointly' and 'deal_to_fund_ratio bands').",
 "refs": ["E000014", "E000011"], "evidence": {"eval_id": "E000014"}, "tags": ["fund-share", "N11", "red-team"]}

msgs["15"] = {"kind": "result", "author": "I.2", "round": 1,
 "subtask": "What does blending the model's probability with the incumbent's running loss rate (weight 0.85 on the model) do to the dev score and to the paired test against the incumbent?",
 "result": "It gives up a little mean and steadies the paired difference. E000011 blended as p = rate + 0.85 (p - rate): dev -0.18977 (se 0.00888). Paired against E000011: -0.00139, se 0.00205 from yearly sums (t -0.68); years 5-9 -0.00395, years 10-14 +0.00143. Paired against the incumbent: +0.02731, se 0.01209 (t +2.26), where E000011 has +0.02869, se 0.01411 (t +2.03). Calibration slope from the per-deal scores, unblended: 1.571 (se 0.288) in years 5-9, 0.874 (se 0.234) in years 10-14, 0.820 (se 0.291) in years 12-14; blended: 1.050 in years 10-14, 0.989 in years 12-14. The later years, with 300 or more outcomes known, are the nearer to the selection split, which starts with 577.",
 "rationale": "E000012 is cand_e9_blend85.py; E000011 the same model unblended; E000002 the incumbent on dev. Slopes by block are in calib.txt of this seat (calib.py over the evaluator's per-deal series).",
 "refs": ["E000012", "E000011", "E000002"], "evidence": {"eval_id": "E000012"}, "tags": ["blend", "calibration", "paired-test"]}

for k, m in msgs.items():
    assert len(m["subtask"]) <= 300, (k, len(m["subtask"]))
    assert len(m["result"]) <= 2400, (k, len(m["result"]))
    assert len(m["rationale"]) <= 1500, (k, len(m["rationale"]))
    json.dump(m, open("msg_%s.json" % k, "w", encoding="utf-8"), indent=1)
    print("wrote msg_%s.json" % k, m["kind"], len(m["subtask"]), len(m["result"]))
