# Writes the blackboard message files for A.1 stage r1e1 into msgs/.
import json, os
S = os.path.dirname(os.path.abspath(__file__))
T = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
os.makedirs(os.path.join(S, "msgs"), exist_ok=True)
CV = {"artifact": "groups/A/seat-1/cv.txt", "command": "uv run groups/A/seat-1/cv.py %s > groups/A/seat-1/cv.txt" % T}
M = []
M.append({"kind": "fact", "author": "A.1", "round": 1,
 "subtask": "Which polynomial terms in a, b, c survive repeated 10-fold cross-validation on train.json (mean, linear, a*b, a^2, c, b^2, full quadratic)?",
 "result": "Repeated 10-fold CV, 20 repeats, out-of-fold MSE on the 500 train rows (offline fit diagnostic, not an evaluator score). mean only 7.4479; linear a,b 2.1411; a,b,a*b 1.2566; a,b,a^2 1.9723; five-term 1,a,b,a^2,a*b 1.0597 (sd over repeats 0.0050). Removing a*b from five-term costs +0.9126, removing a^2 costs +0.1969; both differences have the same sign in all 20 repeats. Adding terms: + c +0.0020 (range -0.0002..+0.0046), + b^2 +0.0043 (range +0.0002..+0.0103), full 10-parameter quadratic in a,b,c +0.0169 (range +0.0089..+0.0298): none lowers out-of-fold MSE. Five-term OLS on all rows reproduces M000004: const +0.005765, a +2.044261, b -0.779693, a^2 +0.297825, a*b +0.899875, residual sd 1.0216.",
 "rationale": "Computed by cv.py, output cv.txt. Confirms the five-term coefficients of M000004 and tests out-of-fold the no-c finding of M000005.",
 "refs": ["M000004", "M000005", "file:groups/A/seat-1/cv.txt"],
 "evidence": dict(CV, quotes=[
  "coef const=+0.005765 a=+2.044261 b=-0.779693 a^2=+0.297825 a*b=+0.899875 resid_sd=1.0216",
  "form=five-term a,b,a^2,a*b            k= 5 oof_mse=1.0597 sd_over_repeats=0.0050",
  "form=a,b,a*b                          k= 4 oof_mse=1.2566",
  "form=a,b,a^2                          k= 4 oof_mse=1.9723",
  "form=linear a,b                       k= 3 oof_mse=2.1411",
  "form=full quadratic a,b,c (10)        k=10 oof_mse=1.0765 sd_over_repeats=0.0081 diff_vs_five=+0.0169"]),
 "tags": ["cross-validation", "functional-form", "five-term"]})
M.append({"kind": "dead_end", "author": "A.1", "round": 1,
 "subtask": "Does adding c, b^2 or the remaining quadratic terms (c^2, a*c, b*c) to the five-term model 1,a,b,a^2,a*b lower out-of-fold error?",
 "result": "No. In repeated 10-fold CV (20 repeats, train.json, offline diagnostic) out-of-fold MSE is 1.0597 for five-term, 1.0617 with c added (+0.0020), 1.0640 with b^2 added (+0.0043), 1.0765 for the full 10-parameter quadratic in a,b,c (+0.0169, worse in every repeat: min +0.0089). No added term was built into a candidate.",
 "rationale": "Rows of cv.txt produced by cv.py. Out-of-fold counterpart of the in-sample null for c in M000005 and for b^2, c^2, a*c, b*c in M000004.",
 "refs": ["M000004", "M000005", "file:groups/A/seat-1/cv.txt"],
 "evidence": dict(CV, quotes=[
  "form=five-term + c                    k= 6 oof_mse=1.0617 sd_over_repeats=0.0050 diff_vs_five=+0.0020 (min -0.0002 max +0.0046 over repeats)",
  "form=five-term + b^2                  k= 6 oof_mse=1.0640 sd_over_repeats=0.0058 diff_vs_five=+0.0043 (min +0.0002 max +0.0103 over repeats)",
  "form=full quadratic a,b,c (10)        k=10 oof_mse=1.0765 sd_over_repeats=0.0081 diff_vs_five=+0.0169 (min +0.0089 max +0.0298 over repeats)"]),
 "tags": ["noise-feature", "c", "b^2", "overfit"]})
M.append({"kind": "fact", "author": "A.1", "round": 1,
 "subtask": "Is the five-term model 1,a,b,a^2,a*b missing a term that out-of-fold error can detect (a^3)?",
 "result": "Yes, one: adding a^3 (unclipped, plain OLS) lowers repeated 10-fold out-of-fold MSE from 1.0597 to 1.0256, a difference of -0.0340 that is negative in all 20 repeats (range -0.0402..-0.0290; sd over repeats of either form about 0.005). This is an offline fit diagnostic on train.json, not an evaluator score. A.1 did not build or evaluate an a^3 candidate (that term belongs to the brief of seat A.2); the A.1 candidate is the five-term form. The gain is about 3% of the five-term out-of-fold MSE and is below the selection bucket step of about 0.67.",
 "rationale": "Row of cv.txt from cv.py. Out-of-fold check of the in-sample a^3 term reported in M000007.",
 "refs": ["M000007", "file:groups/A/seat-1/cv.txt"],
 "evidence": dict(CV, quotes=[
  "form=five-term + a^3 (ref, A.2 lane)  k= 6 oof_mse=1.0256 sd_over_repeats=0.0042 diff_vs_five=-0.0340 (min -0.0402 max -0.0290 over repeats)"]),
 "tags": ["cubic", "cross-validation", "functional-form"]})
M.append({"kind": "result", "author": "A.1", "round": 1,
 "subtask": "What does the five-term surface 1,a,b,a^2,a*b with OLS constants score on the dev split (train.json, in-sample)?",
 "result": "Candidate groups/A/seat-1/candidate.py: y = 0.005765 + 2.044261 a - 0.779693 b + 0.297825 a^2 + 0.899875 a*b, c unused. Lint clean, valid, health ok. Dev is the fitting data, so this evaluation is in-sample; the out-of-fold diagnostic for the same form is in cv.txt.",
 "rationale": "Scored as E000003. Constants are the fit that reproduces M000004.",
 "refs": ["E000003", "M000004"], "evidence": {"eval_id": "E000003"}, "tags": ["five-term", "dev"]})
M.append({"kind": "result", "author": "A.1", "round": 1,
 "subtask": "What does a plain linear model in a and b score on the dev split (reference for the gain from a^2 and a*b)?",
 "result": "Reference candidate groups/A/seat-1/cand_linear.py: y = 0.318753 + 2.090563 a - 0.771193 b. Valid, health ok, in-sample on dev. Evaluated only to obtain per-row errors for the red-team comparison with the five-term candidate (E000003); not a finalist.",
 "rationale": "Scored as E000004. Compared row by row against E000003.",
 "refs": ["E000004", "E000003"], "evidence": {"eval_id": "E000004"}, "tags": ["linear", "reference", "dev"]})
M.append({"kind": "fact", "author": "A.1", "round": 1,
 "subtask": "Are the a*b and a^2 terms of the five-term model carried only by the few tail and corner rows (|a|>2 or |b|>2)?",
 "result": "No. Refit on the 457 rows with |a|<=2 and |b|<=2: a^2 +0.3205 (se 0.0500), a*b +0.9855 (se 0.0594), a +1.9532, b -0.7403, versus all 500 rows a^2 +0.2978, a*b +0.8999, a +2.0443, b -0.7797. The a*b coefficient is 0.086 larger without the tails (about 1.4 core standard errors). The 43 removed rows, predicted by fits that never saw them: five-term MSE 1.3408, linear MSE 5.6566 (all-row five-term fit on the same rows: 0.9857). Per-row dev squared errors from the evaluator unit files (five-term E000003 vs linear E000004): core 457 rows linear 1.8039 vs five-term 1.0377, 65.6% of the total gain; tail 43 rows 5.2585 vs 0.9857, 34.4% of the gain; corner (|a|>2 and |b|>1) 9 rows 9.1354 vs 2.3421, 11.5% of the gain; inner (|a|<=1 and |b|<=1) 247 rows 1.1811 vs 1.0469, 6.2% of the gain. The five-term error on the 9 corner rows (2.3421) is about twice its error elsewhere.",
 "rationale": "redteam.py output redteam.txt, using per-unit scores of E000003 (five-term) and E000004 (linear). Tests the corner-support concern raised in M000008.",
 "refs": ["E000003", "E000004", "M000008", "file:groups/A/seat-1/redteam.txt"],
 "evidence": {"artifact": "groups/A/seat-1/redteam.txt",
  "command": "uv run groups/A/seat-1/redteam.py %s ledger/series/E000003.json ledger/series/E000004.json > groups/A/seat-1/redteam.txt" % T,
  "quotes": [
   "n=457 const=-0.0132(se 0.0628) a=+1.9532(se 0.0529) b=-0.7403(se 0.0575) a^2=+0.3205(se 0.0500) a*b=+0.9855(se 0.0594)",
   "five-term mse=1.3408 linear mse=5.6566 ; same rows under all-row five-term fit mse=0.9857",
   "n=457 mse_linear=1.8039 mse_five=1.0377 gain=0.7663 share_of_total_gain=0.656",
   "n= 43 mse_linear=5.2585 mse_five=0.9857 gain=4.2728 share_of_total_gain=0.344",
   "n=  9 mse_linear=9.1354 mse_five=2.3421 gain=6.7932 share_of_total_gain=0.115",
   "n=247 mse_linear=1.1811 mse_five=1.0469 gain=0.1342 share_of_total_gain=0.062"]},
 "tags": ["red-team", "corners", "interaction", "support"]})
M.append({"kind": "result", "author": "A.1", "round": 1,
 "subtask": "Does the five-term surface 1,a,b,a^2,a*b improve on the mean baseline 58928fec40af on the selection split?",
 "result": "Finalist: the same candidate as E000003 (cand b085845745b4), one selection look. The evaluator reply reports health ok and beats_incumbent_by_one_paired_se true. Selection scores are bucketed (step about 0.67), so this look cannot rank it against near-equal polynomial variants. One of two selection looks used.",
 "rationale": "Scored as E000008 on selection; E000003 is the same candidate on dev.",
 "refs": ["E000008", "E000003"], "evidence": {"eval_id": "E000008"}, "tags": ["finalist", "selection", "five-term"]})
for i, m in enumerate(M, 1):
    json.dump(m, open(os.path.join(S, "msgs", "m%d.json" % i), "w"), indent=1)
print(len(M))
