# Writes the blackboard message files for A.1 stage r1e2 into msgs2/.
import json, os
S = os.path.dirname(os.path.abspath(__file__))
T = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
os.makedirs(os.path.join(S, "msgs2"), exist_ok=True)
CV = {"artifact": "groups/A/seat-1/cv2.txt", "command": "uv run groups/A/seat-1/cv2.py %s > groups/A/seat-1/cv2.txt" % T}
RT = {"artifact": "groups/A/seat-1/redteam2.txt", "command": "uv run groups/A/seat-1/redteam2.py %s ledger/series/E000003.json ledger/series/E000010.json > groups/A/seat-1/redteam2.txt" % T}
M = []
M.append({"kind": "fact", "author": "A.1", "round": 1,
 "subtask": "Once tanh(a) is added to the five-term model 1,a,b,a^2,a*b, is every one of the six terms still defended by out-of-fold error (is a^2, a*b or b now redundant)?",
 "result": "Every term stays defended. Repeated 10-fold CV, 20 repeats, train.json, out-of-fold MSE (offline fit diagnostic, not an evaluator score): five-term 1.0597; six-term (five + tanh(a)) 1.0194, lower than five-term in 20 of 20 repeats (difference 0.0403, range 0.0360 to 0.0462). Removing one term from the six-term form: without a^2 1.2311 (+0.2117), without a*b 1.9553 (+0.9360), without b 1.5390 (+0.5197); each is worse in all 20 repeats. Replacing a*b by b*tanh(a) in the five-term form gives 1.0897, worse than five-term by 0.0300. Full-sample six-term fit: const +0.000795, a +2.740128, b -0.777365, a^2 +0.302787, a*b +0.904555, tanh(a) -1.175607 (t -4.49), in-sample MSE 0.9927.",
 "rationale": "cv2.py output cv2.txt. Independent replication, in a different harness and seeds, of the tanh out-of-fold gain in M000011 (A.2: -0.0405 over 50 repeats); extends the size test of M000017 from the five-term to the six-term form.",
 "refs": ["M000011", "M000017", "file:groups/A/seat-1/cv2.txt"],
 "evidence": dict(CV, quotes=[
  "form=six = five + tanh(a)     k=6 oof_mse=1.0194 diff_vs_five=-0.0403 diff_vs_six=+0.0000",
  "form=five-term                k=5 oof_mse=1.0597 diff_vs_five=+0.0000 diff_vs_six=+0.0403 (min +0.0360 max +0.0462) repeats_better_than_six=0/20",
  "form=six minus a^2            k=5 oof_mse=1.2311 diff_vs_five=+0.1714 diff_vs_six=+0.2117",
  "form=six minus a*b            k=5 oof_mse=1.9553 diff_vs_five=+0.8957 diff_vs_six=+0.9360",
  "form=six minus b              k=5 oof_mse=1.5390 diff_vs_five=+0.4794 diff_vs_six=+0.5197",
  "form=five, a*b -> b*tanh(a)   k=5 oof_mse=1.0897 diff_vs_five=+0.0300",
  "coefs=+0.000795 +2.740128 -0.777365 +0.302787 +0.904555 -1.175607 last_t=-4.49"]),
 "tags": ["cross-validation", "six-term", "tanh", "model-size"]})
M.append({"kind": "dead_end", "author": "A.1", "round": 1,
 "subtask": "Does a seventh term (c, b^2, a^3, sin(a), b*tanh(a), c*tanh(a)) or a tuned tanh scale lower out-of-fold error below five-term + tanh(a)?",
 "result": "No seventh term is defended. Repeated 10-fold CV, 20 repeats, out-of-fold MSE relative to six-term 1.0194 (offline diagnostic): + c +0.0023, + b^2 +0.0039, + a^3 +0.0111, + sin(a) +0.0072, + c*tanh(a) +0.0033, each worse in 20 of 20 repeats. + b*tanh(a) -0.0019, better in 15 of 20 repeats with range -0.0071 to +0.0063, i.e. the sign is not stable across partitions; not built. Shape of the saturating term is not identifiable from 500 rows: replacing tanh(a) by a/(1+|a|) changes out-of-fold MSE by +0.0001 (range -0.0011 to +0.0011), tanh(1.5a) by +0.0002, tanh(0.75a) +0.0010, tanh(2a) +0.0014, tanh(0.5a) +0.0029, tanh(3a) +0.0036. Scale 1 was kept; no scale was tuned into a candidate.",
 "rationale": "cv2.py output cv2.txt. Once tanh(a) is in, the a^3 and sin(a) terms of M000011 add nothing, consistent with their held-out-tail failure in M000013; c stays null as in M000019.",
 "refs": ["M000011", "M000013", "M000019", "file:groups/A/seat-1/cv2.txt"],
 "evidence": dict(CV, quotes=[
  "form=six + c                  k=7 oof_mse=1.0217 diff_vs_five=-0.0380 diff_vs_six=+0.0023 (min +0.0007 max +0.0054) repeats_better_than_six=0/20",
  "form=six + b^2                k=7 oof_mse=1.0232 diff_vs_five=-0.0364 diff_vs_six=+0.0039 (min +0.0003 max +0.0096) repeats_better_than_six=0/20",
  "form=six + a^3                k=7 oof_mse=1.0305 diff_vs_five=-0.0292 diff_vs_six=+0.0111 (min +0.0067 max +0.0203) repeats_better_than_six=0/20",
  "form=six + sin(a)             k=7 oof_mse=1.0266 diff_vs_five=-0.0331 diff_vs_six=+0.0072 (min +0.0038 max +0.0138) repeats_better_than_six=0/20",
  "form=six + b*tanh(a)          k=7 oof_mse=1.0175 diff_vs_five=-0.0422 diff_vs_six=-0.0019 (min -0.0071 max +0.0063) repeats_better_than_six=15/20",
  "form=five + a/(1+|a|)         k=6 oof_mse=1.0194 diff_vs_five=-0.0402 diff_vs_six=+0.0001 (min -0.0011 max +0.0011) repeats_better_than_six=8/20",
  "form=five + tanh(1.5a)        k=6 oof_mse=1.0195 diff_vs_five=-0.0401 diff_vs_six=+0.0002 (min -0.0009 max +0.0011) repeats_better_than_six=8/20",
  "form=five + tanh(3a)          k=6 oof_mse=1.0230 diff_vs_five=-0.0367 diff_vs_six=+0.0036 (min +0.0013 max +0.0057) repeats_better_than_six=0/20"]),
 "tags": ["seventh-term", "overfit", "tanh-scale", "identifiability"]})
M.append({"kind": "fact", "author": "A.1", "round": 1,
 "subtask": "Red-team: does the tanh(a) term, fitted with tail or corner rows removed, predict those removed rows better than the five-term model, and is its coefficient stable across subsets?",
 "result": "Offline diagnostics on train.json (not scores); each fit never saw the rows it predicts. Held out |a|>2 or |b|>2 (43 rows): five-term MSE 1.3408, six-term 0.9923, difference -0.3485 (paired se 0.2607, six better on 22 of 43 rows). Held out |a|>2 (28 rows): 1.4507 vs 0.9991 (-0.4516, se 0.3885), the same numbers as A.2 reported. Held out |a|>1.5 (85 rows): 1.5577 vs 1.0806 (-0.4770, se 0.1755, six better on 55 of 85). Held out the 9 corner rows |a|>2 and |b|>1: 3.1575 vs 1.9682 (-1.1893, se 0.5943). Held out |b|>2 (16 rows): 0.8381 vs 0.9383, six-term worse by +0.1002 (se 0.1322). tanh coefficient: all rows -1.1756, core rows only -1.3034, without the 9 corner rows -0.9464, random halves -0.9710 and -1.3006. With tanh(a) in the model the a*b coefficient is +0.9046 on all rows and +0.9780 on core rows, so the core-versus-all shift in a*b seen in the five-term fit remains.",
 "rationale": "cv2.py sections X4 and X5, output cv2.txt. Replicates the held-out-tail figures of M000014 and adds four other held-out regions; the a*b comparison follows up the coefficient shift reported in M000023.",
 "refs": ["M000014", "M000023", "file:groups/A/seat-1/cv2.txt"],
 "evidence": dict(CV, quotes=[
  "n_held= 43 five_mse=1.3408 six_mse=0.9923 diff=-0.3485 paired_se=0.2607 rows_six_better=22 tanh_coef_on_kept=-1.3034",
  "n_held= 28 five_mse=1.4507 six_mse=0.9991 diff=-0.4516 paired_se=0.3885 rows_six_better=14 tanh_coef_on_kept=-1.3265",
  "n_held= 16 five_mse=0.8381 six_mse=0.9383 diff=+0.1002 paired_se=0.1322 rows_six_better=6 tanh_coef_on_kept=-1.2403",
  "n_held=  9 five_mse=3.1575 six_mse=1.9682 diff=-1.1893 paired_se=0.5943 rows_six_better=7 tanh_coef_on_kept=-0.9464",
  "n_held= 85 five_mse=1.5577 six_mse=1.0806 diff=-0.4770 paired_se=0.1755 rows_six_better=55 tanh_coef_on_kept=-1.3464",
  "n=250 const=+0.0297 a=+2.5889 b=-0.8374 a^2=+0.3182 a*b=+0.9704 tanh=-0.9710",
  "n=250 const=-0.0277 a=+2.8256 b=-0.7361 a^2=+0.2971 a*b=+0.8650 tanh=-1.3006",
  "n=457 const=-0.0051 a=+2.8224 b=-0.7518 a^2=+0.3082 a*b=+0.9780 tanh=-1.3034"]),
 "tags": ["red-team", "tanh", "held-out-tail", "coefficient-stability"]})
M.append({"kind": "result", "author": "A.1", "round": 1,
 "subtask": "Dev score of the six-term surface 1,a,b,a^2,a*b,tanh(a) with no clipping of a (inline constants)",
 "result": "groups/A/seat-1/candidate6.py: y = 0.000795 + 2.740128 a - 0.777365 b + 0.302787 a^2 + 0.904555 a*b - 1.175607 tanh(a). Lint clean, health ok, 500 units. Dev is the fitting data, so the score is in-sample. The evaluator flags it as a behaviour twin (correlation 1.0) of A.2's clipped version E000006: on the dev rows the clip is inactive, and the two files differ only in dropping the two clip constants (tanh is bounded, so the clip can move a prediction only by the small distance between tanh at the clip edge and its limit). Same-seat five-term reference is E000003.",
 "rationale": "Scored as E000010. Same form as A.2's E000006 / M000016 minus the clip; compared with the five-term candidate E000003.",
 "refs": ["E000010", "E000006", "M000016", "E000003"], "evidence": {"eval_id": "E000010"}, "tags": ["six-term", "tanh", "dev"]})
M.append({"kind": "fact", "author": "A.1", "round": 1,
 "subtask": "Red-team: where do the per-row dev errors of the six-term (tanh) candidate improve on the five-term candidate - core rows or the few corner rows?",
 "result": "Per-row squared errors from the evaluator unit files of E000003 (five-term) and E000010 (six-term); dev rows are the fitting rows, so in-sample. All 500 rows: 1.0332 vs 0.9927, gain 0.0405 with se over rows 0.0182; six-term is better on 265 of 500 rows. Core (|a|<=2 and |b|<=2, 457 rows): 1.0377 vs 1.0051, gain 0.0325 (se 0.0150), 73.5% of the total gain. Tail (43 rows): 0.9857 vs 0.8609, gain 0.1248 (se 0.1402), 26.5%. The 9 corner rows (|a|>2 and |b|>1): 2.3421 vs 1.4185, gain 0.9236 (se 0.4720), 41.1% of the total gain from 1.8% of rows. |a|<=1 (337 rows): gain 0.0369 (se 0.0189), 61.4%. 1<|a|<=2 (135 rows): gain 0.0166 (se 0.0207). The overall gain is about 2.2 row-level standard errors.",
 "rationale": "redteam2.py output redteam2.txt, using unit scores of E000003 and E000010. Same regions as the five-term versus linear comparison in M000023.",
 "refs": ["E000003", "E000010", "M000023", "file:groups/A/seat-1/redteam2.txt"],
 "evidence": dict(RT, quotes=[
  "n=500 mse_five=1.0332 mse_six=0.9927 gain=+0.0405 se_over_rows=0.0182 rows_six_better=265 share_of_total_gain=1.000",
  "n=457 mse_five=1.0377 mse_six=1.0051 gain=+0.0325 se_over_rows=0.0150 rows_six_better=244 share_of_total_gain=0.735",
  "n= 43 mse_five=0.9857 mse_six=0.8609 gain=+0.1248 se_over_rows=0.1402 rows_six_better=21 share_of_total_gain=0.265",
  "n=  9 mse_five=2.3421 mse_six=1.4185 gain=+0.9236 se_over_rows=0.4720 rows_six_better=7 share_of_total_gain=0.411",
  "n=337 mse_five=1.0673 mse_six=1.0304 gain=+0.0369 se_over_rows=0.0189 rows_six_better=180 share_of_total_gain=0.614",
  "n=135 mse_five=0.9382 mse_six=0.9217 gain=+0.0166 se_over_rows=0.0207 rows_six_better=71 share_of_total_gain=0.111"]),
 "tags": ["red-team", "corners", "tanh", "per-row"]})
M.append({"kind": "result", "author": "A.1", "round": 1,
 "subtask": "Selection-split look for the unclipped six-term surface 1,a,b,a^2,a*b,tanh(a) versus the five-term and clipped-tanh finalists",
 "result": "Finalist: the same candidate as E000010 (cand 9f88318e8af7), one selection look in stage r1e2. Health ok, 400 units. The coarse score falls in the same bucket as the five-term finalist E000008 and A.2's clipped-tanh finalist E000007 (bucket step 0.6718), so the selection split does not separate the three; run_best_before was already at this bucket. One of two selection looks for the stage used; no change was made in response to it.",
 "rationale": "Scored as E000011 on selection; E000010 is the same candidate on dev; E000008 and E000007 are the earlier finalists in the same bucket.",
 "refs": ["E000011", "E000010", "E000008", "E000007"], "evidence": {"eval_id": "E000011"}, "tags": ["finalist", "selection", "six-term"]})
for i, m in enumerate(M, 1):
    json.dump(m, open(os.path.join(S, "msgs2", "m%d.json" % i), "w"), indent=1)
print(len(M))
