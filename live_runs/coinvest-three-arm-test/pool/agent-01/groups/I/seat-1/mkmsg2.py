msg("m06_robust_mixture",
    kind="result",
    subtask="Does a robust-mixture prior (tight on a claim until resolved deals contradict it) with one common calibration slope beat the wide-prior refit of the claims?",
    result=("Robust-mixture candidate (RM): per claim a tight prior N(centre, s^2 + 2*0.1^2) with prior weight .8 / .6 / .4 by "
            "provenance and a vague part N(0, .5^2); the posterior weight of the tight part is recomputed every quarter from a "
            "local fit without the claims and its year-clustered variance; all centres share one slope with prior N(1, .3^2); "
            "posterior mode refitted each quarter from resolved history. Paired on dev against the wide-prior refit of the same "
            "cues (tau .25/.35/.5, E000004): +0.00342 per deal, year-clustered se 0.00224, 8 of 10 years. Against the incumbent: "
            "+0.01685, se 0.00978, 7 of 10 years. Against the prior-only model (E000005): -0.00413, se 0.00431 (first five dev "
            "years -0.00954, last five +0.00183). Leave-one-year-out diagnostic (about 530 outcomes, not walk-forward): RM "
            "minus wide refit +0.00129, se 0.00089; RM minus prior-only -0.00101, se 0.00302. Calibration slope 0.84 walk-forward."),
    rationale=("Scored as E000010. E000004 is the wide-prior refit, E000005 the prior-only model, E000001 the incumbent. E000011 "
               "is RM's leave-one-year-out diagnostic, E000008 and E000007 the wide refit's and the prior-only model's. "
               "cmp_rm.txt holds the paired differences from the evaluator's series files. M000003 is the dead end this "
               "replaces; M000005 explains the first-five-years deficit against prior-only."),
    refs=["E000010", "E000004", "E000005", "E000001", "E000011", "E000008", "E000007", "M000003", "M000005",
          F + "cmp_rm.txt", F + "cands/rm_wf.py"],
    evidence={"eval_id": "E000010"},
    tags=["robust mixture", "calibration slope", "walk-forward"])

msg("m07_lev_split",
    kind="result",
    subtask="Note N05 (leverage) was measured in industrials, consumer discretionary and energy and materials only: does leverage get a separate coefficient inside and outside those sectors?",
    result=("Yes. RM with leverage split into a coefficient inside sectors 1, 4, 6 (tight-prior weight .8) and one outside (.6), "
            "against RM with one leverage coefficient, paired on dev walk-forward: +0.00290 per deal, year-clustered se 0.00130, "
            "7 of 10 years. Leave-one-year-out diagnostic (not walk-forward): +0.00184, se 0.00109, 7 of 10 years. On the 570 "
            "resolved deals the leverage slope outside the three sectors is +0.023 (se .101) and the extra slope inside is +0.428 "
            "(year-clustered se .209); the claim is +0.405. Against the incumbent on dev: +0.01975, se 0.01076, 7 of 10 years "
            "(by year: -0.0061 +0.0790 +0.0078 +0.0418 +0.0018 -0.0059 +0.0400 -0.0425 +0.0244 +0.0281). Against the prior-only "
            "model: -0.00123, se 0.00345. AUC 0.678, calibration slope 0.88."),
    rationale=("Scored as E000015. E000010 is RM without the split (M000006). E000014 and E000011 are the leave-one-year-out "
               "diagnostics with and without the split. E000001 is the incumbent, E000005 the prior-only model. explore3.txt has "
               "the in-sample interaction, cmp_final_wf.txt and cmp_ord_split.txt the paired differences."),
    refs=["E000015", "E000010", "E000014", "E000011", "E000001", "E000005", "M000006", F + "explore3.txt",
          F + "cmp_final_wf.txt", F + "cmp_ord_split.txt", F + "cands/rm_split_wf.py"],
    evidence={"eval_id": "E000015"},
    tags=["leverage", "N05", "sector", "relevance"])

msg("m08_ordinal_dead_end",
    kind="dead_end",
    subtask="Does a cumulative-logit (ordinal) likelihood on the realised multiple, instead of the binary loss flag, improve the loss probability?",
    result=("Not measurably. `multiple` does carry cue information beyond the loss flag (within non-loss deals the cues predict "
            "log multiple, F(11,379) = 3.27) and a proportional-odds fit with cuts 0.75, 1, 1.35, 1.8 has 1.5 to 1.7 times smaller "
            "model variance than the binary logit. But in the candidate (cuts at 1.0, 1.35, 1.8; a deviation with sd 0.2 for the upper cuts because the "
            "quartile cue is 0.37 stronger there, bootstrap z 3.9) the paired gain over the binary RM is +0.00124 per deal "
            "walk-forward (year-clustered se 0.00191, 6 of 10 years) and +0.00030 in the leave-one-year-out diagnostic (se "
            "0.00073). About seventy more lines of fitting code for a gain inside the noise: left out of the finalist."),
    rationale=("E000012 is the ordinal RM walk-forward, E000010 the binary RM (M000006). E000013 and E000011 are their "
               "leave-one-year-out diagnostics. explore5.txt has the offline comparison of the two likelihoods, "
               "cmp_ord_split.txt the paired differences."),
    refs=["E000012", "E000010", "E000013", "E000011", "M000006", F + "explore5.txt", F + "cmp_ord_split.txt",
          F + "cands/rm_ord_wf.py"],
    evidence=art("cmp_ord_split.txt", "cmp.py E000012 E000010 ; cmp.py E000013 E000011   (cmp_ord_split.txt holds these and four more pairings)",
                 ["E000012 vs E000010", "E000013 vs E000011"]),
    tags=["ordinal", "multiple", "proportional odds", "dead end"])

msg("m09_weight_replay",
    kind="fact",
    subtask="Do the conflict-adaptive weights of the claims respond to the resolved deals: replayed walk-forward with real outcomes and with loss permuted within year?",
    result=("They respond in the right direction and slowly. Posterior weight of each claim's tight prior at the last quarter of "
            "year 19 (570 resolved), real outcomes against the mean over 40 within-year permutations of loss: price .93 vs .62, "
            "leverage inside N05's sectors .92 vs .71, quartile .92 vs .79, response days .83 vs .69, no request .79 vs .53, "
            "GP commitment .53 vs .29, syndicate .45 vs .19; first-time sponsor .33 vs .45 (the real outcomes contradict that "
            "claim more than noise does); rollover .48 vs .50. With 117 resolved the largest real-minus-permuted gap is +0.28. "
            "No claim loses its tight prior through the weight alone, even with 570 outcomes and even when the outcomes are "
            "noise: a claim of 0.2 to 0.35 per unit is at most about two prior-plus-sampling standard deviations from zero."),
    rationale="Computed by replay_weights.py on the finalist's own functions; output in replay_weights.txt. No score is computed.",
    refs=[F + "replay_weights.txt", F + "replay_weights.py", F + "cands/rm_split_wf.py"],
    evidence=art("replay_weights.txt", "replay_weights.py cands/rm_split_wf.py > replay_weights.txt",
                 ["79      570    0.83", "79      570    0.69", "real-perm       +0.14   +0.26   +0.27"]),
    tags=["commensurate", "robust mixture", "permutation"])

msg("m10_sector_inconclusive",
    kind="dead_end",
    subtask="Do sector main effects (exchangeable, shrunk) add to the claim cues?",
    result=("Not shown. On the 570 resolved deals seven sector dummies added to the claim cues with leverage split give a "
            "likelihood ratio of 13.68 on 7 df (5% point 14.07); business services is the low one (coefficient against the rest "
            "-0.923, year-clustered se .266, picked after looking at eight sectors). In the leave-one-year-out diagnostic an "
            "exchangeable sector effect with sd 0.3 on top of RM with the leverage split gains +0.00172 per deal, year-clustered "
            "se 0.00180, 7 of 10 years (first five dev years +0.00402, last five -0.00081). Below the bar set beforehand (gain of "
            "0.001 with t of 1.5): left out of the finalist."),
    rationale=("E000016 is the leave-one-year-out diagnostic with sector effects, E000014 the one without. explore8.txt has the "
               "likelihood-ratio test, cmp_sector.txt the paired difference."),
    refs=["E000016", "E000014", F + "explore8.txt", F + "cmp_sector.txt", F + "cands/rm_split_sec_loyo.py"],
    evidence=art("cmp_sector.txt", "cmp.py E000016 E000014 > cmp_sector.txt", ["E000016 vs E000014"]),
    tags=["sector", "dead end"])

msg("m11_year_level",
    kind="fact",
    subtask="Is the loss rate of a decision year related to anything known at decision time at the level of the year?",
    result=("No relation is detectable in 15 resolved years. Correlation of the yearly loss rate with the year's number of deals "
            "+0.393, mean price premium -0.425, mean response-days cue +0.381, mean fee terms -0.354, mean entry multiple -0.279, "
            "mean sector median multiple -0.200, mean leverage +0.118, calendar index -0.053; the two-sided 5% point for 15 "
            "points is 0.51. After the claim cues the yearly residuals have sum of z^2 = 25.5 over 15 years (15 expected without a "
            "shared shock), lag-1 autocorrelation -0.469. The year shock is there and nothing at hand predicts it."),
    rationale="Computed by explore7.py (output explore7.txt) and explore3.py (output explore3.txt).",
    refs=[F + "explore7.txt", F + "explore3.txt"],
    evidence=art("explore7.txt", "explore7.py > explore7.txt", ["n_deals  r =", "price    r =", "secmed   r ="]),
    tags=["year shock", "base rate"])

msg("m12_method",
    kind="method",
    subtask="Reusable code: per-quarter penalised logistic refit with claim-centred priors, robust mixture, common slope, and a leave-one-year-out diagnostic mode for the dev split",
    result=("model_template.py is a single-file candidate with a CFG block: centre = claims / zero / prior_only; robust mixture "
            "and common slope; leverage split by N05's sectors; optional cumulative-logit likelihood on the multiple; optional "
            "exchangeable sector effects; mode = wf (history only) or loyo (fit() table minus the scored year: a dev-split "
            "diagnostic of the data-rich regime, about 530 outcomes, never a candidate for a held-out split). build.py writes "
            "the variants into cands/. cmp.py pairs two dev evaluations from the evaluator's series files with a year-clustered "
            "se. dryrun.py replays a candidate over the public table and checks outputs and fallbacks without computing a score."),
    rationale="Code used for every evaluation of this seat (E000004 to E000017).",
    refs=[F + "model_template.py", F + "build.py", F + "cmp.py", F + "dryrun.py"],
    evidence={"artifact": REL + "model_template.py"},
    tags=["method", "penalised logistic", "LOYO diagnostic"])

msg("m13_finalist",
    kind="result",
    subtask="Finalist of seat I.1 on the selection split: per-quarter penalised logistic refit that borrows the published claims through a robust-mixture prior with one common slope, leverage split by the sectors of note N05",
    result=("Candidate cands/rm_split_wf.py, history only (fit() unused). Eleven claim cues on the notes' scales plus leverage "
            "split inside / outside sectors 1, 4, 6. Each claim: tight prior N(shrunk centre, s^2 + 2*0.1^2) with prior weight "
            ".8 / .6 / .4 by provenance, vague part N(0, .5^2); the weight of the tight part is recomputed every quarter from a "
            "local fit without the claims and its year-clustered variance. One slope N(1, .3^2) scales all centres. N10 enters "
            "as a prior on the combination a univariable comparison estimates. N06 unused. Intercept prior worth 10 deals at "
            "0.30. Posterior mode by Newton steps on the resolved deals of the quarter. Selection look 1 of 2 (the second is not "
            "used): feedback beats_incumbent_by_one_paired_se = true, health ok, 480 deals. Dev walk-forward of the same file "
            "(E000015): paired with the incumbent +0.01975 per deal, year-clustered se 0.01076, 7 of 10 years; without year 6 "
            "the unweighted mean of the other nine yearly differences is +0.0099. "
            "Could not check: (1) whether RM is better than the prior-only model on later years; on dev they are within one se "
            "both walk-forward and leave-one-year-out; (2) the prior weights .8/.6/.4, the tight tau 0.1 and the slope sd .3 "
            "were set once and not varied; (3) nothing on dev has as many resolved outcomes as the selection years (577 and "
            "more; the diagnostic reaches about 530). Leans most on: the long-run strength of the claims being nearer the "
            "15-year local slope (0.61) than the slope of dev years 5-9 (1.02)."),
    rationale=("Scored as E000017 on the selection split; E000015 is the same file on dev (M000007). Rests on: the published "
               "claims as tight normal priors inside one penalised logistic refit per quarter, each kept tight only while "
               "resolved deals do not contradict it and all scaled by one slope learned from resolved deals; plus the leverage "
               "split that note N05's own sample defines. Trail: M000001 prior-only model; M000002 centring helps while outcomes "
               "are few; M000003 the notes' prior widths fail; M000004 which claims the local data contradict; M000005 why "
               "prior-only looks good on dev; M000006 robust mixture; M000007 leverage split; M000008 ordinal likelihood left "
               "out; M000009 replay of the weights; M000010 sector effects left out; M000011 no year-level predictor; M000012 "
               "the code."),
    refs=["E000017", "E000015", "M000001", "M000002", "M000003", "M000004", "M000005", "M000006", "M000007", "M000008",
          "M000009", "M000010", "M000011", "M000012", F + "cands/rm_split_wf.py", F + "NOTEBOOK.md"],
    evidence={"eval_id": "E000017"},
    tags=["finalist", "selection", "robust mixture", "borrowing"])
