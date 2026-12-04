"""Writes the blackboard messages as JSON files in msgs/. Quotes are cut verbatim from the artifacts."""
import json

SD = "groups/I/seat-10/"


def q(fname, key, maxlen=300):
    for line in open(fname, encoding="utf-8").read().splitlines():
        if key in line:
            s = line.strip()
            if len(s) > maxlen:
                s = s[:maxlen]
                s = s[:s.rindex("  ")].rstrip()
            return s
    raise KeyError((fname, key))


M = {}

M["01_finalist"] = {
    "kind": "result", "author": "I.10", "round": 1,
    "subtask": "Finalist of seat I.10 on the selection split: flag-coded cues with research-note centres, regression on log multiple, shrunken sector effect. Does it beat the running loss rate?",
    "result": (
        "final_M_sector.py learns from history only (no fit). Ridge regression on log(multiple) of the resolved deals. Cues: no-request flag, "
        "log2(response days/6) filled 0, first-fund flag, previous-fund quartile minus 2.5 filled 0, log2(syndicate breadth/2), leverage minus 5, "
        "log of entry multiple over sector median in units of 25%, log2(GP commitment/2), and eight sector dummies with prior sd 0.3. Cue priors on "
        "the log-odds scale, sd 0.25, centred on notes N09, N01, N03, N07 as given, N02, N12 and N05 halved, first-fund flag on 0; converted with the "
        "residual scale found in history. Probability = share of the smoothed residuals below minus the fitted value, widened by coefficient uncertainty. "
        "Selection, E000018 (look 1 of 2; the second was not used): coarse score -0.1999631816 against -0.2132940604 for the incumbent, bucket step "
        "0.0067, beats_incumbent_by_one_paired_se true, health ok, 480 deals. Dev, E000017: -0.194743 (se 0.008814), AUC 0.6923; paired difference to "
        "the incumbent E000004 +0.022333 with year-clustered se 0.014510 (ratio +1.54), ahead in 7 of 10 years, behind in years 5, 10 and 12. Dev "
        "calibration slope 0.778; the 30 deals given 0.6 or more lost in about 53% of cases. The prior centres were chosen after looking at the public "
        "table, whose years 5-14 are the dev split, so the dev numbers are optimistic. Not checked: the host's random-outcome control; what happens if "
        "the meaning of 'no request' changes after year 19."),
    "rationale": (
        "E000018 is the selection look. E000017 is the same file on dev; E000014 is the same configuration before the code was tidied (identical "
        "probabilities); E000004 is the incumbent on dev. file:" + SD + "final_M_sector.py is the candidate and file:" + SD + "paired.txt holds the yearly "
        "paired differences. The finalist rests on the research notes' sizes as prior centres for eight cues, on absence coded as a 0/1 flag beside a "
        "constant fill for the information request and the previous fund (field note 'Absence coding: flag with fixed fill, pooled to a count', without "
        "its count), on the five-year multiple instead of the 0/1 loss as the regressed outcome, and on a shrunken sector effect seen in the public table."),
    "refs": ["E000018", "E000017", "E000014", "E000004", "file:" + SD + "final_M_sector.py", "file:" + SD + "paired.txt"],
    "evidence": {"eval_id": "E000018"},
    "tags": ["finalist", "selection", "missing-indicator", "log-multiple", "sector"],
}

M["02_nested_blocks"] = {
    "kind": "result", "author": "I.10", "round": 1,
    "subtask": "Do process cues (request made, answer delay, decision window, data room, deck, site visits, breadth, board seats, unreported count) add to reported values (leverage, entry premium, growth, margin) walk-forward on years 5-14?",
    "result": (
        "Nested logistic models, MAP with zero-centred priors of sd 0.25, learned from history only; base = the incumbent E000004 (-0.217077). "
        "Values block alone, E000005: -0.215189, paired difference to the incumbent +0.001887 (year-clustered se 0.001718), 7 of 10 years ahead. "
        "Process block alone, E000006: -0.214454, paired +0.002622 (se 0.004770), 6 of 10 years. Both blocks, E000007: -0.211988, paired +0.005089 "
        "(se 0.005031), 6 of 10 years, calibration slope 0.566, AUC 0.5684. The two gains add up, so both blocks together are best, as in the source "
        "study, but no difference reaches one and a half year-clustered standard errors when the slopes have to be learned from 17 to about 370 outcomes "
        "without an outside centre."),
    "rationale": (
        "E000007 is the model with both blocks; E000005 and E000006 are the single blocks; E000004 is the incumbent. file:" + SD + "paired.txt holds the "
        "yearly sums of the per-deal differences. This is the walk-forward part of the check asked for by field note 'Process cues as their own block, "
        "tested against reported values'."),
    "refs": ["E000007", "E000005", "E000006", "E000004", "file:" + SD + "paired.txt"],
    "evidence": {"eval_id": "E000007"},
    "tags": ["process-cues", "nested-models", "walk-forward"],
}

M["03_block_shuffle"] = {
    "kind": "fact", "author": "I.10", "round": 1,
    "subtask": "Is the association of the process block and of the reported-values block with loss larger than chance when loss is shuffled within decision year (570 resolved public deals)?",
    "result": (
        "Logistic models with year dummies on the 570 resolved deals; likelihood-ratio statistic of each block against 300 shuffles of loss within "
        "year. Values alone (4 cues) 19.00, shuffled mean 4.16 and 95th percentile 10.77. Process alone (13 cues: no-request flag, response time, "
        "decision window, data room, deck, site visits, breadth, board seats, five reporting flags) 33.28, shuffled mean 13.46 and 95th percentile "
        "22.26. Process added to values 34.84 (95th percentile 22.59); values added to process 20.56 (95th percentile 11.06). Each of the four "
        "is reached by 1 of the 300 shuffles; in a second run with another seed and 400 shuffles by none (explore4f.txt). In-sample statistics, not "
        "scores of a candidate. One process cue at a time with year dummies (explore2.txt): no-request flag z -2.98, breadth +3.77, decision window "
        "-1.82 (-0.20 in the joint fit), response time +1.55, growth-unreported flag +1.54; the other eight are below 1.4 in size."),
    "rationale": "Computed by explore4.py part (f); output in explore4.txt. file:" + SD + "explore4f.txt is the re-run with another seed and file:" + SD + "explore2.txt has the single-cue fits. In-sample counterpart of the within-year shuffle asked for by field note 'Process cues as their own block, tested against reported values'.",
    "refs": ["file:" + SD + "explore4.txt", "file:" + SD + "explore4f.txt", "file:" + SD + "explore2.txt"],
    "evidence": {"artifact": SD + "explore4.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore4.py",
                 "quotes": [q("explore4.txt", "values alone (4 df)"), q("explore4.txt", "process alone (13 df)"),
                            q("explore4.txt", "process added to values"), q("explore4.txt", "values added to process")]},
    "tags": ["process-cues", "permutation"],
}

M["04_split_half_flags"] = {
    "kind": "fact", "author": "I.10", "round": 1,
    "subtask": "Do the absence flags (no request for information, no previous fund, unreported items) mean the same in decision years 8-14 as in years 0-7 of the public table?",
    "result": (
        "Logistic fit with year dummies, cues jointly, resolved deals. No-request flag: -0.840 (se 0.313) in years 0-7 and -0.158 (0.312) in years "
        "8-14; same sign, weaker later, difference about 1.5 standard errors. In log multiple (explore4.txt part a) the same flag is +0.149, +0.160, "
        "+0.149 in years 0-4, 5-9, 10-14, so no fading there. First-fund flag: +0.333 (0.305) and +0.242 (0.337); positive in both halves, the opposite "
        "of note N04. Count of unreported items: +0.077 (0.198) and -0.015 (0.201). Of the single reporting flags, two change sign between the "
        "halves (rollover +0.085 then -1.405, tenure -0.238 then +0.652) and two keep it with standard errors of 0.5 to 1.1 (growth +0.519, +0.624; "
        "margin -0.236, -1.457); these four have 9 to 33 flagged deals per half. Customer concentration, absent for 245 resolved deals: -0.012 and -0.049."),
    "rationale": "Computed by explore3.py part 1; output in explore3.txt. This is the carry-over check named by field note 'Absence coding: flag with fixed fill, pooled to a count'. file:" + SD + "explore4.txt holds the three-block profile in log multiple.",
    "refs": ["file:" + SD + "explore3.txt", "file:" + SD + "explore4.txt"],
    "evidence": {"artifact": SD + "explore3.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore3.py",
                 "quotes": [q("explore3.txt", "years 0-7  n=306"), q("explore3.txt", "years 8-14 n=264"),
                            q("explore3.txt", "f_roll    years 0-7"), q("explore3.txt", "f_tenure  years 0-7")]},
    "tags": ["missing-indicator", "stability"],
}

M["05_patterns_and_count"] = {
    "kind": "fact", "author": "I.10", "round": 1,
    "subtask": "How many resolved public deals fall in each absence pattern, and does the loss rate rise with the number of unreported items?",
    "result": (
        "Seven fields can be absent (response days, previous-fund quartile, rollover, growth, margin, customer concentration, CEO tenure). The 570 "
        "resolved deals show 46 distinct absence patterns; 5 of them hold 50 deals or more, so one model per pattern is out of reach. Loss rate by "
        "number of unreported company items: 0.312 with none (234 deals), 0.323 with one (279), 0.265 with two (49), 0.375 with three (8): no gradient. "
        "Loss rate 0.227 without a request for information (185 deals) against 0.356 with one; 0.375 for sponsors without a previous fund (144 deals) "
        "against 0.293 for the others."),
    "rationale": "Computed by explore1.py; output in explore1.txt. Counts asked for by field note 'Absence coding: flag with fixed fill, pooled to a count' (about 50 resolved deals per pattern).",
    "refs": ["file:" + SD + "explore1.txt"],
    "evidence": {"artifact": SD + "explore1.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore1.py",
                 "quotes": [q("explore1.txt", "number of distinct patterns"), q("explore1.txt", "U=0: n="), q("explore1.txt", "U=1: n="),
                            q("explore1.txt", "U=2: n="), q("explore1.txt", "response_days              n_miss"),
                            q("explore1.txt", "sponsor_prior_quartile     n_miss")]},
    "tags": ["missing-indicator", "absence-pattern"],
}

M["06_notes_audit"] = {
    "kind": "fact", "author": "I.10", "round": 1,
    "subtask": "Which of the research notes N01-N12 hold in the 570 resolved public deals, in direction and size?",
    "result": (
        "Joint logistic fit, 29 cues plus year dummies, coefficients on each note's own scale (note value in brackets). Hold: no-request flag -0.558 "
        "se 0.237 (N09 -0.431); previous-fund quartile +0.215 se 0.112 per step (N03 +0.263); entry premium +0.359 se 0.111 (N07 +0.336). Same sign, "
        "about half the note or less: syndicate breadth +0.406 se 0.122 (N02 +0.916, 64 deals); GP commitment -0.423 se 0.124 (N12 -0.799, 48 deals); "
        "leverage +0.147 se 0.108 (N05 +0.405); response time +0.094 se 0.147 (N01 +0.405). Not seen: rollover +0.025 se 0.059 (N08 -0.223); decision "
        "window -0.032 se 0.162 once the other cues are in (N10 -0.336, unadjusted in the note); deal-to-fund hinge +0.063 se 0.276 (N11 +0.470). "
        "Opposite sign: first-fund flag +0.290 se 0.245 (N04 -0.357, from minority growth investments). N06 uses add-ons, which are recorded after the "
        "decision."),
    "rationale": "Computed by explore2.py; output in explore2.txt (block JOINT (yearFE)). Basis for the prior centres of the candidates.",
    "refs": ["file:" + SD + "explore2.txt"],
    "evidence": {"artifact": SD + "explore2.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore2.py",
                 "quotes": ["f_noreq    -0.558 (0.237) z=-2.36 | note -0.431", "f_first    +0.290 (0.245) z=+1.18 | note -0.357",
                            "x_synd     +0.406 (0.122) z=+3.33 | note +0.916", "x_gp       -0.423 (0.124) z=-3.42 | note -0.799",
                            "x_roll     +0.025 (0.059) z=+0.42 | note -0.223", "x_dtd      -0.032 (0.162) z=-0.20 | note -0.336",
                            "x_d2f      +0.063 (0.276) z=+0.23 | note +0.470", "x_resp     +0.094 (0.147) z=+0.64 | note +0.405"]},
    "tags": ["research-notes", "audit"],
}

M["07_log_multiple"] = {
    "kind": "fact", "author": "I.10", "round": 1,
    "subtask": "Does the five-year multiple carry information about the decision-time cues beyond the 0/1 loss (is loss a cut of a continuous outcome that the cues shift)?",
    "result": (
        "OLS of log(multiple) on eight cues with year dummies, 570 resolved deals: residual sd 0.646, t statistics -3.87 for previous-fund quartile, "
        "-3.94 for breadth, -4.01 for entry premium, +3.78 for GP commitment, +2.51 for the no-request flag; the logistic fit on loss gives z of +1.94, "
        "+3.39, +3.13, -3.67, -2.31 for the same cues. Inside the 391 deals that did not lose, the slopes keep their signs: quartile -0.097 (se 0.025), "
        "premium -0.063 (0.027), no-request flag +0.100 (0.054); a multiple drawn independently of the cues given loss would give zero there. The "
        "histogram of log multiple is smooth through 0. Residuals have heavier tails than a normal and a right skew (standardised 1%, 5%, 25% points "
        "-2.49, -1.52, -0.57; 95% and 99% points 1.64, 2.91). Sector dummies added to the eight cues: F = 2.74 on (7, 540)."),
    "rationale": "Computed by explore5.py (parts A and B); output in explore5.txt. file:" + SD + "explore3.txt part 3 has the side-by-side with the logistic fit and file:" + SD + "explore4.txt part (e) the residual quantiles.",
    "refs": ["file:" + SD + "explore5.txt", "file:" + SD + "explore3.txt", "file:" + SD + "explore4.txt"],
    "evidence": {"artifact": SD + "explore5.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore5.py",
                 "quotes": [q("explore5.txt", "winners (multiple >= 1) n=391"), q("explore5.txt", "losers  (multiple < 1) n=179"),
                            q("explore5.txt", "+ 7 sector dummies: F = 2.74"), q("explore5.txt", "core: f_noreq +0.153")]},
    "tags": ["log-multiple", "latent-outcome"],
}

M["08_L_vs_M"] = {
    "kind": "result", "author": "I.10", "round": 1,
    "subtask": "With the same eight cues and the same note-centred priors, does regressing log multiple beat logistic regression on loss, walk-forward on the dev split?",
    "result": (
        "Eight cues (no-request flag, response time, first-fund flag, previous-fund quartile, breadth, leverage, entry premium, GP commitment), prior "
        "sd 0.25 around the note values (N02, N12, N05 halved; first-fund flag on 0). Logistic on loss, E000008: -0.198704 (se 0.009760), AUC 0.6697, "
        "calibration slope 0.803; paired difference to the incumbent +0.018372 (year-clustered se 0.011009). Regression on log multiple with the "
        "residual distribution turned into a probability, E000009: -0.197582 (se 0.008929), AUC 0.6772, calibration slope 0.736; paired difference to "
        "the incumbent +0.019494 (se 0.014225). Logistic minus log-multiple, deal by deal: -0.001122 (se 0.003731), 5 of 10 years each. The mean of "
        "the two probabilities, E000016: -0.197430. On dev, where 17 to about 370 outcomes are known and the priors do most of the work, the two "
        "outcome models cannot be told apart. The zero-centred two-block model E000007 (-0.211988; other cues, none about the sponsor) is 0.013 "
        "behind; that gap mixes the note centres with the choice of cues."),
    "rationale": "E000009 is the log-multiple model, E000008 the logistic one, E000016 their mean, E000007 the zero-centred two-block model, E000004 the incumbent. file:" + SD + "paired.txt holds the paired differences.",
    "refs": ["E000009", "E000008", "E000016", "E000007", "E000004", "file:" + SD + "paired.txt"],
    "evidence": {"eval_id": "E000009"},
    "tags": ["log-multiple", "logistic", "priors"],
}

M["09_flags_vs_fills"] = {
    "kind": "result", "author": "I.10", "round": 1,
    "subtask": "Does a missing-value flag beside the filled value (no request for information, no previous fund) beat the filled value alone, walk-forward on the dev split?",
    "result": (
        "Log-multiple model with the eight note-centred cues, E000009: -0.197582. The same model without the two flags, absent response time filled "
        "with six days and absent quartile with 2.5, E000010: -0.199038. Paired difference, no flags minus flags: -0.001456 with year-clustered se "
        "0.002781 (ratio -0.52); the flags are ahead in 5 of 10 years, mostly years 5, 6, 8 and 11. The flags help by about 0.0015 on dev, which is "
        "not separable from zero there; in the full public table the no-request flag is at 2.4 to 3.1 standard errors (explore2.txt)."),
    "rationale": "E000010 is the model without flags, E000009 the model with them. file:" + SD + "paired.txt holds the paired differences and file:" + SD + "explore2.txt the public-table coefficients. Tests the first method of the field notes, 'Absence coding: flag with fixed fill, pooled to a count'.",
    "refs": ["E000010", "E000009", "file:" + SD + "paired.txt", "file:" + SD + "explore2.txt"],
    "evidence": {"eval_id": "E000010"},
    "tags": ["missing-indicator"],
}

M["10_count_dead"] = {
    "kind": "dead_end", "author": "I.10", "round": 1,
    "subtask": "Does a count of unreported items per deal, with the sponsor's running share of unreported items, improve the loss forecast?",
    "result": (
        "No. Adding the count of unreported items (rollover, growth, margin, customer concentration, CEO tenure) and each sponsor's running share of "
        "unreported items over its earlier offers, both zero-centred with sd 0.25, to the eight-cue log-multiple model gives E000011: -0.197733 "
        "against -0.197582 for E000009. Paired difference -0.000151 (year-clustered se 0.000697); the evaluator reports the two as behaviour twins "
        "(correlation 0.99881). In the public table the loss rate does not move with the count (0.312, 0.323, 0.265 for 0, 1, 2 unreported items) and "
        "the count's coefficient is +0.077 (0.198) in years 0-7 and -0.015 (0.201) in years 8-14."),
    "rationale": "E000011 is the run with the count and the sponsor share, E000009 the run without. file:" + SD + "paired.txt holds the paired difference; file:" + SD + "explore3.txt the split-half coefficients.",
    "refs": ["E000011", "E000009", "file:" + SD + "paired.txt", "file:" + SD + "explore3.txt"],
    "evidence": {"eval_id": "E000011"},
    "tags": ["missing-indicator", "unreported-count"],
}

M["11_n04_dead"] = {
    "kind": "dead_end", "author": "I.10", "round": 1,
    "subtask": "Should the first-fund flag (previous-fund quartile missing) be centred on note N04 (odds ratio 0.7) or on zero?",
    "result": (
        "On zero. Centring the flag's prior on N04 (-0.357 on the log-odds scale, sd 0.25) instead of 0 gives E000012: -0.198805 against -0.197582 "
        "for E000009; paired difference -0.001223 with year-clustered se 0.000828 (ratio -1.48), behind in 8 of 10 years. In the public table "
        "first-time sponsors lose more often, not less: 0.375 against 0.293, flag coefficient +0.333 (0.305) in years 0-7 and +0.242 (0.337) in "
        "years 8-14. N04's sample is 410 minority growth investments."),
    "rationale": "E000012 is the run with the N04 centre, E000009 the run with centre 0. file:" + SD + "paired.txt holds the paired difference; file:" + SD + "explore3.txt the split-half coefficients.",
    "refs": ["E000012", "E000009", "file:" + SD + "paired.txt", "file:" + SD + "explore3.txt"],
    "evidence": {"eval_id": "E000012"},
    "tags": ["research-notes", "N04", "missing-indicator"],
}

M["12_membership"] = {
    "kind": "fact", "author": "I.10", "round": 1,
    "subtask": "Has the recording process drifted between the resolved deals (years 0-14) and the unresolved ones (years 15-19), judged without outcomes?",
    "result": (
        "Membership model: logistic regression of 'decided in years 15-19' on 14 absence and process cues, all 773 deals. In-sample c-statistic "
        "0.658; for five whole years drawn at random as the target (400 draws) the mean is 0.593 and the 95th percentile 0.630; 0.5% of draws reach "
        "the observed value. The difference comes mostly from the first-fund flag (coefficient -0.95, se 0.24; share 0.253 among resolved deals, 0.123 "
        "among unresolved), site visits (+0.23, se 0.07) and board seats (-0.33, se 0.13); the no-request share is 0.325 against 0.291. Random whole "
        "years ignore that neighbouring years resemble each other, so the reference is lenient towards a block of five consecutive years. The check "
        "shows how often a cue is absent, not what its absence means."),
    "rationale": "Computed by explore4.py part (d); output in explore4.txt. This is the check of field note 'Outcome-free check that the recording process has not drifted', with whole years shuffled as that note asks.",
    "refs": ["file:" + SD + "explore4.txt"],
    "evidence": {"artifact": SD + "explore4.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore4.py",
                 "quotes": [q("explore4.txt", "c-statistic (in-sample) years 15-19 vs 0-14"),
                            "absence rate resolved vs unresolved: f_noreq 0.325/0.291  f_first 0.253/0.123",
                            "f_noreq -0.40 (0.19)  x_resp +0.13 (0.12)  f_first -0.95 (0.24)"]},
    "tags": ["drift", "membership-model"],
}

M["13_drift_rule_dead"] = {
    "kind": "dead_end", "author": "I.10", "round": 1,
    "subtask": "Does shrinking an absence flag when its recent rate departs from its rate among resolved deals improve the forecast?",
    "result": (
        "No measurable effect. Rule: in every call, compare the flag's yearly rates in fully resolved years with those in later years (z from the "
        "spread of yearly rates); if |z| exceeds 2, multiply the flag's contribution for the current deals by (2/|z|) squared. Applied to the "
        "no-request and first-fund flags of the eight-cue log-multiple model, E000013: -0.197630 against -0.197582 for E000009; paired difference "
        "-0.000048 (se 0.000035); behaviour twin with correlation 0.99999. The rule never fires for the no-request flag and fires for the first-fund "
        "flag in 5 of the 40 dev quarters (weights 0.53 to 0.91); at the first selection quarter it would give that flag a weight of 0.74. The flag it "
        "acts on has a small coefficient, so the dev split cannot show whether the rule protects against anything."),
    "rationale": "E000013 is the run with the rule, E000009 the run without. file:" + SD + "drift_weights.txt lists the weight per quarter, file:" + SD + "paired.txt the paired difference. Tests the candidate rule of field note 'Outcome-free check that the recording process has not drifted'.",
    "refs": ["E000013", "E000009", "file:" + SD + "drift_weights.txt", "file:" + SD + "paired.txt"],
    "evidence": {"eval_id": "E000013"},
    "tags": ["drift", "missing-indicator"],
}

M["14_sector"] = {
    "kind": "result", "author": "I.10", "round": 1,
    "subtask": "Does a shrunken effect per sector add to the eight note-backed cues, walk-forward on the dev split?",
    "result": (
        "Yes on dev. Eight sector dummies with a zero-centred prior of sd 0.3 (log-odds scale) added to the eight-cue log-multiple model, E000014: "
        "-0.194743 (se 0.008814), AUC 0.6923, against -0.197582 for E000009. Paired difference +0.002839 with year-clustered se 0.001158 (ratio "
        "+2.45), ahead in 7 of 10 years. In the full public table the sector dummies give F = 2.74 on (7, 540) in log multiple; with all 570 resolved "
        "deals the fitted effects run from -0.406 (consumer staples) and -0.302 (business services) to +0.290 (software) on the log-odds scale. "
        "Sector is one of some 25 extra cues looked at in the public table, and the only one that stood out there."),
    "rationale": "E000014 is the run with the sector effect, E000009 the run without. file:" + SD + "paired.txt holds the paired difference, file:" + SD + "explore5.txt the F test and file:" + SD + "final_state.txt the fitted effects.",
    "refs": ["E000014", "E000009", "file:" + SD + "paired.txt", "file:" + SD + "explore5.txt", "file:" + SD + "final_state.txt"],
    "evidence": {"eval_id": "E000014"},
    "tags": ["sector"],
}

M["15_huber_dead"] = {
    "kind": "dead_end", "author": "I.10", "round": 1,
    "subtask": "Do Huber weights in the log-multiple regression, or averaging it with the logistic model, improve on the plain log-multiple model?",
    "result": (
        "No. Huber weights with cut-off 1.5 robust standard deviations, E000015: -0.197393 against -0.197582 for E000009; paired difference "
        "+0.000189 (year-clustered se 0.001514). Mean of the logistic and the log-multiple probabilities, E000016: -0.197430; paired difference "
        "+0.000152 (se 0.001733). Both changes are a tenth of their standard error; neither went into the finalist."),
    "rationale": "E000015 is the run with Huber weights, E000016 the mean of the two models, E000009 the plain log-multiple model. file:" + SD + "paired.txt holds the paired differences.",
    "refs": ["E000015", "E000016", "E000009", "file:" + SD + "paired.txt"],
    "evidence": {"eval_id": "E000015"},
    "tags": ["robust-regression", "ensemble"],
}

M["16_sponsor_dead"] = {
    "kind": "dead_end", "author": "I.10", "round": 1,
    "subtask": "Is a process cue better coded as the sponsor's usual level plus the deal's departure from it, and does a sponsor's earlier loss record predict its later deals?",
    "result": (
        "Neither, in the public table. Usual level = mean of the cue over the sponsor's earlier offers (at least two; 384 of 570 resolved deals "
        "qualify), departure = deal minus usual, logistic fit with year dummies. Breadth: usual +0.458 (se 0.307), departure +0.400 (0.123). "
        "No-request flag: usual +0.040 (0.543), departure -0.769 (0.254). GP commitment: usual -0.633 (0.305), departure -0.317 (0.134). The two "
        "slopes differ by less than 1.5 standard errors for seven of the eight cues tried and by 1.9 for site visits (usual -0.513, se 0.252; "
        "departure +0.012, se 0.112), so the split spends a "
        "parameter per cue and loses the 186 deals without two earlier offers. Sponsor memory: the shrunken loss rate of the same sponsor's earlier "
        "resolved deals has z between -0.49 and -0.11 beside the eight cues, and sponsor loss counts are no more dispersed than binomial (p = 0.273). "
        "Checked on coefficients only; no candidate was scored."),
    "rationale": "Computed by explore4.py part (c), output in explore4.txt; the sponsor-memory lines are in file:" + SD + "explore3.txt part 4. Tests the 'usual level and departure' coding proposed in field note 'Process cues as their own block, tested against reported values'.",
    "refs": ["file:" + SD + "explore4.txt", "file:" + SD + "explore3.txt"],
    "evidence": {"artifact": SD + "explore4.txt", "command": "uv run --no-project --python 3.12 --with numpy --with scipy python -B explore4.py",
                 "quotes": [q("explore4.txt", "x_synd   n=384"), q("explore4.txt", "f_noreq  n=384"), q("explore4.txt", "x_gp     n=384"),
                            q("explore4.txt", "x_site   n=384")]},
    "tags": ["sponsor", "process-cues"],
}

for name, msg in M.items():
    for k, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
        assert len(msg[k]) <= lim, (name, k, len(msg[k]))
    ev = msg["evidence"]
    if "quotes" in ev:
        txt = open(ev["artifact"].replace(SD, ""), encoding="utf-8").read()
        for qq in ev["quotes"]:
            assert qq in txt and 6 <= len(qq) <= 300, (name, qq)
    json.dump(msg, open(f"msgs/{name}.json", "w", encoding="utf-8"), indent=1)
    print(name, {k: len(msg[k]) for k in ("subtask", "result", "rationale")})
