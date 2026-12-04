"""Writes blackboard messages as JSON files under msgs/, checking that every quote is verbatim in its artifact."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL = "groups/I/seat-5/"
RUN = "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-5/"


def art(name, quotes):
    with open(os.path.join(HERE, name + ".txt"), "r", encoding="utf-8") as f:
        txt = f.read()
    for q in quotes:
        if q not in txt:
            raise SystemExit("quote not in %s.txt: %r" % (name, q))
        if not (6 <= len(q) <= 300):
            raise SystemExit("quote length %d: %r" % (len(q), q))
    return {"artifact": REL + name + ".txt", "command": RUN + name + ".py > " + REL + name + ".txt", "quotes": quotes}


M = {}

M["f1_breadth"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Does syndicate_breadth predict loss within bands of deal_to_fund_ratio (carry-over check for note N02, adverse selection by breadth)?",
    "result": "Yes, on the 570 labelled public deals. Breadth is unrelated to deal size here: corr(log2 breadth, deal_to_fund_ratio) = -0.011. In each of four deal_to_fund_ratio bands the loss rate at breadth 8+ is above that at breadth 1-2: 0.600 vs 0.130 (ratio below 0.045), 0.381 vs 0.328 (0.045-0.075), 0.667 vs 0.267 (0.075-0.10), 0.600 vs 0.190 (0.10 and above). Cells hold 6 to 67 deals. deal_to_fund_ratio alone shows no gradient above 10% of the fund.",
    "rationale": "Tabulation by explore2.py, output explore2.txt. Tests the field notes' condition for the same-fund comparison method: breadth must predict within size bands.",
    "refs": ["file:" + REL + "explore2.txt"],
    "evidence": art("explore2", [
        "corr(log2 breadth, dfr) all rows: -0.011",
        "br 1-2 n=  46 loss=0.130 (se 0.050) | br 3-4 n=  62 loss=0.306 (se 0.059) | br 5-7 n=  46 loss=0.413 (se 0.073) | br 8-99 n=  20 loss=0.600",
        "br 1-2 n=  67 loss=0.328 (se 0.057) | br 3-4 n=  58 loss=0.276 (se 0.059) | br 5-7 n=  45 loss=0.244 (se 0.064) | br 8-99 n=  21 loss=0.381",
        "br 1-2 n=  30 loss=0.267 (se 0.081) | br 3-4 n=  31 loss=0.290 (se 0.082) | br 5-7 n=  21 loss=0.381 (se 0.106) | br 8-99 n=   6 loss=0.667",
        "br 1-2 n=  42 loss=0.190 (se 0.061) | br 3-4 n=  32 loss=0.344 (se 0.084) | br 5-7 n=  28 loss=0.321 (se 0.088) | br 8-99 n=  15 loss=0.600",
    ]),
    "tags": ["syndicate_breadth", "N02", "adverse-selection"],
}

M["f2_gp"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Does gp_commitment vary within a sponsor, and does the loss rate fall with it (carry-over check for note N12, sponsor stake)?",
    "result": "gp_commitment varies deal by deal inside a sponsor: 92 sponsors have two or more deals, none has a single value, the median sponsor has 6 distinct values; the sd of log2 commitment is 0.705 within sponsors against 0.856 overall. So the sample is the deals, not the sponsors. Loss rate by commitment: 0.471 below 1% (n=70), 0.301 to 0.347 between 1% and 4%, 0.153 at 4% and above (n=72). The gradient sits at the two ends.",
    "rationale": "Tabulation by explore2.py, output explore2.txt. The field notes put a strong prior at zero for N12 (fund-level studies find no gradient); in this table the sign of N12 holds.",
    "refs": ["file:" + REL + "explore2.txt"],
    "evidence": art("explore2", [
        "sponsors with >=2 deals: 92; median distinct gp values per sponsor: 6.0; share with 1 value: 0.000",
        "sd of log2 gp: overall 0.856; mean within-sponsor sd 0.705",
        "gp [0.0,1.0): n=  70 loss=0.471",
        "gp [4.0,99.0): n=  72 loss=0.153",
        "gp [2.0,2.5): n=  88 loss=0.307",
    ]),
    "tags": ["gp_commitment", "N12", "sponsor-stake"],
}

M["f3_resp"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Is response_days better read against the sponsor's own earlier norm than in absolute days (disclosure-timing check for note N01), and what does 'no request' show (N09)?",
    "result": "The sponsor's own norm adds nothing. On the 219 labelled deals whose sponsor had two or more earlier answers, loss correlates 0.142 with log2(days/6), 0.125 with log2(days / the sponsor's earlier median) and -0.013 with the sponsor's earlier median itself. Sponsors have no stable norm: the sd of log2 days is 0.859 within sponsors against 0.979 overall. Deals with no request lose 0.227 (n=185) against 0.356 with a request (n=385).",
    "rationale": "Tabulation by explore2.py, output explore2.txt. The field notes' disclosure-timing method asks for delay against the sponsor's own usual date; that reading does not improve on absolute days here.",
    "refs": ["file:" + REL + "explore2.txt"],
    "evidence": art("explore2", [
        "corr(loss, log2(days/6)) on those rows: 0.142",
        "corr(loss, log2(days/own earlier median)) on those rows: 0.125",
        "corr(loss, log2(own earlier median/6)) on those rows: -0.013",
        "no request: n= 185 loss=0.227",
        "request   : n= 385 loss=0.356",
        "mean within-sponsor sd of log2 days (sponsors with >=4 answers, n=55): 0.859",
    ]),
    "tags": ["response_days", "N01", "N09", "disclosure-timing"],
}

M["f4_joint"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Which of the research notes N01-N12 hold in the public table when all note terms enter one logistic regression of loss?",
    "result": "Joint logit on 570 labelled deals, coefficient (se) against the note's log odds ratio. Hold: N09 no request -0.560 (0.223) vs -0.431; N03 quartile step 0.181 (0.103) vs 0.263; N07 premium per 25% 0.291 (0.104) vs 0.336. Sign holds, size about half or less: N02 breadth per doubling 0.370 (0.114) vs 0.916; N12 gp commitment per doubling -0.420 (0.114) vs -0.799; N05 leverage per turn 0.175 (0.099) vs 0.405. Weak: N01 response days per doubling 0.099 (0.135) vs 0.405. Not visible: N10 decision window per halving 0.015 (0.151) vs 0.336; N11 deal_to_fund excess per 5 points 0.005 (0.261) vs 0.470; N08 rollover per 10 points +0.031 (0.054) vs -0.223. Wrong sign: N04 first-time sponsor +0.514 (0.277, against top quartile) vs -0.357. N06 (add_ons) is recorded after the decision and is not in `current`.",
    "rationale": "Fit by explore3.py, output explore3.txt, block A. In-sample associations on the labelled public deals; no score is claimed.",
    "refs": ["file:" + REL + "explore3.txt"],
    "evidence": art("explore3", [
        "log2(breadth/2)               0.370   0.114   3.26    0.916    -4.81",
        "log2(gp/2)                   -0.420   0.114  -3.70   -0.799     3.33",
        "resp_log2(days/6)             0.099   0.135   0.73    0.405    -2.26",
        "no_request                   -0.560   0.223  -2.51   -0.431    -0.58",
        "first_time                    0.514   0.277   1.85   -0.357     3.14",
        "(rollover-34)/10              0.031   0.054   0.57   -0.223     4.67",
        "-log2(window/15)              0.015   0.151   0.10    0.336    -2.13",
        "dfr_excess/0.05               0.005   0.261   0.02    0.470    -1.79",
    ]),
    "tags": ["research-notes", "logit", "N02", "N04", "N08", "N10", "N12"],
}

M["f5_confound"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Is the decision-window claim (note N10, 'nothing held fixed') confounded with other conduct fields?",
    "result": "Yes. Over all 773 public deals a short window goes with a slow answer (corr of log2 response days with minus log2 window: 0.568 on 529 deals with a request) and with a broad syndicate (0.344); response days and breadth correlate 0.312. No other pair among 17 conduct, stake and deal fields reaches 0.3 in absolute value. With breadth and response time in the model the window's own coefficient is 0.015 (se 0.151), so a comparison on the window alone picks up the other two.",
    "rationale": "Correlations by explore4.py (explore4.txt, block c). The joint coefficient is in explore3.txt and reported in the joint-logit fact.",
    "refs": ["file:" + REL + "explore4.txt", "file:" + REL + "explore3.txt"],
    "evidence": art("explore4", [
        "resp      window     0.568 (n=529)",
        "breadth   window     0.344 (n=773)",
        "resp      breadth    0.312 (n=529)",
    ]),
    "tags": ["days_to_decide", "N10", "confounding"],
}

M["r1_face"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "How do the eleven usable research notes score when taken at face value, with only the base rate learned from history?",
    "result": "Static log-odds model with the notes' odds ratios as fixed coefficients (N01-N05, N07-N12; N06 is unusable at decision time) and the intercept fitted walk-forward. The ranking is informative, the sizes are far too extreme: calibration slope 0.456 on the dev split. Paired against the incumbent's dev evaluation E000001 the gain is +0.006307 with a year-clustered standard error of 0.018839.",
    "rationale": "Scored as E000004. Paired difference from the evaluator's series files of E000004 and E000001 (pair_01.txt).",
    "refs": ["E000004", "E000001", "file:" + REL + "pair_01.txt"],
    "evidence": {"eval_id": "E000004"},
    "tags": ["research-notes", "face-value", "calibration"],
}

M["r2_lg"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Does a walk-forward Bayesian logistic regression with note-centred priors beat the running loss rate?",
    "result": "Candidate learns from history only (no fit). Twelve terms, Gaussian priors on the log-odds scale set from each note's design before any dev score: well-designed notes at face value with sd 0.10-0.15 (N01, N09, N03, N07, N11), weak ones shrunk (N02 breadth 0.30 sd 0.30; N12 gp -0.20 sd 0.30; N08 -0.10 sd 0.15; N10 0.10 sd 0.20), N04 at 0 sd 0.30, leverage split into the note's sectors (0.405 sd 0.15) and the rest (0.20 sd 0.20). Base-rate prior 0.30. Dev: calibration slope 0.916, AUC 0.6955. Paired against the incumbent's E000001: +0.023818, year-clustered se 0.012025, ahead in 8 of 10 years. Part of the dev gain is level: the incumbent's early running rate is low.",
    "rationale": "Scored as E000005. Paired difference from the series files of E000005 and E000001 (pair_01.txt). Extends E000004 (notes at face value) by credibility-weighted priors and learning.",
    "refs": ["E000005", "E000004", "E000001", "file:" + REL + "pair_01.txt"],
    "evidence": {"eval_id": "E000005"},
    "tags": ["bayesian-logistic", "note-priors", "walk-forward"],
}

M["r3_lm"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Is log(multiple) a better training target than the loss flag for the probability of a loss?",
    "result": "Same terms and priors as E000005, but a Bayesian linear regression on log(multiple) of the known outcomes, turned into P(multiple < 1) by a logistic link with scale = residual sd * sqrt(3)/pi. Dev AUC 0.6999 against 0.6955; level too high (mean probability 0.3289 against a loss rate of 0.3075, calibration intercept -0.141). Paired against E000005 the difference is +0.000966 with a year-clustered se of 0.003548: not separable on the dev split.",
    "rationale": "Scored as E000006. Paired difference from the series files of E000006 and E000005 (pair_01.txt).",
    "refs": ["E000006", "E000005", "file:" + REL + "pair_01.txt"],
    "evidence": {"eval_id": "E000006"},
    "tags": ["log-multiple", "latent-threshold", "walk-forward"],
}

M["r4_avg"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Does averaging the log-odds of the loss-flag model and the log-multiple model help?",
    "result": "Mean of the two log-odds (E000005's logistic model and E000006's log-multiple model, same terms and priors). Dev AUC 0.6994, calibration slope 0.946. Paired against E000005: +0.000906, year-clustered se 0.001844. Used as the base for the ablations because it halves each model's own weakness (binary target noise; link and level of the log-multiple model).",
    "rationale": "Scored as E000007. It averages the log-odds of E000005 (the logistic model on the loss flag) and E000006 (the log-multiple model); the paired difference comes from the series files of E000007 and E000005 (pair_01.txt).",
    "refs": ["E000007", "E000005", "E000006", "file:" + REL + "pair_01.txt"],
    "evidence": {"eval_id": "E000007"},
    "tags": ["ensemble", "log-multiple", "bayesian-logistic"],
}

M["r5_sector"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Do shrunk sector effects add to the note terms?",
    "result": "Adding eight sector effects with prior N(0, 0.30^2) on the log-odds scale to E000007. Dev AUC 0.7100 against 0.6994. Paired against E000007: +0.002087, year-clustered se 0.000859, ahead in 9 of 10 years. Offline, sector means of the log-multiple residual persist across time: correlation 0.899 between years 0-7 and years 8-14 (consumer staples and business services better, software and industrials worse).",
    "rationale": "Scored as E000008. Paired difference from the series files of E000008 and E000007 (pair_02.txt); persistence from explore6.txt.",
    "refs": ["E000008", "E000007", "file:" + REL + "pair_02.txt", "file:" + REL + "explore6.txt"],
    "evidence": {"eval_id": "E000008"},
    "tags": ["sector", "random-effects"],
}

M["d1_missing"] = {
    "kind": "dead_end", "author": "I.5", "round": 1,
    "subtask": "Do 'not reported' flags (sponsor's silence on rollover, growth, margin, customer concentration, CEO tenure) predict more losses?",
    "result": "No. Adding five not-reported flags with prior +0.10 (sd 0.20) on the log-odds scale to E000007 changes the dev score by -0.000297 (year-clustered se 0.000424). Raw loss rates do not line up either: not reported vs reported is 0.200 vs 0.321 for rollover (n=35), 0.217 vs 0.318 for margin (n=23), 0.424 vs 0.307 for growth (n=33), 0.385 vs 0.305 for tenure (n=65), 0.302 vs 0.323 for concentration (n=245); the loss rate is flat in the count of unreported fields.",
    "rationale": "E000009 is the run with the flags, E000007 the run without; paired difference in pair_02.txt; raw rates in explore2.txt. The field notes' closing claim (silence means below average) does not show in this table.",
    "refs": ["E000009", "E000007", "file:" + REL + "pair_02.txt", "file:" + REL + "explore2.txt"],
    "evidence": {"eval_id": "E000009"},
    "tags": ["missing-data", "disclosure", "silence"],
}

M["d2_conduct"] = {
    "kind": "dead_end", "author": "I.5", "round": 1,
    "subtask": "Do fee_terms, site_visits, board_seats, data_room_size or deck_pages add anything to the loss probability?",
    "result": "No. Adding the five as linear terms with prior 0 (sd 0.15) to E000007 changes the dev score by -0.000066 (year-clustered se 0.000885). Offline, each added alone to the note-term regression of log(multiple) stays below |t| = 2: fee_terms t -1.55, site_visits t 0.27, board_seats t -1.35, log2 data room t -0.48, deck pages t 0.49. Of 44 extra terms tried that way none reaches |t| = 2.",
    "rationale": "E000010 is the run with the five fields, E000007 the run without; paired difference in pair_02.txt; t-statistics in explore6.txt. The field notes found no literature on these fields; the table shows no effect either.",
    "refs": ["E000010", "E000007", "file:" + REL + "pair_02.txt", "file:" + REL + "explore6.txt"],
    "evidence": {"eval_id": "E000010"},
    "tags": ["fee_terms", "site_visits", "board_seats", "data_room_size", "deck_pages"],
}


M["r6_zero"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "How much do note-centred prior means add over priors centred at zero in a walk-forward loss-probability model?",
    "result": "Same model as E000008 (logistic and log-multiple average, sector effects) but every note term's prior mean set to 0 (sd 0.30). Dev AUC 0.6584 against 0.7100. Paired against E000008: -0.010757, year-clustered se 0.004509. The yearly differences are -0.0095, -0.0380, -0.0056, -0.0249, -0.0105 in decision years 5-9 and +0.0037, -0.0160, +0.0108, +0.0006, -0.0069 in years 10-14: the note-centred means pay while few outcomes are known (17 at the start of year 5) and are close to neutral once 200 or more are known. On later splits, where 577 or more outcomes are known from the first quarter, less should be expected from them.",
    "rationale": "Scored as E000011. E000008 is the same model with note-centred means; the paired difference comes from the series files of both (pair_03.txt).",
    "refs": ["E000011", "E000008", "file:" + REL + "pair_03.txt"],
    "evidence": {"eval_id": "E000011"},
    "tags": ["priors", "research-notes", "ablation"],
}

M["r7_pruned"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Does dropping the decision window (N10) and management rollover (N08) from the loss-probability model cost anything?",
    "result": "No. Removing both terms from E000008 gives dev AUC 0.7100 and calibration slope 0.984. Paired against E000008: +0.000569, year-clustered se 0.000995. Paired against the incumbent's dev evaluation E000001: +0.027379, year-clustered se 0.013613, ahead in 7 of 10 years.",
    "rationale": "Scored as E000012. E000008 is the model with both terms; E000001 is the incumbent on the dev split; paired differences in pair_03.txt. M000004 shows both terms absent in the joint logit and M000005 shows why the window looks predictive on its own.",
    "refs": ["E000012", "E000008", "E000001", "M000004", "M000005", "file:" + REL + "pair_03.txt"],
    "evidence": {"eval_id": "E000012"},
    "tags": ["days_to_decide", "management_rollover", "N08", "N10", "ablation"],
}

M["d3_levcommon"] = {
    "kind": "dead_end", "author": "I.5", "round": 1,
    "subtask": "Should leverage (note N05) carry one coefficient for all sectors at the note's size?",
    "result": "No. Replacing the split (prior 0.405 sd 0.15 in industrials, consumer discretionary, energy and materials, the note's sample; 0.20 sd 0.20 elsewhere) by one term with prior 0.405 sd 0.15 changes the dev score by -0.001920 against E000008 (year-clustered se 0.001210). In the joint logit on 570 labelled deals the slope per turn is 0.456 (se 0.168) in the note's three sectors and 0.013 (se 0.125) in the other five. Not settled: the split by time is as strong as the split by sector (early years about zero in both groups).",
    "rationale": "E000013 is the run with one leverage term, E000008 the run with the split; paired difference in pair_04.txt; sector slopes from explore3.txt, block E; the sector-by-time slopes (on log multiple) from explore5.txt, block c.",
    "refs": ["E000013", "E000008", "file:" + REL + "pair_04.txt", "file:" + REL + "explore3.txt", "file:" + REL + "explore5.txt"],
    "evidence": {"eval_id": "E000013"},
    "tags": ["leverage", "N05", "sector"],
}

M["d4_wide"] = {
    "kind": "dead_end", "author": "I.5", "round": 1,
    "subtask": "Do wider priors on the note terms (prior sds doubled) improve the walk-forward loss-probability model?",
    "result": "No. Doubling the prior sd of every note term in E000008 changes the dev score by -0.002620 (year-clustered se 0.001773); calibration slope falls from 0.971 to 0.902 and AUC from 0.7100 to 0.6948. Behind in 7 of 10 years.",
    "rationale": "E000014 is the run with doubled sds, E000008 the run with the sds set from each note's design; paired difference in pair_04.txt.",
    "refs": ["E000014", "E000008", "file:" + REL + "pair_04.txt"],
    "evidence": {"eval_id": "E000014"},
    "tags": ["priors", "shrinkage", "ablation"],
}

M["r8_control"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Red-team: is the dev gain of the note-prior model level (the base-rate prior) or skill (the terms)?",
    "result": "Mostly the terms. A control with the finalist's machinery and no terms at all (intercept with the 0.30 base-rate prior, logistic and log-multiple level averaged) has AUC 0.4948 and is +0.002014 against the incumbent's E000001 (year-clustered se 0.002985). The finalist E000015 is +0.025365 against this control (year-clustered se 0.011487, ahead in 7 of 10 years) and +0.027379 against the incumbent (se 0.013613). The terms lose in year 12 (-0.0578 on 28 deals, loss rate 0.179) and gain most in year 6 (+0.0855).",
    "rationale": "Scored as E000016 (the control). E000015 is the finalist on the dev split and E000001 the incumbent; paired differences from the series files (pair_05.txt).",
    "refs": ["E000016", "E000015", "E000001", "file:" + REL + "pair_05.txt"],
    "evidence": {"eval_id": "E000016"},
    "tags": ["red-team", "control", "level-vs-skill"],
}

M["f6_logmult"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Does the five-year multiple carry more information about the note terms than the loss flag does?",
    "result": "On the 570 labelled deals an OLS of log(multiple) on the eleven note terms gives the same signs as the logit of loss, with larger test statistics for several terms: quartile t -4.06 against logit z 1.81, premium -3.77 against 2.81, breadth -3.45 against 3.26, gp commitment 3.87 against -3.73. Residual sd 0.657, R2 0.150; log(multiple) has mean 0.305, sd 0.704 and 0.314 of it below zero. The gap for the sponsor quartile is larger than a threshold model implies: the quartile moves the size of wins more than the chance of a loss, so a log-multiple model overstates it for the loss probability.",
    "rationale": "Regressions by explore4.py, output explore4.txt, block b. Basis of the log-multiple half of the model scored as E000006.",
    "refs": ["file:" + REL + "explore4.txt", "E000006"],
    "evidence": art("explore4", [
        "OLS of log multiple on note terms: resid sd 0.657, R2 0.150",
        "quartile       -0.117   0.029  -4.06 |   1.81",
        "premium        -0.109   0.029  -3.77 |   2.81",
        "breadth        -0.109   0.032  -3.45 |   3.26",
        "gp              0.125   0.032   3.87 |  -3.73",
        "log multiple: mean 0.305 sd 0.704 skew 0.183 kurt 1.337 ; share<0 0.314",
    ]),
    "tags": ["multiple", "target", "latent-threshold"],
}

M["f7_drift"] = {
    "kind": "fact", "author": "I.5", "round": 1,
    "subtask": "Does the deal mix drift across decision years, and does the model's yearly mean probability follow the realised loss rate?",
    "result": "The mix drifts. From decision year 12 the finalist's mean probability sits above the running loss rate: 0.399, 0.379, 0.361 in years 12-14 against a running rate of about 0.318, while the realised loss rates were 0.179, 0.308, 0.333. Over years 5-14 the yearly deviation of the mean probability from the running rate correlates 0.174 with the realised deviation (10 years: not resolvable). The main mover is the sponsor quartile mix, which worsens from year 11 (trend t 4.19 over 20 years), with fewer first-time sponsors late (0.08 in years 17-19).",
    "rationale": "Table by yearmix.py (yearmix.txt): the finalist's probabilities on the public quarters, no score. Yearly term means are in drift.txt (drift.py). This is the open risk of the finalist E000015 on later data.",
    "refs": ["file:" + REL + "yearmix.txt", "file:" + REL + "drift.txt", "E000015"],
    "evidence": art("yearmix", [
        "12  28   0.399   0.185   0.319   0.179",
        "13  39   0.379   0.176   0.318   0.308",
        "14  36   0.361   0.159   0.318   0.333",
        "corr over years 5-14 of (mean p - running rate) with (loss rate - running rate): 0.174",
    ]),
    "tags": ["drift", "calibration", "sponsor_prior_quartile", "vintage"],
}

M["d5_sponsor"] = {
    "kind": "dead_end", "author": "I.5", "round": 1,
    "subtask": "Does a sponsor's own earlier realised record (known outcomes of its earlier deals) add to the prior-fund quartile?",
    "result": "No. Added to the note-term logit on 570 labelled deals, the sponsor's shrunk mean residual over its earlier known outcomes has coefficient -0.573 (se 2.192, z -0.26); 211 of the 570 deals have at least one earlier known outcome of the same sponsor. A one-way ANOVA of the logit residuals by sponsor (68 sponsors with 3 or more deals) gives F 1.191, p 0.156.",
    "rationale": "Computed by explore4.py, output explore4.txt, block a. No candidate was built on it.",
    "refs": ["file:" + REL + "explore4.txt"],
    "evidence": art("explore4", [
        "shrunk earlier residual mean (k=5): coef -0.573 se 2.192 z -0.26 dLL 0.03",
        "labelled rows with >=1 earlier known outcome of the same sponsor: 211 of 570",
        "one-way ANOVA of logit residuals by sponsor (>=3 deals, 68 sponsors): F=1.191 p=0.156",
    ]),
    "tags": ["sponsor", "track-record", "random-effects"],
}


M["final"] = {
    "kind": "result", "author": "I.5", "round": 1,
    "subtask": "Finalist of seat I.5 (independent arm): what does a walk-forward loss-probability model with note-centred priors, a logistic and log-multiple average and sector effects score on the selection split?",
    "result": "Finalist: groups/I/seat-5/cands/final_avg_sector_pruned/candidate.py. It learns from history alone (no fit). Ten note terms with Gaussian priors on the log-odds scale, centred on the research notes and weighted by each note's design: response days per doubling 0.405 sd 0.15 (N01); no request -0.431 sd 0.15 (N09); syndicate breadth per doubling 0.30 sd 0.30 (N02, shrunk hard); sponsor quartile step 0.263 sd 0.10 (N03); first-time sponsor 0 sd 0.30 (N04 not carried over); leverage per turn 0.405 sd 0.15 in the note's three sectors and 0.20 sd 0.20 elsewhere (N05); entry premium per 25% 0.336 sd 0.10 (N07); deal-to-fund excess per 5 points 0.47 sd 0.15 (N11); gp commitment per doubling -0.20 sd 0.30 (N12). Eight sector effects with prior 0 sd 0.30. Every quarter two posteriors are refitted on the outcomes known by then, a logistic regression of the loss flag and a linear regression of log(multiple) with a logistic link, and their log-odds are averaged. Dropped after testing: decision window (N10), management rollover (N08), not-reported flags, fee terms, site visits, board seats, data-room size, deck pages. Selection look (one of two used): valid, health gates passed, feedback.beats_incumbent_by_one_paired_se = true. Dev split, same file (E000015): AUC 0.7100, calibration slope 0.984; +0.027379 against the incumbent (year-clustered se 0.013613), of which +0.025365 is against a level-only control (se 0.011487). Not checked: whether the model's higher level in late decision years (worsening sponsor quartile mix) shows up in losses; whether N01 and N11 hold at their stated sizes (both sit about 2 se below the note in the public table and enter through their priors).",
    "rationale": "Scored on the selection split as E000017. The finalist rests on the research-note priors that survived checks on the public table (no request and response time, breadth shrunk, sponsor quartile, leverage in its sample sectors, entry premium, deal-to-fund excess, gp commitment), updated walk-forward from the known outcomes by an average of a loss-flag logistic and a log-multiple regression, plus shrunk sector effects. E000015 is the same file on the dev split. M000017 (control E000016) separates level from skill. M000004 is the joint logit that set which notes carry over. M000001, M000002 and M000003 are the angle's checks for breadth, gp commitment and response time. M000009 supports the sector effects, M000014 the pruning of window and rollover, M000010 and M000011 the dropped flags and conduct fields. M000019 states the open drift risk.",
    "refs": ["E000017", "E000015", "E000016", "M000017", "M000004", "M000001", "M000002", "M000003", "M000009", "M000014", "M000010", "M000011", "M000019"],
    "evidence": {"eval_id": "E000017"},
    "tags": ["finalist", "selection", "note-priors", "walk-forward", "co-investment"],
}


def main(argv):
    os.makedirs(os.path.join(HERE, "msgs"), exist_ok=True)
    for k in (argv[1:] or list(M)):
        m = M[k]
        assert len(m["subtask"]) <= 300, (k, "subtask", len(m["subtask"]))
        assert len(m["result"]) <= 2400, (k, "result", len(m["result"]))
        assert len(m["rationale"]) <= 1500, (k, "rationale")
        with open(os.path.join(HERE, "msgs", k + ".json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(m, f, indent=1)
        print("wrote", k, len(m["subtask"]), len(m["result"]))


if __name__ == "__main__":
    main(sys.argv)
