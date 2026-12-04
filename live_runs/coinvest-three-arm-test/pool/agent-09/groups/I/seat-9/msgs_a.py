from mkmsg import build
RUNCMD = "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-9/"
build("m4_fact_multiple", {
 "kind": "fact", "author": "I.9", "round": 1,
 "subtask": "Does the five-year multiple in history carry usable information about the odds of a loss beyond the loss flag, and do the same slopes hold at every cut of the multiple?",
 "result": "Cumulative-logit fits of 1[multiple < c] at seven cuts c = 0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0 on the 570 deals with a known outcome, ten note features. Sponsor quartile is not proportional across cuts: an extra quartile slope on the cuts above 1 has LR 4.45 on 1 df, and with it the quartile slope at the loss line is +0.676 against +0.986 under plain proportional odds; a better previous fund moves the size of the wins more than the odds of a loss, so a regression of the multiple itself would overstate the quartile effect on losses. An extra slope above 1 for all ten features together: LR 11.82 on 10 df. Leave-one-decision-year-out log-likelihood of the held-out losses per deal (15 folds, about 530 training deals each, note priors): binary logit -0.58232; seven cuts with the extra quartile slope -0.57962, a difference of +0.00270 with a year-clustered se of 0.00232; slopes fixed at the trusted notes -0.57967.",
 "rationale": "Computed by explore7.py (fitter in ordfit.py, gradient checked) on train.npz; output in explore7.txt. The held-out log-likelihood is a diagnostic on the public table, not an evaluator score, and the prior means were set with the whole table in view (M000001).",
 "refs": ["M000001", "file:groups/I/seat-9/explore7.py", "file:groups/I/seat-9/ordfit.py"],
 "evidence": {"artifact": "groups/I/seat-9/explore7.txt", "command": RUNCMD + "explore7.py",
              "quotes": ["cuts 0.6..1.6: extra slope for quartile, step           LR=  4.45 df=1",
                         "gamma=[0.443]  quart loss-slope +0.676",
                         "cuts 0.6..1.6: extra slope for all ten, step            LR= 11.82 df=10",
                         "binary sd x1 (c03)     mean loglik -0.58232",
                         "ord7 q-step x1         mean loglik -0.57962   minus c03 +0.00270 (year-clustered se 0.00232",
                         "binary fixed           mean loglik -0.57967   minus c03 +0.00266 (year-clustered se 0.00465"]},
 "tags": ["multiple", "proportional-odds", "sponsor-quartile"]})
build("m5_fact_calibration", {
 "kind": "fact", "author": "I.9", "round": 1,
 "subtask": "Are the probabilities of the note-prior regressions calibrated on held-out decision years of the public table?",
 "result": "Leave-one-decision-year-out fits on the 570 known deals, then a logistic regression of the held-out losses on the held-out log-odds (slope 1 when calibrated). Binary logit with note priors: slope 0.807 (se 0.123), mean probability 0.314 against a loss rate of 0.314. Slopes fixed at the trusted notes: 0.763 (se 0.112). Ordinal version with seven cuts: 0.853 (se 0.128). Every variant is below 1 by 1.2 to 2.1 standard errors: the probabilities are somewhat too spread, which fits the joint fit of M000001, where response days (N01) and the deal-to-fund hinge (N11) come out below their notes. The variants share the same 570 outcomes, so these are not independent confirmations.",
 "rationale": "Computed by explore9.py on train.npz; output in explore9.txt. Standard errors come from the inverse Hessian of the calibration fit and ignore clustering by decision year. M000001 is the joint fit referred to.",
 "refs": ["M000001", "file:groups/I/seat-9/explore9.py"],
 "evidence": {"artifact": "groups/I/seat-9/explore9.txt", "command": RUNCMD + "explore9.py",
              "quotes": ["binary sd x1 (c03)   held-out loglik -0.58232  calibration intercept -0.137 slope 0.807 (se 0.123)  mean p 0.314 vs loss rate 0.314",
                         "binary fixed         held-out loglik -0.57967  calibration intercept -0.169 slope 0.763 (se 0.112)  mean p 0.315 vs loss rate 0.314",
                         "ord7 q-step x1       held-out loglik -0.57962  calibration intercept -0.091 slope 0.853 (se 0.128)  mean p 0.311 vs loss rate 0.314"]},
 "tags": ["calibration", "leave-one-year-out"]})
