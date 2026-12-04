from post_tools import *
A = "I.3"
PCMD = "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-3/paired.py E000004 E000001 E000005 E000004 E000006 E000005 E000007 E000006 E000006 E000008 E000006 E000010 E000009 E000006 E000012 E000006 E000011 E000001 E000013 E000011 E000013 E000001 E000014 E000013 > groups/I/seat-3/paired_all.txt"
def pq(a, b):
    return quote("paired_all.txt", f"{a} - {b}:", end="years won " + quote("paired_all.txt", f"{a} - {b}:").split("years won ")[1].split()[0])
# M5 ordinal dead end
write("m05_ordinal.json", {
 "kind": "dead_end", "author": A, "round": 1,
 "subtask": "Does using the five-year multiple of resolved deals (cumulative logit with cuts near 1) improve the loss probability over a binary logit?",
 "result": ("No. Cumulative logit sharing its coefficients over the cuts 0.75, 0.9, 1.0, 1.15 and 1.35 of the multiple, with the same priors and sector effects as the binary model; P(loss) is its probability of a multiple below 1. "
            "Trained on all public outcomes outside the scored decision year (about 530): -0.18992 against -0.19006 for the binary model, paired difference +0.00014, year-clustered se 0.00170, ahead in 5 of 10 years. "
            "Walk-forward from history: -0.19352 against -0.19319, difference -0.00033, se 0.00180, ahead in 3 of 10 years. The extra information (about a third more than the binary outcome on paper) does not show up in the score."),
 "rationale": "E000014 (walk-forward) and E000007 (trained outside the scored year) are the cumulative-logit evaluations; E000013 and E000006 are their binary counterparts. M000004 is the fact that motivated the attempt and names the limit (the sponsor quartile breaks proportional odds). Paired numbers: paired_all.txt.",
 "refs": ["E000014", "E000013", "E000007", "E000006", "M000004", "file:groups/I/seat-3/paired_all.txt", "file:groups/I/seat-3/c11_wf_ordinal_sector_p2.py"],
 "evidence": {"eval_id": "E000014"}, "tags": ["multiple", "ordinal"]})
# M6 sponsor effect dead end
write("m06_sponsor.json", {
 "kind": "dead_end", "author": A, "round": 1,
 "subtask": "Is there a sponsor effect on outcomes, beyond sponsor_prior_quartile and gp_commitment, that a model could learn from the sponsor's resolved deals?",
 "result": ("None found. One-way analysis of variance of the residuals of log(multiple), after the ten note features, over 96 sponsors: F=1.184, p=0.132, intraclass correlation 0.030. "
            "The shrunk mean residual of a sponsor's earlier resolved deals, as a regressor for its later deals (211 deals have one): coefficient 0.038 (se 0.265), t=0.14. "
            "For comparison, on the same residuals the decision year has F=2.131, p=0.0093."),
 "rationale": "Computed by eda6.py; output in eda6.txt. The quotes are the sponsor ANOVA line, the time-respecting regressor line and the year ANOVA line.",
 "refs": ["file:groups/I/seat-3/eda6.py"],
 "evidence": {"artifact": REL + "eda6.txt", "command": CMD % ("eda6.py", "eda6.txt"),
              "quotes": [quote("eda6.txt", "sponsor ANOVA on OLS residuals", end="ICC=0.030"), quote("eda6.txt", "time-respecting sponsor shrunk mean residual", end="deals with prior info 211"),
                         quote("eda6.txt", "year ANOVA on OLS residuals", end="p=0.0093")]},
 "tags": ["sponsor"]})
# M7 add_ons dead end
write("m07_addons.json", {
 "kind": "dead_end", "author": A, "round": 1,
 "subtask": "Can note N06 (add-on acquisitions) be used at decision time, for example through a sponsor's add-on record on its resolved deals?",
 "result": ("No. add_ons is recorded with the outcome. It is not a sponsor trait: analysis of variance of add_ons by sponsor F=1.117, p=0.2292, and by sector F=1.028, p=0.4101. "
            "A sponsor's mean add_ons on its earlier resolved deals does not predict its later deals (211 of them): correlation -0.026 (p=0.702) with their add_ons, +0.015 (p=0.823) with log multiple, -0.061 (p=0.379) with loss."),
 "rationale": "Computed by eda9.py; output in eda9.txt (quotes: the two ANOVA lines and the three correlations).",
 "refs": ["file:groups/I/seat-3/eda9.py"],
 "evidence": {"artifact": REL + "eda9.txt", "command": CMD % ("eda9.py", "eda9.txt"),
              "quotes": [quote("eda9.txt", "add_ons by sponsor"), quote("eda9.txt", "add_ons by sector", end="p=0.4101"), quote("eda9.txt", "corr(sponsor past mean add_ons, add_ons)"),
                         quote("eda9.txt", "corr(sponsor past mean add_ons, log multiple)"), quote("eda9.txt", "corr(sponsor past mean add_ons, loss)")]},
 "tags": ["add_ons", "N06"]})
# M8 unused fields
write("m08_unused_fields.json", {
 "kind": "dead_end", "author": A, "round": 1,
 "subtask": "Do the fields no research note covers (company, process and presentation fields), interactions of the note signals, or deal-flow and market-heat proxies predict a loss once the note signals and the sector are in the model?",
 "result": ("None found. Each of 23 fields was added as quintile bins (plus a missing flag) to a model with the ten note features and sector dummies, tested on log(multiple) (F-test) and on loss (likelihood ratio). "
            "Smallest p-values: employees 0.0842 on the multiple, days_to_decide 0.1461 on loss. management_rollover 0.5601 and 0.6605; revenue_growth 0.8907 and 0.3656; customer_concentration 0.3319 and 0.9454. "
            "Seventeen pairwise interactions of the note signals: the smallest is syndicate x premium, 0.0355 on the multiple and 0.3612 on loss. Deals offered in the trailing four quarters: 0.8379 and 0.8755. "
            "Market heat (the year's mean sector_median_multiple against earlier years): 0.0772 and 0.0157, but it takes one value per year and there are 15 years with outcomes, so the deal-level p-value overstates it."),
 "rationale": "Computed by eda8.py; output in eda8.txt. Quotes: the lines for employees, days_to_decide, management_rollover, revenue_growth, customer_concentration, the syndicate x premium interaction, trailing deal flow and market heat.",
 "refs": ["file:groups/I/seat-3/eda8.py"],
 "evidence": {"artifact": REL + "eda8.txt", "command": CMD % ("eda8.py", "eda8.txt"),
              "quotes": [quote("eda8.txt", "employees (quintile bins)"), quote("eda8.txt", "days_to_decide (quintile bins)"), quote("eda8.txt", "management_rollover (quintile bins+miss)"),
                         quote("eda8.txt", "revenue_growth (quintile bins+miss)"), quote("eda8.txt", "customer_concentration (quintile bins+miss)"), quote("eda8.txt", "lsynd x prem"),
                         quote("eda8.txt", "deals in trailing 4 quarters"), quote("eda8.txt", "market heat (year mean secmed vs past)", end="p=0.0157")]},
 "tags": ["feature-scan"]})
# M9 no drift
write("m09_no_drift.json", {
 "kind": "fact", "author": A, "round": 1,
 "subtask": "Do the coefficients of the note signals drift over the fifteen decision years with known outcomes?",
 "result": ("No evidence of drift. Ten feature-by-trend interactions added to the model: F=1.161, p=0.314 on log(multiple); likelihood ratio 8.65 on 10 degrees of freedom, p=0.565 on loss. "
            "The largest single interaction is leverage in sectors 1, 4, 6 (t=-2.03 on the multiple, z=1.85 on loss): its effect is absent in years 0-7 and present in years 8-14, which one of ten interactions can do by chance."),
 "rationale": "Computed by eda7.py; output in eda7.txt (quotes: the two global tests). The split-half coefficients are in eda6.txt.",
 "refs": ["file:groups/I/seat-3/eda7.py", "file:groups/I/seat-3/eda6.txt"],
 "evidence": {"artifact": REL + "eda7.txt", "command": CMD % ("eda7.py", "eda7.txt"),
              "quotes": [quote("eda7.txt", "global drift F-test"), quote("eda7.txt", "global drift LR test")]},
 "tags": ["drift", "stationarity"]})
# M10 sector effects
write("m10_sector.json", {
 "kind": "fact", "author": A, "round": 1,
 "subtask": "Do sectors differ in loss risk after the note signals are accounted for?",
 "result": ("Yes, modestly. Analysis of variance of the residuals of log(multiple) by sector: F=2.998, p=0.0043; mean residuals -0.168 software, -0.149 industrials, +0.159 business services, +0.227 consumer staples, the other four within 0.06 of zero. "
            "Loss rates run from 0.176 (business services) to 0.433 (software). As sector effects with prior sd 0.3 in the binary model, trained outside the scored decision year: -0.19006 against -0.19168 without them, paired difference +0.00162, year-clustered se 0.00181, ahead in 7 of 10 years. The sector-by-year interaction is not significant (p=0.1775)."),
 "rationale": "Computed by eda6.py (eda6.txt: sector ANOVA and sector-year lines) and eda7.py (loss rates by sector). E000006 is the evaluation with sector effects, E000005 without; their paired difference is in paired_all.txt.",
 "refs": ["E000006", "E000005", "file:groups/I/seat-3/eda7.txt", "file:groups/I/seat-3/paired_all.txt"],
 "evidence": {"artifact": REL + "eda6.txt", "command": CMD % ("eda6.py", "eda6.txt"),
              "quotes": [quote("eda6.txt", "sector ANOVA on OLS residuals", end="var_between=0.0116"), quote("eda6.txt", "sector-year interaction", end="p=0.1775")]},
 "tags": ["sector"]})
# M11 value of the note priors
write("m11_prior_value.json", {
 "kind": "fact", "author": A, "round": 1,
 "subtask": "How much do note-centred priors add over a data-only fit when about 530 outcomes are available, and how tight should they be?",
 "result": ("Binary logit with sector effects, trained on all public outcomes outside the scored decision year and scored by the evaluator on the dev deals. "
            "Reference, priors centred on the notes (sd 0.12 to 0.20 for the large-sample notes, 0.40 for the premium whose coefficient is 1.5, 0.45 for N02 and N12): -0.19006, calibration slope 0.919. "
            "Data only, weak ridge: -0.19229; the reference is ahead by +0.00224, year-clustered se 0.00126. "
            "Prior sds doubled: -0.19128; the reference is ahead by +0.00122, se 0.00079. "
            "Prior sds halved: -0.18991, +0.00015 against the reference, se 0.00166, calibration slope 0.849. "
            "N02 and N12 replaced by sceptical priors that discount them for their 64 and 48 deals (syndicate 0.46 sd 0.21, GP commitment -0.35 sd 0.22): -0.18952, +0.00054 against the reference, se 0.00035, calibration slope 0.955. "
            "None of these differences reaches two standard errors."),
 "rationale": "E000006 reference, E000008 data only, E000010 sds doubled, E000009 sds halved, E000012 sceptical small-sample priors. Paired differences from the evaluator's per-deal files by paired.py, in paired_all.txt (quotes).",
 "refs": ["E000006", "E000008", "E000010", "E000009", "E000012", "M000001"],
 "evidence": {"artifact": REL + "paired_all.txt", "command": PCMD,
              "quotes": [pq("E000006", "E000008"), pq("E000006", "E000010"), pq("E000009", "E000006"), pq("E000012", "E000006")]},
 "tags": ["priors", "research-notes"]})
# M12 method
write("m12_method.json", {
 "kind": "method", "author": A, "round": 1,
 "subtask": "How can a model specification be scored out of sample with about 530 training outcomes, when the walk-forward dev split starts with 17 known outcomes?",
 "result": ("cand_base.py has two modes. WF learns from history only: the form that is scored walk-forward on every split. LOYO is a diagnostic for the dev split: fit() keeps the public table and predict() trains on every known outcome outside the decision year being scored, "
            "so each dev deal is scored by a model that has not seen its year but has about 530 outcomes, the regime of the later splits. The score still comes from the evaluator. "
            "mk.py writes a variant from key=value settings; paired.py compares two evaluations deal by deal with a year-clustered standard error from the evaluator's per-deal files; smoke.py runs the call sequence on the public table without scoring. "
            "A LOYO candidate is a diagnostic and must not be a finalist: on later splits it would never learn from new outcomes. The decisions about the specification were still taken with all public outcomes in view, so LOYO scores are not free of that."),
 "rationale": "Used for E000005 to E000010 and E000012 (LOYO) and E000011, E000013, E000014 (WF).",
 "refs": ["E000005", "E000012", "E000013", "file:groups/I/seat-3/mk.py", "file:groups/I/seat-3/paired.py", "file:groups/I/seat-3/smoke.py"],
 "evidence": {"artifact": REL + "cand_base.py"}, "tags": ["method", "validation"]})
