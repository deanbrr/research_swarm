from mkmsg import quote, write
A3 = "groups/I/seat-8/look3.txt"; A5 = "groups/I/seat-8/look5.txt"; A1 = "groups/I/seat-8/look1.txt"; A2 = "groups/I/seat-8/look2.txt"
PY = "uv run --no-project --python 3.12 --with numpy --with scipy python -B "
write("m1_notes_vs_data", {
 "kind": "fact", "author": "I.8", "round": 1,
 "subtask": "Which of the twelve research notes (N01-N12) hold in the public table, and at what size, when their signals enter one logit together?",
 "result": "Multivariate logit of loss on the notes' transformed signals, 570 matured deals (coefficient in log-odds, standard error, then the note's claim): syndicate breadth per doubling 0.372 (0.114) vs 0.916; GP commitment per doubling -0.417 (0.114) vs -0.799; entry premium per 25% 0.287 (0.104) vs 0.336; no information request -0.548 (0.224) vs -0.431; response days per doubling 0.090 (0.136) vs 0.405; prior quartile per step 0.177 (0.103) vs 0.263; first-time sponsor +0.245 (0.221) vs -0.357; rollover per 10 points 0.032 (0.054) vs -0.223; decision window per halving 0.013 (0.151) vs 0.336 (0.232 when alone); deal-to-fund hinge 0.002 (0.260) vs 0.470. Leverage per turn: 0.442 (0.176) in sectors 1, 4, 6 (the sample of N05) and 0.009 (0.130) in the other five sectors. N06 rests on add_ons, which is recorded after the decision.",
 "rationale": "Computed by look3.py on the public table; output in look3.txt. In-sample estimates, no evaluator score involved.",
 "refs": ["file:" + A3],
 "evidence": {"artifact": A3, "command": PY + "groups/I/seat-8/look3.py",
  "quotes": [quote(A3, "synd_log2      coef=  0.372", "synd_log2", "0.916"), quote(A3, "gp_log2        coef= -0.417", "gp_log2", "-0.799"),
             quote(A3, "first_time     coef=  0.245", "first_time", "-0.357"), quote(A3, "roll10         coef=  0.032", "roll10", "-0.223"),
             quote(A3, "dtd_halvings   coef=  0.013", "dtd_halvings", "0.336"), quote(A3, "dtf_hinge      coef=  0.002", "dtf_hinge", "0.470"),
             quote(A3, "sectors 1,4,6 n=199", "sectors 1,4,6", "0.176"), quote(A3, "other sectors n=371", "other sectors", "0.130")]},
 "tags": ["research-notes", "provenance", "logit"]})
write("m2_sponsor_dead_end", {
 "kind": "dead_end", "author": "I.8", "round": 1,
 "subtask": "Does a sponsor's own record in the table (the outcomes of its earlier deals) predict its later deals beyond sponsor_prior_quartile?",
 "result": "No. After the core signals and year effects, a deal's residual log multiple has correlation 0.030 with the leave-one-out mean residual of the same sponsor's other deals (556 deals) and 0.015 for sponsors with at least five other deals; one-way ANOVA across sponsors gives F 1.06, p 0.36; with only deals matured before the decision the correlation is -0.042 (211 deals).",
 "rationale": "Computed by look5.py on the 570 matured deals of the public table; output in look5.txt.",
 "refs": ["file:" + A5],
 "evidence": {"artifact": A5, "command": PY + "groups/I/seat-8/look5.py",
  "quotes": [quote(A5, "== sponsor effect", "sponsor effect", "(n=417"), quote(A5, "past-only sponsor mean resid", "past-only", "corr=0.065"),
             quote(A5, "anova sponsor F", "anova sponsor F", "1.0567799581485726")]},
 "tags": ["sponsor", "random-effect"]})
write("m3_cohort", {
 "kind": "fact", "author": "I.8", "round": 1,
 "subtask": "How large are decision-year cohort effects in the loss rate, and can a cohort's loss rate be forecast from the cohort five years earlier?",
 "result": "The 15 matured yearly loss rates have standard deviation 0.101 against 0.076 expected from binomial noise alone (chi-square 25.4 on 14 degrees of freedom). The correlation of a cohort's rate with the cohort five years earlier is 0.22 on ten pairs, the only lag available at decision time. The check asked for by the notes' 'Long-run level' method passes: nothing forecastable, so the level stays at the pooled matured rate.",
 "rationale": "Computed by look1.py on the public table; output in look1.txt.",
 "refs": ["file:" + A1],
 "evidence": {"artifact": A1, "command": PY + "groups/I/seat-8/look1.py",
  "quotes": [quote(A1, "yearly rates sd", "yearly rates sd", "0.07588446839394918"), quote(A1, "chi2 (14 df approx)", "chi2", "25.403406407090653"),
             quote(A1, "lag 5 corr", "lag 5 corr", "pairs 10")]},
 "tags": ["cohort", "level"]})
write("m4_shapes_dead_end", {
 "kind": "dead_end", "author": "I.8", "round": 1,
 "subtask": "Do the credit-risk shapes carried over from RiskCalc-type models (revenue growth risky at both ends, margin and size protective, leverage over entry multiple as distance to default) show in loss rates by tercile in both halves of the public table?",
 "result": "No. Loss rate by tercile (low, middle, high), years 0-7 then years 8-14: revenue_growth 0.315, 0.402, 0.234 then 0.264, 0.318, 0.324 (the middle tercile is never the lowest); ebitda_margin 0.296, 0.351, 0.309 then 0.341, 0.305, 0.306; employees 0.323, 0.333, 0.297 then 0.286, 0.319, 0.329; leverage over entry multiple 0.398, 0.286, 0.267 then 0.345, 0.304, 0.282, falling instead of rising because a high entry multiple goes with more losses.",
 "rationale": "Computed by look2.py on the 570 matured deals (tercile cuts from all matured deals); output in look2.txt.",
 "refs": ["file:" + A2],
 "evidence": {"artifact": A2, "command": PY + "groups/I/seat-8/look2.py",
  "quotes": [quote(A2, "revenue_growth    ", "A: 0.315", "0.324(n= 71"), quote(A2, "ebitda_margin    ", "A: 0.296", "0.306(n= 85"),
             quote(A2, "employees    ", "A: 0.323", "0.329(n= 79"), quote(A2, "lev_over_entry    ", "A: 0.398", "0.282(n= 85")]},
 "tags": ["riskcalc", "transformations"]})
