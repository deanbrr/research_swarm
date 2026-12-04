import os
from mkmsg import build, HERE
RUNCMD = "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-9/"
def line(fname, prefix, upto=None):
    for ln in open(os.path.join(HERE, fname)).read().splitlines():
        if ln.startswith(prefix):
            return ln if upto is None else ln[:ln.index(upto) + len(upto)]
    raise KeyError(prefix)

build("m6_deadend_ordinal", {
 "kind": "dead_end", "author": "I.9", "round": 1,
 "subtask": "Does a cumulative-logit likelihood on cuts of the five-year multiple beat the binary loss likelihood, with the same note priors, when scored walk-forward on the dev split?",
 "result": "No measurable gain. Seven cuts of the multiple (0.6 to 3.0) with an extra sponsor-quartile slope on the cuts above 1, same priors as the binary logit: dev -0.19416 (se 0.00961) against -0.19369 for the binary logit (E000006). With every prior sd halved: -0.19305 ordinal (E000009) against -0.19313 binary (E000012); the two are per-deal twins (correlation 0.998). Without the extra quartile slope: -0.19420 (E000013), correlation 0.9997 with the version that has it. Year-by-year differences change sign. The extra information in the multiple that shows in the leave-one-year-out diagnostic of M000004 (about 530 training deals) does not show at dev history sizes (17 to 392 known outcomes), so the simpler binary likelihood was kept.",
 "rationale": "E000008 is the ordinal candidate (c05_ord7_q.py); E000006 its binary counterpart; E000009 and E000012 the pair with halved prior sd; E000013 the plain proportional-odds version. M000004 is the offline diagnostic that motivated the test.",
 "refs": ["E000008", "E000006", "E000009", "E000012", "E000013", "M000004", "file:groups/I/seat-9/c05_ord7_q.py"],
 "evidence": {"eval_id": "E000008"},
 "tags": ["multiple", "ordinal", "likelihood"]})

build("m7_deadend_unlisted", {
 "kind": "dead_end", "author": "I.9", "round": 1,
 "subtask": "Do any of the signals that no research note mentions (data room, deck pages, site visits, board seats, auction rounds, adviser tier, fee terms, region, sector, growth, margin, customer concentration, CEO tenure, age, employees) predict losses in the public table?",
 "result": "Nothing that stands out. 33 unlisted signals and transforms were added one at a time to the ten note features (cumulative-logit fit on seven cuts of the multiple, flat prior on the added slope, 570 known deals). Largest drops in penalised deviance (about chi-square with 1 df if the signal is null): 7.66 for a consumer-staples dummy, 4.00 for log customer concentration, 3.19 for a business-services dummy, 3.05 for management rollover; every other one is below 2.5, e.g. auction rounds 0.41, data room size 0.00. With 33 tries a largest value of 7.66 is not remarkable. None was added to a candidate.",
 "rationale": "Computed by explore8.py on train.npz; output in explore8.txt. An earlier pass with the binary loss likelihood (explore3.py, explore3.txt) found no added signal with |z| above 1.5 either. In-sample on the public table; no held-out check was possible.",
 "refs": ["file:groups/I/seat-9/explore8.py", "file:groups/I/seat-9/explore3.txt"],
 "evidence": {"artifact": "groups/I/seat-9/explore8.txt", "command": RUNCMD + "explore8.py",
              "quotes": [line("explore8.txt", "sector_5"), line("explore8.txt", "log_customer_concentration", "slope=+0.143"),
                         line("explore8.txt", "sector_3"), line("explore8.txt", "management_rollover", "slope=+0.056"),
                         line("explore8.txt", "auction_rounds"), line("explore8.txt", "log_data_room_size")]},
 "tags": ["unlisted-signals", "feature-scan"]})

build("m8_deadend_sponsor", {
 "kind": "dead_end", "author": "I.9", "round": 1,
 "subtask": "Does a sponsor's own history (its earlier known outcomes, its earlier quartiles, how many deals it has shown) predict losses beyond the current sponsor_prior_quartile?",
 "result": "Not usably. The quartile changes within a sponsor as new funds arrive (74 of the 92 sponsors with more than one deal show a change). On the 570 known deals, 211 have at least one earlier known outcome of the same sponsor; the shrunk mean of those earlier loss residuals lowers the penalised deviance by 1.12 (slope -0.080 per sd, the wrong sign for persistent skill) and the shrunk earlier log multiple by 0.12. Two weak hints, each about p 0.03 among roughly 45 things tried and not used: the mean earlier quartile minus the current one (+0.167 per sd, drop 4.72) and the number of deals the sponsor showed in the last two years (+0.165 per sd, drop 4.65).",
 "rationale": "Computed by explore10.py on train.npz; output in explore10.txt. Each feature uses only what is known at the decision quarter. In-sample on the public table.",
 "refs": ["file:groups/I/seat-9/explore10.py"],
 "evidence": {"artifact": "groups/I/seat-9/explore10.txt", "command": RUNCMD + "explore10.py",
              "quotes": [line("explore10.txt", "sponsors with >1 deal", "change of quartile: 74"),
                         line("explore10.txt", "known deals with at least one earlier known outcome"),
                         line("explore10.txt", "shrunk past loss residual of sponsor"),
                         line("explore10.txt", "shrunk past log-multiple of sponsor"),
                         line("explore10.txt", "mean earlier quartile minus current"),
                         line("explore10.txt", "log(1+deals of sponsor in last 2 years)")]},
 "tags": ["sponsor", "feature-scan"]})

build("m9_result_width", {
 "kind": "result", "author": "I.9", "round": 1,
 "subtask": "How much does the note-prior regression depend on the width of its priors, and on prior means that were set after looking at the public outcomes?",
 "result": "Control candidate: every usable note at face value as the prior mean (the full size of the tiny-sample notes N02 and N12, and N04, N08, N10 included), prior sd set only by the kind of sample behind the note (0.15-0.20 large multivariate, 0.45 tiny, 0.20-0.35 survey, one-variable comparison, other population), twelve features, outcomes update the priors each quarter. Dev -0.19581 (se 0.00913), calibration slope 0.746: 0.0016 behind the version whose means used the table (E000008, -0.19416) and well ahead of the same face-value means with fixed slopes (E000004, -0.21222). Fitted on the whole public table its slopes end where the tuned version's do (syndicate +0.346 vs +0.356, GP commitment -0.329 vs -0.322, rollover +0.021, decision window +0.078). Width, same means: prior sd x0.5 -0.19305 (E000009), x1 -0.19416 (E000008), x2 -0.19817 (E000010). Deal-weighted over dev years 10-14 from brier_by_year, x0.5 and x1 are level (0.2018 and 0.2019), so the lead of the tight priors comes from the years with few known outcomes.",
 "rationale": "E000011 is the face-value control (c10_ord7_q_apriori.py); E000008 the tuned-means version; E000004 the fixed face-value notes of M000002; E000009 and E000010 the width variants. Full-table modes are in functest_c10.txt and functest_c05.txt. The years 10-14 figures are my own deal-weighted averages of the evaluator's brier_by_year values.",
 "refs": ["E000011", "E000008", "E000004", "E000009", "E000010", "M000002", "file:groups/I/seat-9/functest_c10.txt", "file:groups/I/seat-9/functest_c05.txt"],
 "evidence": {"eval_id": "E000011"},
 "tags": ["priors", "sensitivity", "control"]})
