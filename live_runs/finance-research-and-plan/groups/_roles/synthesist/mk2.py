"""Builds the two conjecture messages and checks their lengths."""
import json


def chk(m):
    assert len(m["subtask"]) <= 300, ("subtask", len(m["subtask"]))
    assert len(m["result"]) <= 2400, ("result", len(m["result"]))
    assert len(m["rationale"]) <= 1500, ("rationale", len(m["rationale"]))
    print(m["kind"], "ok", len(m["subtask"]), len(m["result"]), len(m["rationale"]))


c1 = {
    "kind": "conjecture", "author": "synthesist", "round": 1,
    "subtask": "Is the learnable part of the return on this panel a sparse closed-form law (f01, f03, raw f05 and the hidden product f07 x f10, in units of each asset's volatility), so that writing down one extra term is worth more than any change of estimator?",
    "result": (
        "Joined: scout.1's table of marginal relations (M000005: eight of twelve features show nothing, all-linear R^2 0.0083) and of persistence (M000003), my two dev facts (M000083: the product f07 x f10 has IC 0.032, t 7.7, stable in five blocks, slow, unrelated to the known signals, and nothing else exists at second or third order; M000084: the effect is proportional to each asset's volatility), and two literatures that disagree on whether non-linear learners beat linear ones (finance M000030, M000032: yes; genomic prediction M000012, M000010: the estimator family matters little, and a sparse model wins only when the true effects are few). "
        "Mechanism: here the disagreement dissolves, because the non-linearity is ONE large term. No linear line can see it whatever its estimator; a generic non-linear learner has to find it among 78 pairwise terms at an R^2 of 0.0009 and pays estimation noise on the other 77. A candidate that simply writes the term down gets a fourth signal half the size of f01, nearly as slow and uncorrelated with it."
        "It predicts what the current lines do not: (1) the same candidate with and without the term differs in favour of the term in every third of dev, by about a tenth of the gross mean-to-deviation ratio on ordinary days (squared slow effect 118 + 20 becomes 118 + 20 + 32 bp^2), at a turnover close to that of f01 alone (0.34 for the three-term forecast book; 0.30 for an f01 rank book);(2) a 12-feature ridge or OLS and a 90-term second-order ridge both land BELOW the four-term law out of sample: the far-field accuracy law of M000001, sqrt(N h2 / (N h2 + M)) with N h2 about 540, gives 0.996 of the attainable accuracy for 4 terms and 0.93 for 90, and the 12-feature model lacks the term altogether; (3) no gain on the placebo split; (4) once the four terms are in, model changes stop paying and what is left is the trading rule."),
    "rationale": (
        "Method: explain the anomaly (why are eight of twelve features dead?) by a transplant from quantitative genetics, the exhaustive epistasis scan: feature = marker, next-day return = phenotype, every pairwise product tested against a multiple-comparison hurdle in place of a flexible learner (M000012 gives the transfer condition: n >> p leaves room to detect a low-order non-linearity)."
        "First test (dev, one stage): two candidates identical but for the term, each estimating its coefficients inside positions() from history only (expanding window, refit every 50 days; forecast = coefficients x day-demeaned f01, f03, raw f05 [and f07 x f10]; weights = forecast / vol), so days after a burn-in are out of sample. Killed if the with-term candidate's dev net Sharpe is not higher, if the paired daily difference has t below 1, or if its last-third Sharpe is lower. The same harness with all 12 features tests prediction (2). "
        "Most likely to break: (a) the product is heavy-tailed, so forecast-proportional weights load a few names (clip or rank it: rank IC 0.027); (b) a tenth of the ratio is not resolvable on a 355-day slice against a champion that already holds the other three terms: verifiable inside a first challenger, hardly as a later add-on; (c) it holds only in the dev segment (five stable blocks argue against)."
        "Refs: M000005, M000003 the anomaly; M000083, M000084 my facts; M000030, M000032 against M000012, M000010 the disagreement; M000001 accuracy law; M000069 netting of trades."),
    "refs": ["M000083", "M000084", "M000005", "M000003", "M000012", "M000010", "M000001", "M000030", "M000032", "M000069"],
    "confidence": 0.4,
    "tags": ["leap", "explain-the-anomaly", "transplant", "interaction", "f07", "f10", "sparse-law", "epistasis"],
}
chk(c1)
json.dump(c1, open("msg_c1.json", "w", encoding="utf-8"), indent=1)

c2 = {
    "kind": "conjecture", "author": "synthesist", "round": 1,
    "subtask": "Is the common daily level of f09 a regime clock that moves the edge between f01 and f03, and does it explain why f03 (the incumbent's only signal) faded at the end of dev?",
    "result": (
        "Joined: two items scout.1 left unexplained, f09 being 79% a common daily level with no cross-sectional content (M000003) and f03's relation falling to 0.005 in days 1200-1499 (M000007), with a table I computed on dev (scan11_out.txt; descriptive, not scored). By quintile of the f09 daily mean (state means -1.05, -0.32, +0.13, +0.56, +1.27) the mean daily IC of f01 is 0.049, 0.050, 0.049, 0.065, 0.080; of f03 0.033, 0.024, 0.035, 0.028, 0.004; of f06 0.030, 0.017, 0.022, 0.011, -0.007 (s.e. about 0.009 per cell); the f07 x f10 product does not move (0.042 to 0.038). In the last 150 dev days the f09 level averaged +0.68 and f03's IC was -0.005. "
        "Mechanism: a feature that carries nothing across assets can matter only as a clock. If it is the generator's regime variable, the high state switches f03 off and amplifies f01. On dev this is worth little to a four-term book, because f03 is a small part of it; taken alone it is NOT a large gain. It becomes one in a single case: held-out stretches that stay in the high state, where a frozen fit keeps paying turnover for a dead f03, and where the incumbent, which is f03 alone, has no edge at all. "
        "It predicts what the current lines do not: the incumbent's score on a slice falls with that slice's mean f09 level; f03's fade is a state, not a decay, and returns when the level falls; a gate of two numbers (coefficients of f01 and f03 linear in a smoothed f09 level) helps in high-level stretches and is neutral elsewhere."),
    "rationale": (
        "Method: join of a data anomaly (M000003: f09's structure) with a far-field transfer result. M000016 (across-breed prediction: a fit made in one setting scores about zero in another) with setting = f09 state; M000024 (fixed-share mixing of two experts, 'f03 on' and 'f03 off') is the fallback if a switch exists but f09 is not it. "
        "Honest weight of the evidence: top-minus-bottom quintile contrasts are f01 +0.031, f03 -0.028, f06 -0.037, each with s.e. about 0.013 (|t| 2.2 to 2.8); f03 and f06 are 0.70 correlated, so they are not two confirmations; and these are the largest f09 cells of scans with hundreds of cells (M000007: 6 of 144 outside the 95% band, 7.2 expected; my 288-cell scan, scan10_out.txt: 14 outside, 14.4 expected; M000083 found no gating of the product). f01 and f06 show the pattern in both halves of dev; f03 only in the second (correlation of its daily IC with the level -0.001, then -0.088). What lifts this above a scan artefact is only that f09 was singled out as different in kind before any scan. "
        "First test (dev, one stage): the four-term candidate with coefficients fitted on an expanding window inside positions(), with and without the two-number gate. Killed if the gate does not raise the dev net Sharpe in at least two of the three sub-periods, or if the fitted gate coefficients change sign between the halves of dev. Most likely to break: it is noise, and even if real the gain on a 355-day slice is below what the gate can resolve."),
    "refs": ["M000003", "M000007", "M000083", "M000016", "M000024",
             "file:groups/_roles/synthesist/scan11_out.txt", "file:groups/_roles/synthesist/scan10_out.txt"],
    "confidence": 0.04,
    "tags": ["leap", "join", "f09", "regime", "f03", "incumbent", "gating"],
}
chk(c2)
json.dump(c2, open("msg_c2.json", "w", encoding="utf-8"), indent=1)
