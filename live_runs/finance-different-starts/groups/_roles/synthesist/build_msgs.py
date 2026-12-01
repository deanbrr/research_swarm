"""Builds the synthesist's two round-1 conjecture messages as JSON files and prints the field lengths."""
import json

m1 = {
    "kind": "conjecture", "author": "synthesist", "round": 1,
    "subtask": (
        "Should the daily book be scaled to gross 1 at all? Would forecast-proportional weights at one fixed scale "
        "(ordinary-day gross near 0.7, the cap binding only on f05 burst days) beat the same forecast normalised to gross 1 "
        "every day, under a Sharpe ratio that counts every day?"),
    "result": (
        "Inverted assumption: the incumbent, and any book built like it, divides each day's weights by sum|w|, so gross is 1 every "
        "day. Joined: M000005 (f05 has the same slope on burst and ordinary days, +4.9 and +3.9 bp per unit, so the SCALE of a "
        "forecast is the scale of its expected return; a within-day rank or z-score removes it), M000004 (the other relations are "
        "linear, decile means monotone, so this holds for the whole forecast), CANDIDATE.md (a book with gross below 1 is kept as "
        "it is) and the objective (Sharpe over all days: indifferent to a constant scale, not to one that changes by day).\n"
        "Mechanism: with independent days, the Sharpe of the period is largest when day t's book is scaled by g_t proportional to "
        "m_t/(v_t + m_t^2), m_t and v_t being the mean and variance of that day's return. For w = forecast/(K sigma_i^2), m_t/v_t "
        "is the same every day, so ONE fixed K is optimal up to the factor 1/(1 + s_t^2), where s_t^2 = sum_i (mu_i/sigma_i)^2 is "
        "the day's squared Sharpe. Gross 1 instead divides by the day's forecast dispersion: it bets least per unit of forecast when the "
        "cross-section holds most signal. On burst days the factor bites: s^2 is about 40*(48.9/186)^2 = 2.8 (M000005) against "
        "about 0.2 on an ordinary day (13 bp of fitted sd), so a burst day deserves about 1.2 to 1.6 times an ordinary day's gross: "
        "not the 4 times its expected return suggests (Sharpe books the lumpy gain as variance) and not the 1.0 times a gross-1 "
        "book gives it. With burst days at the cap, ordinary gross belongs near 0.6-0.8.\n"
        "Predicts, unlike the current lines: (a) same forecast, same smoothing: fixed K with mean ordinary gross 0.7 beats daily "
        "gross 1 by 1-3% of dev net Sharpe, with LOWER turnover (shorter trips in and out of burst books) and active_fraction above "
        "0.95; (b) the optimum in ordinary gross is interior and shallow, about 0.65-0.85; (c) weighting burst days MORE than this "
        "(a still smaller ordinary book, a more concentrated burst book) lowers Sharpe although it raises the return per unit of "
        "gross. Corollary: if f01's slope does move with c[t] (M000007), that belongs in the forecast scale, hence in the day's "
        "gross. This is a small gain, not a large one. What makes it testable is that the two books differ only by a daily scale, "
        "so their paired difference is nearly free of noise."),
    "rationale": (
        "Method: invert (the shared assumption 'gross 1 every day', and mean return or IC as the proxy for Sharpe). M000005 gives "
        "the burst scale and the equal slope of f05 on both kinds of day; M000004 the linear form and the sizes (17 bp fitted "
        "against 186 bp of noise); M000007 the day-level state c[t] for the corollary; context/CANDIDATE.md the rule that a smaller "
        "book is kept. FIRST TEST (two dev evaluations, one stage): one forecast (pooled slopes of M000004 on f01, f03, f07*f10, "
        "lightly smoothed; f05 added on burst days only). A: weights/sum|w| every day. B: weights/K, K = trailing mean of "
        "sum|forecast| over ordinary days divided by 0.7, burst days left to the evaluator's cap. KILLED if B's dev net Sharpe is "
        "not at least 1% above A's, or if B's active_fraction is below 0.9. If it survives, ordinary gross 0.6, 0.7, 0.8, 0.9: the "
        "prediction is a shallow maximum inside that range. Most likely to break: the effect is second order (forecast dispersion "
        "varies only modestly from day to day), so a change of smoothing can mask it; below about 0.6 some days fall under the "
        "gross of 0.5 that active_fraction counts, and K must come from history only and track slowly, or a drift of feature scale "
        "on held-out data does the same; a 355-day slice holds about 20 burst days, so the burst part is noisy there. The sizes "
        "are my expectation from the scout's numbers and a private dry run of the arithmetic (seat directory, scratch/): not "
        "evaluator scores."),
    "refs": ["M000005", "M000004", "M000007", "file:context/CANDIDATE.md"],
    "confidence": 0.15,
    "tags": ["leap", "invert", "position-sizing", "gross-exposure", "burst-days", "sharpe", "normalisation"],
}

m2 = {
    "kind": "conjecture", "author": "synthesist", "round": 1,
    "subtask": (
        "Is the cost-optimal trading rule here a per-asset no-trade band (the solution of the proportional-cost control problem), "
        "applied to ONE target that includes the f05 burst days, and does it beat EMA smoothing of the slow signals plus a "
        "separate one-day burst overlay?"),
    "result": (
        "Transplant from inventory and cash-balance theory (proportional adjustment costs: Eppen-Fama 1969; in trading form "
        "Martin-Schoeneborn 2011): when adjusting costs a fixed amount PER UNIT and being off target costs quadratically, the "
        "optimal policy is not partial adjustment (an EMA, optimal for quadratic costs) but inaction inside a band and a move to "
        "the NEAREST EDGE outside it. Mapping: an asset's forecast = the moving target (demand); its weight = the stock; 10 bp per "
        "unit of turnover = the proportional ordering cost; idiosyncratic variance = the holding cost. Joined: M000002 (after the "
        "market is removed the 780 residual correlations are noise, sd 0.027 against 0.026), which splits the 40-asset problem into "
        "40 copies of ONE scalar problem; M000003 (lag-1 autocorrelation 0.948 for f01, 0.896 for f03) and M000006 (0.90 for the "
        "rank of f07*f10): the target is nearly an AR(1), phi about 0.94; M000004 and M000006 (slopes that put the cross-sectional "
        "sd of the daily forecast near 13 bp), which fix the only dimensionless number of that problem, c = cost / forecast sd = "
        "about 0.75; M000005 (a burst day is a one-day jump of the same target).\n"
        "My numerical solution of the scalar problem (artifact: a model computation, no dev data): of the zero-cost value of "
        "mean net reward over rms position, untreated tracking keeps 0.79, the best EMA 0.86, the optimal policy 0.88; the optimal "
        "policy is a band of half-width about 0.3 forecast sd, and a constant-width band attains it.\n"
        "Predicts, unlike the current lines: (a) on the same forecast the band beats the best EMA half-life by about 2% of net "
        "Sharpe and no EMA setting closes the gap; (b) put on ONE target that also holds the burst-day f05 forecast, the same band "
        "replaces the separate overlay: positions go to the near edge on the burst day and come back only to the near edge the day "
        "after, which shortens each of the 84 round trips in dev; a further 1% or so, with turnover down by about a fifth; (c) the "
        "band is the CEILING of the scalar problem: per-signal half-lives, 'aim' portfolios and reweighting slow against fast "
        "signals will land within noise of it, i.e. roughly a tenth of the slow book's frictionless Sharpe is lost to costs for "
        "good. A small gain, not a large one; (c) says where the trading rule stops paying."),
    "rationale": (
        "Method: transplant (operations research, singular stochastic control). M000002 contributes separability across assets; "
        "M000003 and M000006 the persistence phi; M000004 and M000006 the slopes that set c; M000005 the burst jump; the URL is "
        "the trading form of the result (a 'buffer' the price must cross before a trade); the artifact is the output of my "
        "value-iteration solver (leap2_scalar_control.py). __LEAP1__ is a different mechanism (sizing); the two should add. FIRST "
        "TEST (two dev evaluations, one stage), same forecast and same sizing in both. A: EMA of the slow forecast at its best "
        "half-life plus a one-day burst overlay. B: per asset w <- w + sign(d)*max(|d| - h, 0), d = target - w, h = 0.3 x the "
        "cross-sectional sd of the slow target, the target including the burst day. KILLED if B is not at least 1.5% above A in "
        "dev net Sharpe. A surprise the other way (B more than 6% above A, or a rule beating the band by more than 1%) means the "
        "scalar model is wrong: worth knowing too. Most likely to break: the gross cap couples the assets on burst days; three "
        "persistences are not one AR(1); the rule is path dependent, so the candidate must keep its book as module state that "
        "mirrors the evaluator (subtract the mean, cap gross at 1) and start from an empty book at the first call of each split, "
        "as the evaluator does; replaying the whole history on every call would exceed the 120 s budget. The sizes in (a) and (b) "
        "are my expectation, not evaluator scores."),
    "refs": ["M000002", "M000003", "M000004", "M000006", "M000005", "__LEAP1__", "https://arxiv.org/abs/1103.4934",
             "file:groups/_roles/synthesist/leap2_scalar_control.py"],
    "evidence": {
        "artifact": "groups/_roles/synthesist/leap2_scalar_control.txt",
        "command": ("uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/_roles/synthesist/leap2_scalar_control.py "
                    "> groups/_roles/synthesist/leap2_scalar_control.txt   (from the run directory; about 3 minutes; reads no data file)"),
        "quotes": [
            "phi=0.94 c=0.75 untreated=0.792 best_EMA=0.864 (half-life 1.5) best_band=0.883 (k=0.9, h=0.30) optimal=0.883 turnover_per_gross=0.138",
            "optimal no-trade interval at forecast a=0: [-0.30, +0.30]  a=1: [+0.63, +1.23]  a=2: [+1.55, +2.18]",
            "gain of the optimal policy over the best EMA: +2.2% ; over the best constant band: -0.0%",
        ],
    },
    "confidence": 0.12,
    "tags": ["leap", "transplant", "no-trade-band", "transaction-costs", "turnover", "optimal-control", "burst-days", "limit"],
}

import sys

# the id of the first conjecture, once posted, is passed as the only argument and replaces the placeholder in the second
leap1_id = sys.argv[1] if len(sys.argv) > 1 else "M000010"
m2["rationale"] = m2["rationale"].replace("__LEAP1__", leap1_id)
m2["refs"] = [leap1_id if r == "__LEAP1__" else r for r in m2["refs"]]

for name, m in (("leap1_sizing.json", m1), ("leap2_band.json", m2)):
    with open(name, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=True)
    print(name, "subtask", len(" ".join(m["subtask"].split())), "(limit 300)", "result", len(m["result"].strip()), "(limit 2400)",
          "rationale", len(m["rationale"].strip()), "(limit 1500)",
          "non-ascii:", sorted({ch for k in ("subtask", "result", "rationale") for ch in m[k] if ord(ch) > 127}))
