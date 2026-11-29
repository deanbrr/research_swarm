import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "posts")
os.makedirs(OUT, exist_ok=True)

BESSON = "https://arxiv.org/abs/2102.01421"
VORO = "https://users.aalto.fi/~vorobys1/SP13.pdf"
LORENZ = "https://www-leland.stanford.edu/~boyd/papers/pdf/rmvbBookChapter.pdf"
HERB = "https://link.springer.com/content/pdf/10.1023/A:1007424614876.pdf"
GARI = "https://arxiv.org/abs/0805.3415"
GNEI = "https://stat.uw.edu/sites/default/files/files/reports/2004/tr449.pdf"
RAFT = "https://stat.uw.edu/sites/default/files/files/reports/2003/tr440.pdf"
SADI = "https://www.eurecom.fr/publication/1474/download/cm-sadita-041107.pdf"
ZAKH = "https://arxiv.org/abs/2608.06036"
CHEN = "https://arxiv.org/abs/1009.5331"

MAP = ("MAPPING: channels=the 40 units; steering vector=expected-outcome vector built from covariates; "
       "noise covariance=outcome covariance; snapshots=periods; output SNR (a power ratio)=square of the per-period "
       "mean/std score before change charges, so a loss of x dB multiplies the score by 10^(-x/20). ")

posts = []

def P(n, subtask, result, rationale, url, quote, tags):
    posts.append((n, {
        "kind": "source", "author": "scout.3.3", "round": 1,
        "subtask": subtask, "result": result, "rationale": rationale,
        "refs": [url], "evidence": {"url": url, "quote": quote}, "tags": tags}))

P(1,
  "Far field (array signal processing): how much output mean-to-noise ratio is lost when max-ratio weights use a covariance estimated from K snapshots of N channels (sample matrix inversion)?",
  MAP +
  "LAW (Besson 2021 overview, arXiv v3 Aug 2021, restating Reed-Mallett-Brennan 1974): with weights proportional to S^-1 v, S the sample "
  "covariance of K i.i.d. complex Gaussian snapshots that do NOT contain the wanted signal, v known exactly, the ratio "
  "(achieved SNR)/(optimal SNR) is Beta(N-1, K-N+2) with density independent of the true covariance, and mean (K-N+2)/(K+1); "
  "mean loss is 3 dB at K = 2N-3. Illustrated there for N=16. "
  "MY ARITHMETIC from that formula at N=40 (not in the paper): K=77 -> 0.50 (-3.0 dB, score x0.71); K=120 -> 0.68 (-1.7 dB, x0.82); "
  "K=250 -> 0.845 (-0.73 dB, x0.92); K=500 -> 0.92 (-0.35 dB, x0.96); K=1500 -> 0.974 (-0.11 dB, x0.987). "
  "The paper also notes that exploiting known structure of the covariance (persymmetry) roughly halves the samples needed (about N). "
  "TRANSFER CONDITIONS: (a) the law assumes the direction v is exact, so it prices covariance error only: at K=1500, N=40 that error "
  "costs about 1% of the score, which means the binding error here would be the direction, not the covariance; (b) Gaussian i.i.d. "
  "snapshots with a covariance that is the same in training and use; the same paper shows the loss is worse for Student-t snapshots "
  "and under covariance mismatch (see companion post); (c) derived for complex data; I did not find the real-valued version stated, "
  "only the halved-parameter persymmetric case; (d) a short rolling window makes K small on purpose and puts you back on the steep "
  "part of the curve.",
  "Read in full (pdf text) " + BESSON + " : sections 3.1-3.3 give the Beta law, its mean, and the 2N-3 rule; the N=40 figures are my own evaluation of the quoted mean formula.",
  BESSON,
  "training samples are necessary to achieve an average SNR 3dB below the optimum SNR",
  ["far-field", "beamforming", "sample-matrix-inversion", "RMB-rule", "covariance", "sample-size"])

P(2,
  "Far field (array signal processing): when does an adaptive max-ratio combiner cancel its own wanted signal (self-nulling), and do heavy-tailed snapshots break the Gaussian sample-size law?",
  MAP +
  "FINDINGS (Besson 2021): (1) Self-nulling. If the training snapshots contain the wanted signal (covariance = noise + P v v^H; the "
  "'MPDR' case), the SNR-loss variable has the same form as the signal-free case but with the unfavourable term multiplied by "
  "(1 + SNRopt), SNRopt being the optimal per-snapshot output SNR; plotted at N=16, K=2N the loss distribution moves to very low "
  "values as SNRopt grows, and the number of samples needed for convergence increases with SNRopt. Vorobyov 2013 (separate post) "
  "says the 2N rule 'does not hold' in that case. (2) Heavy tails. For Student-distributed training snapshots the loss is "
  "stochastically worse than Gaussian, the gap grows with K, and the Gaussian law is recovered as the degrees of freedom go to "
  "infinity (figures at N=16, K=2N). (3) Covariance mismatch between training and use also degrades the loss. "
  "TRANSFER CONDITIONS: self-nulling scales with (1+SNRopt) PER SNAPSHOT. If the per-period squared mean/std ratio of the best "
  "combination is small (for a per-period ratio r, SNRopt = r^2; e.g. r=0.1 gives 1.01), the factor is close to 1 and estimating the "
  "covariance from the raw outcomes, mean included, costs almost nothing; self-nulling becomes material only if the mean component "
  "is a sizeable share of per-period variance, which would have to be measured on the dev data. The heavy-tail result says the "
  "Gaussian K-versus-N numbers are optimistic when outcome tails are heavy; how optimistic for the tail index of the dev data is "
  "not given in closed form (the density involves a hypergeometric function).",
  "Read in full (pdf text) " + BESSON + " : eq. (22)-(23) and Fig. 2 for the signal-in-training case, eq. (31)-(32) and Figs. 6-7 for Student snapshots, synthesis box of section 3.3. Same document as my RMB-rule post, different results. The r=0.1 example is my arithmetic.",
  BESSON,
  "it is clear that the SNR loss is likely to take lower values in the Student case than in the Gaussian case",
  ["far-field", "beamforming", "self-nulling", "heavy-tails", "student-t", "failure-mode"])

P(3,
  "Far field (array signal processing): what does diagonal loading of the covariance buy in a max-ratio combiner, what loading level is recommended, and what is the criticism?",
  MAP + "Loading = add g*I to the estimated covariance before solving, i.e. w proportional to (R_hat + g I)^-1 a. "
  "FINDINGS (Vorobyov 2013 tutorial, Signal Processing 93:3264-3277): (1) Plain sample-matrix inversion needs K >= 2M snapshots "
  "(M channels) for a mean loss under 3 dB, and only if the wanted signal is absent from the training data. (2) The loaded version "
  "converges faster: mean loss stays within 'a few dB' once K is at least the number of strong interference sources (the dominant "
  "eigen-directions), not the number of channels. (3) Recommended level: the 'empirically optimal' g is twice the white-noise power "
  "(the tutorial's reference [53]); the tutorial's own simulation uses that value (K=30 snapshots, interference 30 dB above noise, "
  "wanted signal present in training). (4) Criticism, in the tutorial's words: 'the choice of g is not a trivial problem'. "
  "(5) A very slight direction mismatch can make the combiner treat the wanted signal as interference and null it; loading also "
  "protects against this. (6) Worst-case design over a ball ||delta|| <= eps around the presumed direction reduces to loading with a "
  "data-dependent level, at a cost comparable to one matrix inversion. Independent confirmation of (2): Besson 2021 (my other posts) "
  "shows that for low-rank-plus-white covariance of rank R the loaded combiner's loss is approximately Beta(R, K-R+1), i.e. about "
  "2R snapshots for 3 dB, PROVIDED the level sits well above the white-noise floor and well below the dominant eigenvalues, and "
  "states that no exact loss law exists for general covariance. "
  "TRANSFER CONDITIONS: the '2x noise floor' rule presumes a clear gap between a few large eigenvalues and a flat floor; whether the "
  "40x40 outcome covariance has that shape, and where its floor is (e.g. median or smallest eigenvalues), has to be read off the dev "
  "data. With K=1500 >> N=40 the covariance hardly needs loading for sample-size reasons; the far field's case for loading here "
  "rests on direction error and on short windows.",
  "Read in full (pdf text) " + VORO + " : sections 2.2-2.11 and the simulation of section 2.13. The Beta(R, K-R+1) cross-check is from https://arxiv.org/abs/2102.01421 section 5.",
  VORO,
  "The mean losses relative to the optimal SINR due to the LSMI approximation of (6) do not exceed a few dB's if the number of training snapshots is equal or larger than the number of interference signals.",
  ["far-field", "beamforming", "diagonal-loading", "regularisation", "robust", "loading-level"])

P(4,
  "Far field (robust beamforming): how much output ratio does an uncertainty-set design recover when the presumed signal direction is wrong, versus the plain and the loaded max-ratio combiner?",
  MAP + "Steering mismatch = error in the learned covariate-to-outcome link; uncertainty ellipsoid = a confidence region for the expected-outcome vector. "
  "METHOD (Lorenz & Boyd, 'Robust Minimum Variance Beamforming', book chapter version of IEEE TSP 2005): minimise w'Rw subject to "
  "w'a >= 1 for EVERY a in an ellipsoid {A u + c, ||u|| <= 1}; solved by one eigen-decomposition plus a scalar root-find; the "
  "solution has the form of a loaded inverse (R + lambda Q)^-1 c, and for an isotropic (spherical) set it equals the diagonally loaded "
  "combiner for the right loading level. Cost: about 12 times that of the plain regularised combiner, independent of size. "
  "EVIDENCE (their simulated example, presumed direction 45 deg, true direction anywhere in 40-50 deg, two interferers): worst-case "
  "SINR of the plain (Capon) combiner -29.11 dB; with three unity point constraints 1.85 dB; robust design with correctly sized "
  "set 15.63 dB. Sizing: 'If the uncertainty ellipsoid used in the RMVB design significantly overestimates or underestimates the "
  "actual uncertainty, the worst-case SINR is decreased'; in a second example an under-sized set gave -2.81 dB against 11-14 dB when "
  "sized correctly, and an over-sized one cost about 3 dB (14.26 -> 11.30). The design is worst-case optimal, not SINR-optimal. "
  "TRANSFER CONDITIONS: (a) these gains are worst-case and come from scenarios where the wanted signal is 20 dB above noise per channel and sits in the covariance, so a wrong "
  "direction is actively nulled; with weak 'signal' in the covariance the plain combiner does not null it (see self-nulling post), "
  "so the gain here should be far smaller and comes only from down-weighting poorly known directions; (b) the set must be sized "
  "from the sampling error of the estimated mean vector (e.g. its standard-error covariance), under-sizing is punished more than "
  "over-sizing; (c) a 40x40 eigen-decomposition per period is trivial in numpy; (d) the zero-sum requirement can be imposed by "
  "working in the 39-dimensional subspace orthogonal to the ones vector before solving.",
  "Read in full (pdf text) " + LORENZ + " : sections 1.3 (Lagrange solution, cost), 1.4 (numerical example, Fig 1.10) and 1.7 (gain-uncertainty example). Items (a)-(d) are transfer conditions I state, not results of the paper.",
  LORENZ,
  "When the design uncertainty equals the actual, the worst-case SINR of the robust beamformer is seen to be 15.63 dB.",
  ["far-field", "beamforming", "robust-capon", "uncertainty-set", "steering-mismatch", "worst-case"])

P(5,
  "Far field (online learning theory): what does mixing a pool of predictors with a fixed-share update guarantee when the best predictor changes k times, and how should the share rate be set?",
  "MAPPING: experts = a small pool of candidate rules (e.g. the same weight formula at several loading levels / memory lengths, or "
  "different covariate links); loss per trial = minus the per-period outcome of each rule (must be bounded or mixable); segments = "
  "regimes in which one rule is best; the learner's weights over experts = the blend of the rules' positions. "
  "LAW (Herbster & Warmuth, Machine Learning 32:151-178, 1998): after the usual exponential-weights loss update, every expert gives "
  "a fraction alpha of its weight to the pool, shared equally (O(1) work per expert per trial). For a sequence of length T with k "
  "switches among n experts the extra loss over the best k-switch partition is about (k+1) ln n + k ln(T/k) (their Section 8 "
  "summary), in abstract form O(k log n + k log(T/k)); the bound is optimised at alpha = k/(T-1), and with only bounds k^ and T^ "
  "known, alpha = k^/(T^-1) still gives a bound of the same form. They add that in practice alpha may be chosen experimentally. A "
  "lower-bound argument shows the ln(T) dependence cannot be removed for unbounded losses. "
  "WHAT THE NUMBERS MEAN HERE (my arithmetic): n=10 rules, T=1500, k=5 regime changes -> alpha about 0.0033 and extra loss about "
  "6*2.30 + 5*ln(300) = 42 loss units over 1500 trials, in units where the learning rate times the loss range is order one. "
  "TRANSFER CONDITIONS: (a) the guarantee is about cumulative loss of the mixture, not about a mean/std ratio; (b) the bound is "
  "useful only when the per-trial loss differences between experts are large relative to (ln n)/segment length; with per-period "
  "outcomes dominated by noise, exponential weights need a small learning rate and then move slowly, so the mixture stays near "
  "uniform: the regret bound still holds but is close to vacuous against a noise-level edge; (c) blending rules changes positions "
  "smoothly only if alpha and the learning rate are small, which matters when changing positions is charged.",
  "Read in full (pdf text) " + HERB + " : abstract, Fig. 1 (algorithms), Theorem 1, Corollaries 1-2 (tuning of alpha), Section 8 (summary bound and lower bound). The worked numbers and conditions (a)-(c) are mine.",
  HERB,
  "The generalization allows the sequence to be partitioned into segments, and the goal is to bound the additional loss of the algorithm over the sum of the losses of the best experts for each segment.",
  ["far-field", "online-learning", "fixed-share", "expert-mixing", "regret", "non-stationary"])

P(6,
  "Far field (non-stationary bandits): how long a sliding window or how strong a discount is optimal when the reward process changes at unknown times, and does discounting match windowing?",
  "MAPPING: arms = candidate rules or covariates; reward = their per-period outcome; breakpoints = regime changes in which "
  "covariate link works; window length tau / discount gamma = the memory of the estimator of each rule's mean outcome. (Full-information "
  "here, so the exploration term is not needed; what transfers is the memory-length law.) "
  "LAW (Garivier & Moulines, arXiv 0805.3415, 2008; later ALT 2011): for rewards bounded in [0,B] with Y_T breakpoints in T rounds, "
  "sliding-window UCB with window tau = 2B*sqrt(T log(T)/Y_T) and discounted UCB with 1-gamma = (4B)^-1*sqrt(Y_T/T) both give regret "
  "O(sqrt(Y_T T) log T) (window: O(sqrt(Y_T T log T))), matching their lower bound up to a log factor; i.e. effective memory scales as "
  "sqrt(T/Y_T), the geometric-mean-like compromise between segment length T/Y_T and 1, not the segment length itself. With no "
  "breakpoints 'the best choice is obviously to take the window as large as possible'. If breakpoints occur at a constant rate r "
  "per round, memory must stay bounded (order sqrt(-log r / r)) and regret is linear in T. Simulation (3 Bernoulli arms, T=10^4, "
  "2 breakpoints; also a smoothly drifting 2-arm case): discounted performs almost as well as sliding window, both far better than "
  "stationary UCB-1; standard policies 'fail to track changes of the best arm'. "
  "MY ARITHMETIC: T=1500, B=1: Y=1 -> tau about 2*sqrt(1500*7.3) = 209; Y=5 -> 94; T=3300, Y=5 -> 146. "
  "TRANSFER CONDITIONS: (a) constants assume rewards scaled to [0,1] with gaps of order 1; when the gap between rules is small "
  "relative to noise the optimal memory should be longer, so I read these windows as a LOWER guide (my condition, not a result of the paper); (b) abrupt changes assumed; (c) the number of breakpoints is unknown in practice and the authors leave data-driven "
  "tuning to future work.",
  "Read in full (pdf text) " + GARI + " : Theorems 1 and 7, Remarks 3-4 and 9-11 (tuning), Section 4 (lower bound), Section 5 (simulations). Window values for T=1500/3300 are my evaluation of the Remark 9 formula.",
  GARI,
  "We show that the discounted UCB and the sliding-window UCB both match the lower-bound up to a logarithmic factor.",
  ["far-field", "bandits", "sliding-window", "discounting", "forgetting", "non-stationary"])

P(7,
  "Far field (weather-forecast post-processing): what rolling training-window length do operational ensemble-combination regressions use, and how was it chosen?",
  "MAPPING: ensemble members = the covariates / candidate predictors; the regression of the observation on member forecasts = the "
  "learned covariate-to-outcome link; rolling training period = the estimation window for that link; forecast skill (MAE, RMSE, "
  "CRPS) = accuracy of the expected-outcome vector. "
  "EVIDENCE (Gneiting, Raftery, Westveld, Goldman, EMOS, Univ. Washington TR 449, 2004; Monthly Weather Review 133, 2005): 48-h "
  "forecasts of sea-level pressure, 5-member mesoscale ensemble, Pacific Northwest, Jan-Jun 2000; training periods of 19 to 62 "
  "days compared on a common test set. MAE and RMSE 'decrease sharply for training periods less than 30 days, stay about constant "
  "for training periods between 30 and 45 days, and increase thereafter'; beyond 45 days skill 'declines slowly but steadily, "
  "presumably as a result of seasonally varying model biases'. A 40-day sliding window was chosen and also worked for temperature. "
  "Gain at that window: deterministic-style RMSE 9% and 8% below the mean of the raw ensemble and the mean of the bias-corrected ensemble; CRPS 16% below the "
  "bias-corrected ensemble. Coefficients are constrained non-negative and members with zero weight drop out (a built-in sparsity "
  "step). The authors caution that 'distinct training periods might work best for distinct variables, forecast horizons, time "
  "periods, and regions'. "
  "TRANSFER CONDITIONS: the 40-period optimum reflects (a) only about 5 predictors and ~3 free parameters per member, pooled over "
  "many stations per day (so each 'day' is hundreds of observations), and (b) a predictable part that explains most of the variance "
  "(pressure forecasts correlate strongly with outcomes). With 12 covariates, 40 units per period and a link that explains a tiny "
  "share of variance, the estimation-noise side of the trade-off is much larger, so the interior optimum should sit at a far "
  "longer window; the transferable fact is the SHAPE (sharp loss when too short, slow decay when too long: err long), not the number 40.",
  "Read in full (pdf text) " + GNEI + " (technical-report version of the journal paper): section 3.1 'Length of training period', Fig. 3, Tables 4-5. Transfer conditions are mine.",
  GNEI,
  "In view of our goal of maximizing sharpness subject to calibration, we chose a 40-day training period.",
  ["far-field", "forecast-combination", "EMOS", "rolling-window", "training-period", "non-stationary"])

P(8,
  "Far field (weather-forecast post-processing): does the Bayesian-model-averaging combination of forecasts find the same rolling training-window optimum as the regression (EMOS) method?",
  "MAPPING: as for EMOS: members = candidate predictors; BMA weights = posterior probability that each member is the best one over "
  "the training window (an expert-mixing weight); training window = memory of the weights. "
  "EVIDENCE (Raftery, Balabdaoui, Gneiting, Polakowski, BMA, Univ. Washington TR 440, 2003; Monthly Weather Review 133:1155-1174, 2005): "
  "same data as the EMOS study (48-h sea-level pressure, 5-member ensemble, Pacific Northwest, Jan-Jun 2000), training periods of "
  "10, 20, ..., 100 days compared on common verifications. 10-, 20- and 30-day windows gave under-dispersed predictive "
  "distributions; 40 days gave accurate coverage; RMSE of the BMA mean fell from 10 to 40 days and kept falling more slowly to 80 "
  "days; interval width grew beyond 40 days. They state 'There is a trade-off here, and no automatic way of making it'. At 40 days, "
  "90% BMA intervals were 62% shorter on average than climatology (abstract). "
  "INDEPENDENCE NOTE: this is the same research group and the same six-month data set as the EMOS source, so the two agree on "
  "~40 days but count as ONE independent source for that number. "
  "TRANSFER CONDITIONS: as for EMOS; in addition BMA weights are a likelihood-based soft selection among predictors, which presumes "
  "that at each time one predictor is 'the best' - a different hypothesis from a fixed linear blend of covariates.",
  "Read in full (pdf text) " + RAFT + " (technical-report version): section 4a 'Length of Training Period', Fig. 6, Tables 2-4.",
  RAFT,
  "it seems that there are substantial gains in increasing the training period up to 40 days, and that beyond that there is little gain",
  ["far-field", "forecast-combination", "BMA", "rolling-window", "training-period"])

P(9,
  "Far field (adaptive filtering): for tracking a drifting linear link, is exponential forgetting or a rectangular sliding window better, and what is the effective sample size of a forgetting factor?",
  "MAPPING: the time-varying optimal filter = the drifting covariate-to-outcome link (and drifting covariance); regressor input = "
  "covariates; measurement noise = the unpredictable part of outcomes; forgetting factor lambda / window M = memory of the "
  "estimator; tracking error = estimation-noise term (falls with memory) + lag term (rises with memory). "
  "FINDINGS: (1) Sadiki, Triki, Slock (EURECOM publication 1474, conference paper, c. 2004; date not printed in the text I read): treating recursive least squares as a "
  "filter acting on the parameter trajectory, 'with equal estimation noise, W-RLS [exponential] generally outperforms SWC-RLS "
  "[rectangular] in causal tracking'; the exponential window is the OPTIMAL causal window when parameters follow a first-order "
  "autoregressive (mean-reverting drift) process, while the rectangular window is optimal only for non-causal (smoothing) use; a "
  "3-parameter generalised window does slightly better than either. The optimal memory follows from minimising estimation noise "
  "plus lag noise and requires the drift statistics. (2) Zakharov & Shen (arXiv 2608.06036, Aug 2026) give the noise term "
  "explicitly: normalised mean-square deviation L/(M*SNR) for a rectangular window of M samples and ((1-lambda)/(1+lambda))*L/SNR "
  "for exponential forgetting, L = number of parameters; equating them, lambda has the estimation noise of a window of "
  "M = (1+lambda)/(1-lambda) samples (my algebra): lambda=0.99 -> 199, 0.995 -> 399, 0.998 -> 999, 0.999 -> 1999. They validate the "
  "formulas against simulation (discrepancies 0.02-1.4 dB) and note the lag term depends on the drift spectrum. "
  "TRANSFER CONDITIONS: (a) the optimal lambda needs the ratio of drift variance to noise variance, which here must be estimated "
  "from dev data (e.g. stability of the link across sub-periods); the far field supplies the form, not the value; (b) with noise "
  "dominating by orders of magnitude the optimum sits close to lambda=1 (long memory); (c) the effective-K conversion lets the "
  "sample-size law of the covariance post be applied to an exponentially weighted covariance: e.g. lambda=0.99 behaves like "
  "K about 200 for N=40. I did NOT find an open primary source for the textbook closed form of the optimal lambda under "
  "random-walk drift (attributed to Haykin's Adaptive Filter Theory and Eweda 1994); it is not asserted here.",
  "Read in full (pdf text) " + SADI + " (abstract, sections 3-4, conclusions) and https://arxiv.org/abs/2608.06036 (eq. 17-18, sections III-VI, figures 6-8). The M=(1+lambda)/(1-lambda) equivalence is my algebra from eq. (17)-(18).",
  SADI,
  "We show that, with equal estimation noise, W-RLS generally outperforms SWC-RLS in causal tracking",
  ["far-field", "adaptive-filtering", "RLS", "forgetting-factor", "tracking", "non-stationary"])

P(10,
  "Far field (statistical signal processing, radar clutter): how is a loaded covariance estimated robustly when snapshots are heavy-tailed, and how much better is it than a loaded sample covariance?",
  MAP + "Heavy-tailed outcomes = 'compound-Gaussian / elliptical' snapshots in the radar literature. "
  "METHOD (Chen, Wiesel, Hero, 'Robust shrinkage estimation of high-dimensional covariance matrices', arXiv 1009.5331, 2010; IEEE TSP 2011): "
  "regularised Tyler fixed point. Iterate S <- (1-rho) * (p/n) * sum_i x_i x_i' / (x_i' S^-1 x_i) + rho*I, then renormalise trace to "
  "p; each snapshot is weighted by the inverse of its own Mahalanobis length, so large-magnitude periods cannot dominate. They "
  "prove convergence to a unique limit for any 0<rho<1 and any n, p, and give a closed-form data-dependent rho. "
  "EVIDENCE: simulation with multivariate Student-t, 3 degrees of freedom, p=100, AR(1) covariance r=0.7, n from 5 to 225, 100 "
  "trials: the method 'performs significantly better than the Ledoit-Wolf estimator' and is close to the oracle; even a clairvoyant "
  "sample-covariance shrinkage with known scale factors does not beat it at small n. Real data (wireless sensor network, p=182, "
  "n=200, fitted tail index d about 2): detection ranking 'Proposed > Ledoit-Wolf > Tyler's ML > Sample covariance'. For truly "
  "Gaussian samples they report 'very little performance degradation'. "
  "TRANSFER CONDITIONS: (a) the estimator recovers the SHAPE of the covariance only (trace fixed); overall scale is irrelevant for "
  "a max-ratio direction but per-period scale changes are discarded, so it suits the case where a common scale factor fluctuates "
  "over time (elliptical model) and not the case where tails are unit-specific jumps; (b) the gain is largest at n comparable to "
  "p and tail index near 3; at n=1500, p=40 the sample-size part of the gain vanishes and only the outlier-resistance part "
  "remains; (c) cost: a few 40x40 inversions per refit, feasible daily in numpy, cheaper if refitted every few periods.",
  "Read in full (pdf text) " + CHEN + " : sections II-V (algorithm eq. 8-9, Theorem 1, shrinkage coefficient, simulations Fig. 1-2, sensor-network experiment). Addresses the heavy-tail caveat raised in my Besson posts.",
  CHEN,
  "Simulations demonstrate that the proposed method achieves low estimation error and is robust to heavy-tailed samples.",
  ["far-field", "robust-covariance", "Tyler", "heavy-tails", "diagonal-loading", "radar"])

for n, p in posts:
    for k, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
        if len(p[k]) > lim:
            print("TOO LONG", n, k, len(p[k]))
    with open(os.path.join(OUT, "p%02d.json" % n), "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=True, indent=1)
print("wrote", len(posts))
