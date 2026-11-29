import json, sys, os
out = sys.argv[1]
M = []
def m(sub, res, url, quote, rat, tags):
    M.append({"kind":"source","author":"scout.2.3","round":1,"subtask":sub,"result":res,
              "rationale":rat,"refs":[url],"evidence":{"url":url,"quote":quote},"tags":tags})

m("How well does a backtest (in-sample) Sharpe ratio predict live / out-of-sample Sharpe, and which backtest features predict the gap?",
  "Wiecki, Campbell, Lent, Stauth (Quantopian, March 2016, SSRN 2745220). 888 US-equity algorithms (filtered from 7,152; filters include invested on >=80% of days, >=500 backtest days, pairwise corr <0.95), backtested 2010-2015 with costs/slippage, written Jan-Jun 2015, 6-12 months of true OOS (Jun 2015-Feb 2016). IS Sharpe vs OOS Sharpe: Pearson R2=0.02 (positive, p<0.0001); last-IS-year Sharpe does better, R2=0.05; IS vs OOS annual return R2=0.015 with NEGATIVE sign; information ratio, Calmar, alpha R2<0.005. Baseline: Sharpe of last IS year vs earlier IS R2=0.21. Risk persists: annual volatility R2=0.67, max drawdown R2=0.34. Overfitting evidence: log(total backtest days run by the author) vs Sharpe shortfall (IS minus OOS) Spearman R2=0.017, p<0.0001, positive; more backtests = higher IS Sharpe, lower OOS Sharpe. Turnover did not significantly predict shortfall (p=0.074). Nonlinear model on 57 backtest features reached R2=0.17 on a 20% hold-out. Results reproduced in the market-neutral subset (beta within +-0.15). Limitations stated by authors: one short OOS window with a regime change (bull IS, flat-to-bear OOS), platform users not professionals.",
  "https://c.mql5.com/forextsd/forum/208/All%20that%20Glitters%20Is%20Not%20Gold%20-%20Comparing%20Backtest%20and%20Out-of-Sample%20Performance%20on%20a%20Large%20Cohort%20o.pdf",
  "Sharpe ratio IS was positively correlated with Sharpe ratio OOS (Pearson R²=0.02; p < 0.0001; figure 1b).",
  "The URL is a mirror of the SSRN working paper (abstract 2745220), read end to end; all numbers are from its Results and Limitations sections. Single source for the backtest-to-live correlation.",
  ["backtest-overfitting","live-vs-backtest","sharpe","number-of-trials"])

m("How much do published cross-sectional return predictors decay out of sample and after publication, and which predictors decay most?",
  "McLean and Pontiff, Journal of Finance 71(1), 2016. 97 predictors from 79 studies, long-short extreme-quintile portfolios, US stocks, sample ends 2013. Average long-short return is 26% lower in the post-sample-pre-publication period (authors: an upper bound on statistical bias / data mining) and 58% lower post-publication; implied publication (arbitrage) effect about 32%. In levels: average in-sample return 58.2 bps/month, post-sample decline 15.0 bps, post-publication 33.7 bps lower. They reject both 'predictability disappears entirely' and 'no change'. Decay is larger for predictors with higher in-sample returns and higher in-sample t-statistics, and for predictors built only from price and trading data; post-publication returns stay higher where arbitrage is costly (high idiosyncratic risk, low liquidity). Average pairwise correlation of the 97 portfolios 0.033. These are gross returns of academic factors on monthly data, not net Sharpe.",
  "https://www.gwern.net/doc/economics/2016-mclean.pdf",
  "Portfolio returns are 26% lower out-of-sample and 58% lower post-publication. The out-of-sample decline is an upper bound estimate of data mining effects.",
  "The URL is a copy of the published JF article; abstract, introduction (findings) and the main regression discussion were read.",
  ["decay","post-publication","out-of-sample","anomalies"])

m("How much do anomaly Sharpe ratios fall when tested outside the original sample (before as well as after it)?",
  "Linnainmaa and Roberts, NBER WP 22894 (Dec 2016; published RFS 2018). 36 accounting-based anomalies, US data back to 1926 (hand-collected pre-1963 fundamentals). Moving out of the original sample either backward or forward in time, the average anomaly's Sharpe ratio and CAPM / three-factor information ratios fall by 60% to 77%; volatilities and correlations with other anomalies rise. Only 8 of 36 have significant average returns pre-1963 (8 CAPM alphas, 14 three-factor alphas), with a typical pre-sample test window of 37 years. Because the pre-sample period cannot be affected by post-publication arbitrage, the authors read the backward decay as data snooping, and propose the rule of thumb that only about half of in-sample alpha is real.",
  "https://www.nber.org/system/files/working_papers/w22894/w22894.pdf",
  "The average anomaly’s Sharpe ratio and the information ratios from the CAPM and the three-factor model, for example, decrease between 60% to 77%.",
  "The URL is the NBER working-paper version (not the journal version); abstract and introduction with the main results were read.",
  ["decay","out-of-sample","data-snooping","sharpe"])

m("What share of published anomalies replicate under uniform construction (the pessimistic estimate)?",
  "Hou, Xue and Zhang, 'Replicating anomalies', NBER WP 23394 (May 2017; published RFS 2020). 447 anomaly variables, US; NYSE breakpoints and value-weighted decile returns to limit microcaps. 286 (64%) are insignificant at 5% (|t|<1.96); with the t>=3 cutoff 380 (85%) fail. 95 of 102 trading-friction/liquidity variables (93%) are insignificant. Surviving anomalies have much smaller magnitudes than originally reported. Authors' stated reason: original studies overweight microcaps (3% of market cap, 60% of names) through equal weighting and all-exchange breakpoints, where trading costs are high. NOTE version difference: the published version has 452 anomalies; Jensen-Kelly-Pedersen cite it as a 35% replication rate.",
  "https://www.nber.org/system/files/working_papers/w23394/w23394.pdf",
  "Out of 447 anomalies, 286 (64%) are insignificant at the 5% level.",
  "The URL is the NBER working-paper version; abstract and introduction were read. Contradicted on interpretation by Jensen, Kelly and Pedersen (posted separately by this seat).",
  ["replication","anomalies","microcaps","p-hacking"])

m("What share of published factors replicate (the optimistic estimate), and why does it differ from Hou-Xue-Zhang's 35%?",
  "Jensen, Kelly and Pedersen, 'Is there a replication crisis in finance?', NBER WP 28432 (2021; published JF 2023). 153 factors, 93 countries. Starting from HXZ's 35% (452 factors), the same OLS raw-return test on their US sample gives 56.9%. Decomposition of the +21.9 points: longer sample +4.3, one holding period per characteristic instead of three +4.0, capped value weights (market cap winsorised at NYSE 80th percentile) instead of pure value weights +8.5, 15 added factors +2.4, other construction details +2.7. Dropping 34 factors the original papers never claimed significant: 64.7%. Testing CAPM alpha instead of raw return: 84.9%. Hierarchical Bayesian multiple-testing model: 84.0% US, 84.9% global (77.3% with straight value weights). So the 35% vs 85% gap is mostly definitional: weighting scheme, which factors count, raw return vs alpha, and joint Bayesian shrinkage vs per-test thresholds. Out of sample: average in-sample alpha 0.45%/month vs 0.31% post-original-sample (decline of about one third); 82.6% of US factors have positive post-sample returns; cross-sectional regression of out-of-sample alpha on in-sample alpha has slope 0.25 post-sample, 0.43 pre-sample, 0.30 combined (t 2.9 to 4.6). Slope >0 rejects pure data mining; slope <1 is the shrinkage a Bayesian expects.",
  "https://www.nber.org/system/files/working_papers/w28432/w28432.pdf",
  "In our data, the average in-sample alpha is 0.45% per month and the average out-of-sample alpha is 0.31% when looking post-original sample",
  "The URL is the NBER working-paper version; introduction (Figure 1 walk-through) and the time-series out-of-sample section were read. Opposes the Hou-Xue-Zhang and Harvey-Liu-Zhu reading.",
  ["replication","shrinkage","out-of-sample","bayesian"])

m("Which ex-ante characteristics of a strategy predict how much its Sharpe ratio decays out of sample?",
  "Falck, Rej and Thesmar (CFM), arXiv 2105.01380, May 2021. 72 published US stock anomalies (published up to 2010) rebuilt on CRSP/Compustat 1963-2014, plus international pools to 2018. Sharpe ratios fall by about one half after publication (median discount ratio 0.55); on international pools the raw drop is about 90%, 25%-50% after adjusting for pool size. Predictors of decay: publication year alone explains 30% of the cross-factor variance of Sharpe decay (decay of newly published factors rises 5 percentage points per year); overfitting proxies add another 15%: number of operations needed to compute the signal (complexity), range of in-sample Sharpe when 10% of stocks are randomly removed (100 draws), and sensitivity to dropping the 0.1% most influential observations. Arbitrage proxies add almost nothing. The in-sample t-statistic is only a weak predictor of decay.",
  "https://arxiv.org/pdf/2105.01380",
  "The year of publication alone explains 30% of the variance of Sharpe decay across factors",
  "The URL is the arXiv v1 preprint; abstract, introduction and data sections were read.",
  ["decay","complexity","sensitivity","overfitting"])

m("What is the expected maximum Sharpe ratio among N independent zero-skill trials (the hurdle a selected backtest must beat)?",
  "Bailey and Lopez de Prado, 'The False Strategy Theorem', American Mathematical Monthly 128(9), 2021 (formula first used in their 2014 Deflated Sharpe Ratio paper). If K estimated Sharpe ratios are iid Gaussian with mean 0 and variance V, then E[max] / sqrt(V) ~ (1-g)*Zinv(1-1/K) + g*Zinv(1-1/(K*e)), g = Euler-Mascheroni constant 0.5772, Zinv the inverse standard normal CDF. V is the variance of the Sharpe estimates across trials, so the hurdle is in units of the standard error of a Sharpe ratio on the backtest length. Monte Carlo check in the paper: for K=1000 the expected maximum is 3.26 standard deviations although every true Sharpe is zero; approximation error is small across the K studied. Worked example: a Sharpe of 2.5 on 5 years of daily Gaussian returns has confidence 0.9999 as a single trial, but falls below 0.95 after 89 independent trials. Requires independent trials; correlated trials reduce the effective K.",
  "https://escholarship.org/content/qt95t7k79q/qt95t7k79q.pdf",
  "However, after 89 independent trials, the confidence level drops below 0.95",
  "The URL is the eScholarship accepted manuscript; the theorem, its proof sketch and the Monte Carlo section were read. Same formula appears in the Notices AMS 2014 paper posted separately by this seat (same authors, so not an independent source).",
  ["multiple-testing","expected-max-sharpe","deflated-sharpe","selection-bias"])

m("How many backtest configurations can be tried on a sample of given length before a zero-skill strategy is expected to show Sharpe 1 (minimum backtest length)?",
  "Bailey, Borwein, Lopez de Prado and Zhu, 'Pseudo-mathematics and financial charlatanism', Notices of the AMS 61(5), May 2014. Under independence and true Sharpe zero, the expected best in-sample annualised Sharpe on a one-year sample after N=10 trials is 1.57; upper bound on the expected maximum is sqrt(2 ln N). Minimum backtest length in years: MinBTL < 2 ln[N] / E[maxN]^2. With five years of data, no more than 45 independent configurations should be tried, or a strategy with in-sample annualised Sharpe 1 and expected out-of-sample Sharpe 0 is almost guaranteed. Seven binary parameters already give 2^7=128 trials and an expected maximum above 2.6. Without memory in returns, overfitting gives expected OOS performance of zero, not negative. The paper states the hold-out method cannot assess representativeness because it ignores the number of trials.",
  "https://www.ams.org/notices/201405/rnoti-p458.pdf",
  "if only five years of data are available, no more than forty-five independent model configurations should be tried",
  "The URL is the published Notices article; Proposition 1, the MinBTL theorem and the overfitting-without-memory section were read.",
  ["multiple-testing","minimum-backtest-length","number-of-trials"])

m("Is a hold-out or walk-forward test enough to control backtest selection bias, and what does combinatorial cross-validation (CSCV / PBO) add?",
  "Bailey, Borwein, Lopez de Prado and Zhu, 'The probability of backtest overfitting' (working paper, later J. Computational Finance 2017). Defines PBO as the probability that the configuration that is best in sample falls below the median out of sample, estimated by combinatorially symmetric cross-validation: split the T x N matrix of per-period returns of all N tried configurations into S blocks, use every choice of S/2 blocks as IS and the rest as OOS. Stated weaknesses of a single hold-out: it has usually been seen already; it is inadequate for small samples (cites a rule of at least 1,000 observations); its estimate has high variance; and it ignores the number of trials. Numbers are from simulated examples only: an overfit case where 100% of best-IS Sharpes are positive (range 1 to 3) and about 78% of the matching OOS Sharpes are negative; a rule optimised on about 4 years of random-walk prices reaching annualised Sharpe 1.27 (single-trial statistic 2.83, <1% naive probability of true Sharpe below 0) with PBO 55% and about 53% of OOS Sharpes negative; a case with a real signal with PBO 13%. The paper suggests rejecting when PBO > 0.05. No empirical evidence on live strategies is given; the method needs the return series of every configuration tried.",
  "https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf",
  "Whereas 100% of the SR IS are positive, about 78% of the SR OOS are negative.",
  "The URL is the authors' working-paper version; the introduction (comparison with hold-out), the framework and the test-case sections were read. Same author group as the two expected-maximum sources.",
  ["cross-validation","pbo","hold-out","selection-bias"])

m("What t-statistic hurdle does multiple testing imply for a new return predictor?",
  "Harvey, Liu and Zhu, '... and the Cross-Section of Expected Returns', Review of Financial Studies 29(1), 2016. 313 papers, 316 factors, 1967-2012. Implied t-hurdles at end-2012: Bonferroni 3.78 (4.00 by 2032), Holm 3.64 (3.29 if only 113 'common' factors are counted), BHY false-discovery control 3.39 at 1% and 2.78 at 5%; allowing for unpublished tried factors (they estimate 71% of tried factors are missing) BHY rises to 3.68 and 3.18. Recommendation: t > 3.0 for a new factor; 'most claimed research findings in financial economics are likely false'. Correlation among tests makes the adjustment less stringent (fewer effective tests). The hurdle concerns the mean return of a factor found by a field-wide search; it maps to a Sharpe hurdle through t = SR_annual * sqrt(years).",
  "https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF",
  "For Bonferroni, the benchmark t-statistic starts at 1.96 and increases to 3.78 by 2012.",
  "The URL is the published RFS article on an author's page; abstract, the three-adjustment results and the robustness section were read. Disputed by Jensen-Kelly-Pedersen and Chen (posted separately by this seat).",
  ["multiple-testing","t-statistic-hurdle","false-discovery"])

m("By how much should a backtested Sharpe ratio be haircut for the number of strategies tried?",
  "Harvey and Liu, 'Backtesting', Journal of Portfolio Management, Fall 2015. Converts the multiple-testing-adjusted p-value back to a Sharpe ratio. Example: 20 years of monthly returns (T=240), annual Sharpe 0.75, single-test p=0.0008; with N=200 tests the adjusted p is 0.15 and the adjusted Sharpe 0.32, a haircut of about 60%. The haircut is nonlinear: across Bonferroni, Holm and BHY and different N it is almost always above 50% when the annualised Sharpe is below 0.4, and at most 25% when the Sharpe is above 1.0; with 50 trials about 50% for a Sharpe-0.43 strategy and 7.9% for a Sharpe-0.78 one (long monthly samples). Hence the industry's flat 50% discount is too lenient for low Sharpes and too harsh for high ones. Caveats named: the true number of tests is unknown and usually understated; correlated strategies reduce the effective number of tests. Haircuts depend on sample length; these figures are for multi-decade monthly samples.",
  "https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF",
  "multiple testing with 200 tests reduces the original Sharpe ratio by approximately 60%",
  "The URL is the published JPM article on an author's page; the method, the worked example and the results on Exhibits 1-3 were read.",
  ["sharpe-haircut","multiple-testing","number-of-trials"])

m("What is the standard error of an estimated Sharpe ratio, and how does autocorrelation change annualisation?",
  "Lo, 'The statistics of Sharpe ratios', Financial Analysts Journal 58(4), 2002. For IID returns the estimator is asymptotically normal with variance (1 + SR^2/2)/T, i.e. SE = sqrt((1 + SR^2/2)/T) with SR per period (his equation 9; the equation is an image in the copy read, the text example confirms it: T=60, SE 0.188 at SR 1.50 and 0.303 at SR 3.00). For non-IID returns a GMM/HAC standard error is required. Annualising by sqrt(q) is correct only for IID returns: with first-order autocorrelation of -20% the 12-period Sharpe is 4.17 times the one-period Sharpe, against 3.46 for IID and 2.88 for +20%; positive autocorrelation makes sqrt(q) scaling overstate the long-horizon Sharpe (hedge-fund example: overstated by up to 65%). Paper uses monthly data; the scaling result is generic in q.",
  "https://traders.studentorg.berkeley.edu/papers/The-Statistics-of-Sharpe-Ratios.pdf",
  "in a sample of 60 observations, the standard error of the Sharpe ratio estimator is 0.188 when the true Sharpe ratio is 1.50 but is 0.303 when the true Sharpe ratio is 3.00.",
  "The URL is a scan of the published FAJ article; abstract, the IID section and the time-aggregation section were read. Formula symbols are lost in text extraction and were reconstructed from the worked numbers.",
  ["sharpe-standard-error","autocorrelation","inference"])

m("How should two correlated strategies' Sharpe ratios be compared, and how badly does the standard (Jobson-Korkie-Memmel) test misbehave?",
  "Ledoit and Wolf, 'Robust performance hypothesis testing with the Sharpe ratio', Journal of Empirical Finance 15, 2008. The Jobson-Korkie test with Memmel's correction assumes iid bivariate normal returns and over-rejects under fat tails or serial dependence. Simulated rejection rates of a TRUE null of equal Sharpe ratios at nominal 5%, T=120, 5,000 repetitions: normal iid JKM 5.0%; t6 iid 10.7%; normal GARCH 7.2%; normal VAR 9.5%; t6 VAR 14.5%. HAC (delta-method with kernel covariance of means and second moments) is still liberal: 5.3% to 7.9%. The studentized circular block bootstrap of the paired returns, with calibrated block size, gives 4.8% to 5.7% in every design. Recommendation: always use the studentized time-series bootstrap interval for the Sharpe difference on financial data; in two real-data applications JKM rejects equality at 5% where HAC and the bootstrap do not.",
  "http://www.ledoit.net/jef_2008pdf.pdf",
  "JKM works well for i.i.d. bivariate normal data but is not robust against fat tails or time series effects, where it becomes liberal.",
  "The URL is the published article on an author's page; the problem statement, both solutions, the simulation table and the applications were read.",
  ["sharpe-comparison","bootstrap","HAC","inference"])

m("How large is data-snooping bias in the p-value of the best of many forecasting rules, and what test corrects it?",
  "White, 'A reality check for data snooping', Econometrica 68(5), 2000. Bootstrap test of the null that the best of L models has no superiority over a benchmark, using the joint distribution of all L performance series (stationary bootstrap). Application: 3,654 linear models (all triples from 29 technical indicators) forecasting daily S&P 500 excess returns against a constant-only benchmark. For the best model by squared error: naive p-value 0.1068, Reality Check p-value 0.3674. For the best model by directional accuracy: naive p-value 0.0036, Reality Check p-value 0.2040, i.e. not significant. The gap between the two p-values is a direct estimate of the data-mining bias. Requires the full set of models tried.",
  "https://www.ssc.wisc.edu/~bhansen/718/White2000.pdf",
  "The naive p-value is .0036! Anyone relying on this would be seriously misled.",
  "The URL is a course-page copy of the published Econometrica article; the application section and its two result tables were read, the theory sections skimmed.",
  ["data-snooping","reality-check","bootstrap","multiple-testing"])

m("What protocol do practitioners recommend to keep machine-learning backtests from producing false positives?",
  "Arnott, Harvey and Markowitz, 'A backtesting protocol in the era of machine learning' (SSRN 3275654, Oct 2018 version; published J. Financial Data Science 2019). Qualitative protocol in seven categories. Points with content for evaluation design: keep track of every model and variable combination tried and of their correlations; a hold-out the researcher has lived through is not truly out of sample, only live trading is; modifying a model after it fails out of sample so that it then passes is 'iterated out of sample' and is overfitting; include trading costs, since with even modest costs the significance of many published anomalies essentially vanishes; prefer simple, economically motivated structures because roughly 55 years (<700 months) of equity data are too few for most ML. Illustration: a brute-force-mined nonsense long-short strategy fitted on NYSE stocks 1963-1988 'validated' with stronger results in 1989-2015, showing that a single non-randomised train/validate split can pass a false strategy. No quantitative haircut is given.",
  "https://www.smallake.kr/wp-content/uploads/2023/04/SSRN-id3275654.pdf",
  "This is no longer an out-of-sample test. It is overfitting.",
  "The URL is a mirror of the SSRN working paper dated 29 Oct 2018, not the journal version; the introduction, the example and the cross-validation category were read.",
  ["protocol","cross-validation","iterated-out-of-sample","costs"])

m("Is there a model-based estimate of the discount to apply to an in-sample Sharpe when a strategy was tweaked until it passed a threshold?",
  "Rej, Seager and Bouchaud (CFM), 'How should you discount your backtest PnL?', arXiv 1902.01802, Feb 2019. A theoretical model, not an empirical study: a strategy with true Sharpe SRt is presented only if its backtest Sharpe exceeds a threshold; otherwise a fraction f of the backtest periods is 'improved' by tweaks that add no true value. For true Sharpes of 0.3-0.5, f about 0.05 and threshold about 0.7, in-sample performance should be divided by about 2, which the authors say matches their experience and industry practice. They also note that at Sharpe 0.5 one needs 43 years of data to be 99.9% confident performance differs from noise. Longer backtests reduce the factor.",
  "https://arxiv.org/pdf/1902.01802",
  "one needs 43 years of backtest data in order to be 99.9%",
  "The URL is the arXiv v1 preprint; setup and conclusions were read, the derivation skimmed. Same institution as Falck-Rej-Thesmar, so not independent of it.",
  ["sharpe-haircut","overfitting","model"])

m("Is data mining alone a sufficient explanation of the published factor zoo (counterpoint to the 'most findings are false' view)?",
  "Chen, 'The limits of p-hacking: a thought experiment', Federal Reserve FEDS 2019-016 (Jan 2019; published JF 2021 as 'Some thought experiments'). Fits a pure-noise-plus-selective-publication model to the distribution of published t-statistics of about 300 factors. To match the fat right tail the model needs the probability of publishing a t-stat below 6.0 to be infinitesimal, so producing the observed factors from noise would take 10,000 researchers generating one factor per minute about 15 million years. Conclusion: selection among noise alone cannot explain the published factors; some true predictability must exist. This bounds the pure-noise hypothesis for the literature as a whole; it says nothing about the shrinkage of any single selected backtest.",
  "https://www.federalreserve.gov/econres/feds/files/2019016pap.pdf",
  "These results show that p-hacking alone cannot explain the factor zoo.",
  "The URL is the FEDS working-paper version; abstract and introduction were read, the model sections skimmed.",
  ["p-hacking","counterpoint","replication"])

for i, x in enumerate(M, 1):
    for k, lim in (("subtask",300),("result",2400),("rationale",1500)):
        assert len(x[k]) <= lim, (i, k, len(x[k]))
    with open(os.path.join(out, "m%02d.json" % i), "w", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False, indent=1)
print(len(M))
