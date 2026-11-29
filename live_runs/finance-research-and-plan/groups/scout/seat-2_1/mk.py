import json, os

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "msgs")
os.makedirs(out, exist_ok=True)

M = []


def add(subtask, result, url, quote, version, tags):
    M.append({
        "kind": "source", "author": "scout.2.1", "round": 1,
        "subtask": subtask, "result": result,
        "rationale": "Primary source read as text extracted from the PDF at " + url + " (" + version + "). The quote is a passage of that text; the numbers in the result come from its abstract, text and tables.",
        "refs": [url],
        "evidence": {"url": url, "quote": quote},
        "tags": tags,
    })


add("What out-of-sample R2 and long/short Sharpe do linear, regularised, tree and neural combinations of many stock predictors reach, and which wins (Gu, Kelly, Xiu)?",
    "Gu, Kelly and Xiu (NBER w25398, rev. Sep 2019; RFS 2020). MONTHLY horizon, US stocks, about 30,000 stocks (over 6,200 per month), 1957-2016; train 1957-1974, validation 1975-1986, out-of-sample test 1987-2016 (30 years); refit once a year on an expanding window; 900+ predictors (94 characteristics, interactions with 8 macro series, industry dummies). Out-of-sample stock-level monthly R2: unregularised OLS on all predictors -3.46% (worse than forecasting zero); OLS on 3 characteristics 0.16%; elastic net 0.11%; PCR 0.26%; PLS 0.27%; trees and neural nets 0.33% to 0.40%; generalised linear model with splines but no interactions does not robustly beat linear. Networks peak at 3 hidden layers and decline after; trees selected have under six leaves on average; the authors attribute this to small data and a tiny signal-to-noise ratio. Long-short decile spread, annualised out-of-sample Sharpe, GROSS of costs: NN4 1.35 value-weighted and 2.45 equal-weighted (1.69 equal-weighted excluding stocks below the NYSE 20th size percentile); OLS-3 0.61 and 0.83; equal-weight average of the 11 methods' portfolios 2.49 equal-weighted, 1.33 value-weighted. Turnover of the NN portfolios is 110% to 130% per month; no net-of-cost Sharpe is reported. Universe is thousands of stocks and hundreds of months, not a small panel.",
    "https://www.nber.org/papers/w25398.pdf",
    "we find that neural network performance peaks at three hidden layers then declines as more layers are added",
    "NBER working paper version, revised September 2019",
    ["signal-combination", "machine-learning", "monthly", "gross-sharpe", "regularisation"])

add("How well do Fama-MacBeth forecast combinations of 3, 7 or 15 characteristics predict returns out of sample, and does adding characteristics or shortening the slope window help (Lewellen)?",
    "Lewellen (Critical Finance Review 2015, 4:1-44). MONTHLY horizon, US stocks, 1964-2013. Forecast = current characteristics times the rolling average of past monthly Fama-MacBeth cross-sectional slopes (10-year rolling in the main tests). Out-of-sample predictive slope of realised on forecast returns: 0.74 to 0.80 for all stocks, 0.57 to 0.64 for all-but-tiny, 0.44 to 0.66 for large stocks (t-statistics 3.64 to 10.65); a slope below 1 means the forecasts overstate dispersion and should be shrunk, and a forecast beats the cross-sectional mean in MSE only if the slope exceeds 0.5. Top-minus-bottom forecast decile, equal-weighted realised spread: 2.19% per month with 3 characteristics (size, B/M, momentum) versus 2.36% with 15; value-weighted 1.21% versus 1.54%; the paper calls the incremental power of the extra characteristics 'surprisingly modest'. Window length (Table 5, all stocks, 15 characteristics): the cross-sectional std of the forecast falls from 1.45% (1-year slopes) to 0.88% (7-year) while the predictive slope rises from 0.57 to 0.67; for all-but-tiny stocks the 1-year slope is 0.41. Longer averaging of slopes gives less noisy forecasts. The out-of-sample cross-sectional R2 of the regressions is about 0.01 to 0.03. No Sharpe ratios and no costs are reported. Footnote 4 notes that 2009-2013 has a large negative impact on the predictive slopes.",
    "https://cfr.ivo-welch.info/published/cfr-024.pdf",
    "The spread in their subsequent realized returns is almost as large, 2.19% monthly in the first case and 2.36% monthly in the second.",
    "published version, Critical Finance Review 2015",
    ["fama-macbeth", "forecast-combination", "monthly", "estimation-window", "shrinkage"])

add("Does a nonparametric (additive, group-LASSO) model of characteristics beat a linear model out of sample, and does selecting more characteristics help (Freyberger, Neuhierl, Weber)?",
    "Freyberger, Neuhierl and Weber (NBER w23227, March 2017; RFS 2020). MONTHLY horizon, US stocks. Model selection once on data to December 1990, then 10-year rolling estimation and one-month-ahead prediction from January 1991 on. Out-of-sample annualised Sharpe of the equal-weighted hedge portfolio (long top, short bottom predicted-return decile), gross of costs: 3.42 for the nonparametric model against 2.26 for the linear model (the abstract summarises this as about 50% higher). The linear model selects 21 characteristics in sample against 8 for the nonparametric model, and the linear model has an identical out-of-sample Sharpe whether it uses the 21 or the 8: the extra 13 selected characteristics add nothing out of sample ('The linear model appears to overfit the data in sample'). In sample, the 8-characteristic hedge portfolio has a Sharpe close to 3 for all stocks and 1.81 for large stocks. Equal-weighted portfolios over thousands of stocks; trading costs are not deducted in these figures.",
    "https://www.nber.org/papers/w23227.pdf",
    "The nonparametric model generates an average Sharpe ratio for an equally-weighted hedge portfolio of 3.42 compared to 2.26 for the linear model.",
    "NBER working paper version, March 2017",
    ["nonlinear", "lasso", "monthly", "gross-sharpe", "feature-selection"])

add("When many characteristic-based long/short factors are combined into one mean-variance portfolio, what regularisation is needed out of sample: sparsity or L2 shrinkage (Kozak, Nagel, Santosh)?",
    "Kozak, Nagel and Santosh (NBER w24070, Nov 2017; JFE 2020). US stocks; 50 anomaly long/short portfolios, 80 financial-ratio portfolios and their interactions; covariances from DAILY returns; penalty chosen by 3-fold cross-validation. Findings: the unregularised mean-variance combination has out-of-sample R2 'substantially below 0'; the best out-of-sample fit for the 50 anomalies needs substantial L2 shrinkage and essentially no sparsity, and forcing sparsity in characteristics causes a major deterioration ('almost no redundancy among the 50 anomalies'); a sparse model does work in principal-component space (a few high-variance PCs). The L2 penalty corresponds to a prior that shrinks the contributions of low-variance principal components, i.e. caps the believable maximum Sharpe ratio. Fully withheld test 2005-2016: the portfolio built from the 50 anomalies, scaled to market volatility, earns an annualised alpha of 14.34% relative to the CAPM, more than two standard errors from zero, and similar relative to the Fama-French 5-factor model. Gross of trading costs; the paper reports alphas, not a net Sharpe.",
    "https://www.nber.org/papers/w24070.pdf",
    "Hence, substantial regularization is needed to get good OOS performance.",
    "NBER working paper version, November 2017",
    ["shrinkage", "ridge", "mean-variance", "signal-combination", "pca"])

add("What Sharpe ratio, after costs, did daily residual mean-reversion (statistical arbitrage) reach in US equities, with what estimation window and cost assumption, and did it decay (Avellaneda, Lee)?",
    "Avellaneda and Lee (version of June 2009; Quantitative Finance 2010). DAILY close-to-close signals, US stocks with market capitalisation above 1 billion USD (about 1,400 names in 2007). Signal: s-score of the residual of each stock's return on 15 PCA factors or on sector ETFs, modelled as an Ornstein-Uhlenbeck process and re-estimated every day on a trailing 60-day window (strictly out of sample); threshold entry and exit. Costs: 5 bp per trade, 10 bp round trip. Reported annual Sharpe AFTER costs: PCA strategies 1.44 on average over 1997-2007, 'with much stronger performances prior to 2003', and only 0.9 over 2003-2007; ETF-factor strategies 1.1 over 1997-2007 with a similar degradation after 2002 (Table 5: average 0.6 over 2003-2007 for actual ETFs); signals in 'trading time' (volume-adjusted) lift the ETF strategy to 1.51 over 2003-2007. The paper also documents the drawdown of August 2007. The same 10 bp round-trip cost on a broad liquid universe roughly halved the edge between the first and second half of the sample.",
    "https://www.math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb20090616.pdf",
    "In all trades, we assume a slippage/transaction cost of 0.05% or 5 basis points per trade (a round-trip transaction cost of 10 basis points).",
    "author's version dated June 15, 2009",
    ["daily", "reversal", "stat-arb", "net-sharpe", "decay"])

add("How large are daily short-term reversal returns before costs, how much of them is bid-ask bounce, and do they survive at the industry-portfolio level (Nagel, Evaporating Liquidity)?",
    "Nagel (NBER w17653, Dec 2011; RFS 2012). DAILY horizon, US stocks, January 1998 to December 2010. Strategy: average of five sub-strategies with weights proportional to the negative of market-adjusted returns on days t-1 ... t-5, scaled to 1 dollar long and 1 dollar short. BEFORE trading costs: with closing transaction prices, mean 0.30% per day, std 0.56%, annualised Sharpe 8.44 (9.58 hedged for market exposure); with quote-midpoint returns, mean 0.18% per day, Sharpe 4.50, so about half of the mean return is bid-ask bounce; the same rule on INDUSTRY portfolios earns 0.02% per day, Sharpe 0.56 (0.44 hedged), with a worst 3-month return of -9.28%. Returns fell steadily from close to 1% per day around 1998 to under 0.2% per day by 2007, then rose sharply in the 2007-09 crisis; expected return and conditional Sharpe rise with the VIX. The stated figures are 'before costs of carrying out the trades'. The gross Sharpe of a daily reversal book therefore depends strongly on universe breadth (thousands of single stocks versus a few dozen portfolios) and on whether the price series contains bid-ask bounce.",
    "https://www.nber.org/papers/w17653.pdf",
    "the mean returns are only about half as big when quote-midpoints are used to calculate returns",
    "NBER working paper version, December 2011",
    ["daily", "reversal", "gross-sharpe", "bid-ask-bounce", "decay", "small-universe"])

add("How fast did the gross return of the daily contrarian (Lehmann 1990; Lo-MacKinlay 1990) long/short rule decay in US stocks from 1995 to 2007 (Khandani, Lo)?",
    "Khandani and Lo, 'What Happened to the Quants in August 2007?' (revision of November 2007; Journal of Investment Management 2007). DAILY horizon, US stocks (4,781 stocks on average in 1995), 1995 to August 2007. Rule: weight of stock i equals minus (its previous-day return minus the equal-weighted market return) divided by N, dollar neutral, rebalanced daily. Average daily return, GROSS of all costs: 1.38% in 1995, 0.44% in 2000, 0.13% in 2007 to 31 August, a near-monotonic decline; the annualised Sharpe of 53.87 in 1995 is described by the authors as unrealistic because it ignores transaction costs, price impact and short-sale constraints, and returns are concentrated in small stocks (1995: 3.57% per day in the smallest size decile against 0.04% in the largest). The companion paper (NBER w14465, 2008) repeats this on S&P 1500 constituents: average returns in every year before 2002 are above the full-sample average and in 2002 and after below it. The rule lost heavily on 7-9 August 2007.",
    "https://www.newyorkfed.org/medialibrary/media/research/conference/2007/liquidity/Khandani_Lo.pdf",
    "by 2000, the average daily return drops to 0.44% and the year-to-date figure for 2007 (up to August 31) is 0.13%",
    "working paper version, revised November 4, 2007; companion NBER w14465 also read",
    ["daily", "reversal", "decay", "gross-return"])

add("On daily S&P 500 data, what do tree, neural-net and ensemble forecasts built only from lagged returns earn before and after costs, and how did that change over 1992-2015 (Krauss, Do, Huck)?",
    "Krauss, Do and Huck (FAU Discussion Paper 03/2016; EJOR 2017). DAILY horizon, S&P 500 constituents (survivor-bias free), out-of-sample trading December 1992 to October 2015; features are lagged returns only; models retrained on rolling 750-day training windows; each day long the top 10 and short the bottom 10 by forecast probability of beating the market. Mean daily return before costs: equal-weight ENSEMBLE of the three models 0.45%, random forest 0.43%, gradient-boosted trees 0.37%, deep net 0.33%. After costs of 5 bp per half-turn the ensemble earns 0.25% per day. Annualised Sharpe before / after costs (Table 2): DNN 2.44 / 0.55, GBT 3.94 / 1.23, RF 5.12 / 1.90, ensemble 4.71 / 1.81 (market 0.35): costs remove more than half of every Sharpe. Sub-periods, after costs: 12/1992-03/2001 ensemble Sharpe 6.7; 04/2001-08/2008 Sharpe 0.51 (random forest alone close to 1); 09/2008-12/2009 Sharpe 4.5; the last period to 10/2015 gives negative annualised returns of -14% to -25% for every model after costs, while mean returns before costs remain positive. The untuned deep net was the weakest model; averaging models beat each single model on mean return but not the random forest on Sharpe.",
    "https://www.econstor.eu/bitstream/10419/130166/1/856307327.pdf",
    "Due to the high trading frequency, ensemble returns deteriorate to 0.25 percent per day after transaction costs.",
    "FAU discussion paper version, 2016",
    ["daily", "machine-learning", "ensemble", "net-sharpe", "decay", "costs"])

add("On daily S&P 500 data, how does a simple regularised linear classifier compare with random forest, deep net and LSTM before and after costs (Fischer, Krauss)?",
    "Fischer and Krauss (FAU Discussion Paper 11/2017; EJOR 2018). DAILY horizon, S&P 500 constituents, out-of-sample December 1992 to October 2015; inputs are lagged daily returns (a 240-day sequence for the LSTM); long top 10, short bottom 10 each day; costs 5 bp per half-turn. Table 3, mean daily return before / after costs and annualised Sharpe before / after costs: LSTM 0.46% / 0.26%, Sharpe 5.83 / 2.34; random forest 0.43% / 0.23%, 5.00 / 1.87; deep net 0.32% / 0.12%, 2.43 / 0.52; L2-regularised logistic regression 0.26% / 0.06%, 1.70 / 0.10. The linear baseline's after-cost mean is not significantly different from zero (Newey-West t = 1.67). All four models turn the book over daily, so the cost drag is the same 0.20% per day for each and the weakest forecast is the one wiped out. From 2010 to 2015 the random forest loses money after costs and the LSTM only keeps capital about constant. The traded stocks have high volatility and a short-term reversal profile, and a rules-based reversal strategy explains part of the LSTM return.",
    "https://www.econstor.eu/bitstream/10419/157808/1/886576210.pdf",
    "The simplest model achieves mean returns of 0.06 percent per day after transaction costs, which are no longer significantly different from zero",
    "FAU discussion paper version, May 2017",
    ["daily", "linear-vs-nonlinear", "net-sharpe", "decay", "costs", "turnover"])

add("For real short-horizon formulaic alphas, what are the typical single-alpha Sharpe, daily turnover, holding period and pairwise correlation (Kakushadze, 101 Formulaic Alphas)?",
    "Kakushadze (arXiv 1601.00991, Dec 2015; Wilmott 2016). 101 price-volume alphas traded at DAILY horizon, statistics from proprietary data of one firm for January 4, 2010 to December 31, 2013 (1,006 daily observations). Table 1 across the 101 alphas (min / median / mean / max): annualised daily Sharpe 1.24 / 2.22 / 2.27 / 4.16; daily turnover 0.16 / 0.48 / 0.55 / 1.60; average holding period 0.62 / 2.10 / 2.39 / 6.37 days; pairwise correlation of alpha returns -15.1% / 14.3% / 15.9% / 87.3%. Alpha returns scale with volatility (R about V^0.76) and show no significant dependence on turnover. Conditions: the alphas are a selected, in-production set (selection is on realised performance), the trading universe is not disclosed, and the Sharpe ratios are not stated net of costs. The low average correlation (about 0.16) is the quantity that governs how much an equal-weight combination of such signals can gain over a single one.",
    "https://arxiv.org/pdf/1601.00991",
    "The average pair-wise correlation of these alphas is low, 15.9%. The returns are strongly correlated with volatility, but have no significant dependence on turnover",
    "arXiv version, December 2015",
    ["daily", "alphas", "correlation", "turnover", "holding-period"])

add("With few assets and a short history, does estimated mean-variance weighting beat equal weighting out of sample, and how long an estimation window would it need (DeMiguel, Garlappi, Uppal)?",
    "DeMiguel, Garlappi and Uppal (working version of December 2005, 'How Inefficient is the 1/N Asset-Allocation Strategy?'; published RFS 2009 as 'Optimal versus naive diversification'). MONTHLY returns, ten asset-allocation datasets, rolling estimation window of 120 months (60 months as a robustness check). Finding: equal weighting 'typically has a higher out-of-sample Sharpe ratio, a higher certainty-equivalent return, and a lower turnover' than sample mean-variance and its Bayesian, shrinkage and constrained extensions. Simulation: with 4 risky assets and 20% annual idiosyncratic volatility the sample mean-variance rule needs a 50-year window to beat 1/N; 500 years if idiosyncratic volatility is 10%; more than 1,000 years with 100 assets. With a 100-year window (M = 1200) the Bayes-Stein, three-fund and mean-variance rules do beat 1/N significantly. The required window grows with the number of assets and falls with idiosyncratic volatility. The published 2009 abstract (seen only as an abstract, not read in full) states about 3,000 months for 25 assets and 6,000 months for 50 assets, and that none of 14 models is consistently better than 1/N on 7 datasets. This is evidence about weighting assets by estimated moments, not about combining signals.",
    "https://warwick.ac.uk/fac/soc/wbs/subjects/finance/events/recentevents/pastevents/behaviouralfinance1day/uppal_paper_06.pdf",
    "it takes an estimation window of 50 years in order for the classical mean-variance policy implemented using maximum-likelihood estimates of the moments to outperform 1/N",
    "working paper version of December 1, 2005; the 2009 published version was not accessible",
    ["portfolio-construction", "equal-weight", "mean-variance", "estimation-error", "small-universe"])

add("Does choosing portfolio weights directly as a linear function of standardised characteristics (parametric portfolio policy) hold up out of sample (Brandt, Santa-Clara, Valkanov)?",
    "Brandt, Santa-Clara and Valkanov (NBER w10996, Dec 2004; RFS 2009). MONTHLY horizon, all listed US stocks, January 1964 to December 2002. The weight of each stock is its benchmark weight plus a linear function of its cross-sectionally standardised characteristics (size, book-to-market, 12-month momentum) divided by N; the 3 coefficients are chosen to maximise average CRRA utility of the portfolio return, so no return forecast or covariance matrix is estimated. Out-of-sample test by swapping halves (1964-06/1983 and 07/1983-2002): in the second half the in-sample optimum has mean 24.5% and volatility 16.3% per year, the policy with coefficients estimated on the first half has 26.5% and 22.4%; certainty equivalent 17.7% in sample against 12.1% out of sample (risk aversion 5). Coefficient signs are the same in both halves. Turnover of the optimised portfolio is 50% per year. For the 500 largest stocks the optimised portfolio has mean 20%, volatility 17.6%, alpha 10%, and a Sharpe 'more than twice the market's' (in sample). Conditions: thousands of stocks, 3 slow characteristics, 19.5-year estimation samples; the low parameter count is what the authors credit for the small out-of-sample loss.",
    "https://www.nber.org/papers/w10996.pdf",
    "The resulting certainty equivalents are 17.7% in-sample and 12.1% out-of-sample.",
    "NBER working paper version, December 2004",
    ["portfolio-construction", "parametric-policy", "monthly", "linear", "out-of-sample"])

for i, m in enumerate(M, 1):
    for k, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
        assert len(m[k]) <= lim, (i, k, len(m[k]))
    with open(os.path.join(out, "m%02d.json" % i), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=True, indent=1)
print(len(M), "messages written")
