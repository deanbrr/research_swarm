import json, os, sys
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
def m(name, subtask, result, url, quote, why, tags):
    d = {"kind": "source", "author": "scout.2.2", "round": 1, "subtask": subtask, "result": result,
         "rationale": why + " Reference: " + url, "refs": [url],
         "evidence": {"url": url, "quote": quote}, "tags": tags}
    assert len(subtask) <= 300, (name, len(subtask))
    assert len(result) <= 2400, (name, len(result))
    assert len(d["rationale"]) <= 1500
    json.dump(d, open(os.path.join(out, name + ".json"), "w", encoding="utf-8"), indent=1)

m("01_gp",
  "Optimal trading rule under transaction costs with several signals of different decay: what form does it take and how much net Sharpe does it add over simple smoothing (Garleanu-Pedersen)?",
  "Garleanu and Pedersen (NBER WP 15205, 2009; J. Finance 2013). Cost model: QUADRATIC (impact-like) costs, not proportional. Closed form: x_t = (1 - a/lambda) x_{t-1} + (a/lambda) aim_t, a fixed-fraction partial adjustment whose rate is independent of the current position, falls with cost lambda and rises with risk aversion gamma. The aim portfolio is the Markowitz portfolio with each signal k scaled by 1/(1 + phi_k a/gamma), phi_k = that signal's mean-reversion speed: fast-decaying signals are down-weighted, and relatively more so the higher the cost (Prop. 4). Empirics: 15 commodity futures, daily, 01/1996-01/2009, three signals with half-lives 2.4, 206 and 700 days. Table II Panel A, annualised gross SR / net SR (rows re-aligned by me from a garbled text extraction of the table): frictionless Markowitz 0.83 / -9.84; dynamic optimal 0.62 / 0.58; static rule that moves a fixed share w of the way toward the unscaled Markowitz portfolio each day: w=10% 0.63 / -0.41, w=7% 0.62 / 0.07, w=5% 0.61 / 0.31, w=4% 0.60 / 0.40, w=3% 0.58 / 0.46, w=2% 0.52 / 0.46, w=1% 0.36 / 0.33. Best static net SR 0.46 against 0.58 for the dynamic rule (paper's text: about 20% better). Panel B (cost parameter doubled): Markowitz 0.83 / -10.11, dynamic 0.58 / 0.53, best static 0.39. The stated driver of the gap is the lower weight on the 5-day signal, not the trading speed. In-sample backtest on one asset class; the proportional-cost case is not solved in this paper.",
  "https://www.nber.org/system/files/working_papers/w15205/w15205.pdf",
  "The key to the out-performance is that the dynamic strategy gives less weight to the five-day signal because of its fast alpha decay.",
  "Read in full (working-paper version): Propositions 2 and 4, Section VI, Table II.",
  ["transaction-costs", "partial-adjustment", "alpha-decay", "signal-weighting", "quadratic-costs"])

m("02_dlp",
  "With linear (proportional) costs and a cap on position size, what is the optimal trading rule for an autocorrelated predictor and how does the threshold scale with cost and signal volatility?",
  "de Lataillade, Deremble, Potters and Bouchaud (CFM), arXiv:1203.5957, March 2012; theory plus simulation, single asset. Setting: linear cost Gamma per unit traded, hard cap |position| <= M, no other risk term, predictor p normalised so E[next return | p] = p, AR(1) with mean-reversion epsilon = 1 - rho and innovation std beta. Result: the optimum is bang-bang with hysteresis: hold +M or -M and flip only when p crosses +q or -q; no trade in between. Threshold regimes (Sec. 4.5; Greek symbols restored by me from a text extraction that dropped them): q = Gamma*epsilon when beta << Gamma*epsilon^1.5 (this equals the naive rule: trade when the integrated predictability p/epsilon exceeds the cost); q = (1.5 * Gamma * beta^2)^(1/3) in the intermediate regime, i.e. threshold proportional to cost^(1/3) * signal-innovation-vol^(2/3); q = Gamma when beta >> Gamma, and also for a white-noise predictor (trade only when the one-step expected return exceeds the cost). Outside the first regime the naive rule is suboptimal for an autocorrelated predictor because its measure of future gain ignores future trading decisions. Section 6: the same equation gives the half-width of the optimal no-trade band under a quadratic risk penalty with small costs. No empirical Sharpe numbers are reported.",
  "https://arxiv.org/pdf/1203.5957",
  "the optimal strategy is to switch between the maximum allowed long position and the maximum allowed short position, whenever the predictor exceeds a threshold value, for which we establish an exact equation",
  "Read in full: abstract, Sections 2-4.6, Section 6.",
  ["no-trade-band", "proportional-costs", "threshold", "cube-root", "position-cap"])

m("03_ms",
  "How wide should a no-trade buffer be under proportional costs for a mean-reverting signal, and how does the value lost to costs scale (Martin and Schoeneborn)?",
  "Martin and Schoeneborn, 'Mean reversion pays, but costs', arXiv:1103.4934, March 2011 (longer version of RISK 24(2), Feb 2011). Theory, one mean-reverting synthetic asset, linear costs, CARA-type utility of incremental P&L. The optimal Markovian policy is of DT-NT-DT type: no trade inside a zone around the cost-free ideal position, and outside it a trade to the nearest edge of the zone (not to the centre). For small costs the zone width is proportional to the cube root of the per-unit cost, with the constant given explicitly (eqs 17-21, Ornstein-Uhlenbeck case), in agreement with Davis-Norman and Shreve-Soner for the Merton problem and Whalley-Wilmott for option hedging. The value lost to costs at the optimum scales as cost^(2/3) (text after eq. 20). No empirical data.",
  "https://arxiv.org/pdf/1103.4934",
  "find that the optimal NT zone width is proportional to the cube root of the",
  "Read: abstract, introduction, small-cost expansion (eqs 17-21), conclusion.",
  ["no-trade-band", "proportional-costs", "cube-root", "mean-reversion"])

m("04_rej",
  "Which smoothing rule is optimal for which cost type: exponential smoothing of the signal versus a no-trade band?",
  "Rej, Benichou, de Lataillade, Zerah and Bouchaud (CFM), arXiv:1511.07359v3, Nov 2016. Theory. States the dichotomy: with purely quadratic (impact) costs the optimal policy rebalances at finite speed toward the target, so the position is an exponential moving average of the signal; with purely linear costs the optimal policy is an instantaneous rebalance to the edge of a finite band around the ideal position and no action inside it. With linear costs plus a small quadratic cost the band remains but narrows by an amount proportional to the cube root of the impact parameter, and trading outside the band happens at finite speed (three regimes). Typical linear cost quoted for liquid markets: about 1e-4 of the amount traded. No empirical Sharpe numbers.",
  "https://arxiv.org/pdf/1511.07359",
  "This results in a position that is an exponential moving average of the trading signal.",
  "Read: abstract, introduction and problem set-up.",
  ["no-trade-band", "ema", "linear-vs-quadratic-costs"])

m("05_nmv",
  "Net of spread costs, at what turnover do equity anomalies stop earning anything, and how much do buy/hold bands, slower rebalancing and cheap-stock filters help (Novy-Marx and Velikov)?",
  "Novy-Marx and Velikov (NBER WP 20721, 2014; RFS 2016). 23 US equity anomalies, value-weighted decile long/short, July 1963 - Dec 2013; cost = Hasbrouck (2009) effective bid-ask spread per stock (proportional, no impact). Costs lower realised spreads by more than 1% of monthly one-sided turnover (round-trip cost above 50 bp for typical value-weighted strategies). Low-turnover group (annual rebalance): cost often under 10 bp/month. Mid-turnover group (one-sided 14-35%/month): cost 20-57 bp/month, often more than half the gross spread. High-turnover group (short-run reversal, industry momentum, seasonality and similar; one-sided turnover about 90%/month as I read the garbled Table 3): cost always above 1%/month; costs exceed the gross spread for all but two. Only two strategies with more than 50% one-sided monthly turnover keep a significant net spread, even after mitigation. Mitigation: (1) buy/hold spread (enter at the extreme 10%, exit only beyond 20%; 10%/50% for the high-turnover group) cuts turnover 41% and costs 42% on average for slightly lower gross returns, so net returns rise; it is the most effective single technique for most anomalies; (2) staggered, slower rebalancing: a two-thirds cut in trading frequency gives only about a one-third cut in turnover and cost, and for fast signals the gross spread deteriorates more; (3) restricting to cheap-to-trade stocks: little turnover reduction but lower cost per trade. All three together: turnover -60%, cost -59% on average. The authors note that after costs far fewer strategies clear t > 3, which raises data-snooping concerns. Full-period in-sample averages; thresholds are percentile rules, not optimised bands.",
  "https://www.nber.org/papers/w20721.pdf",
  "of the strategies that have more than 50% one-sided monthly turnover have significant",
  "Read in full (NBER working-paper version): introduction, Sections 2, 4 and 5, Tables 3 and 8.",
  ["net-of-costs", "turnover", "buy-hold-spread", "banding", "anomalies"])

m("06_cv",
  "Do cost-mitigated anomaly returns survive out of sample (post-publication, post-2005)? Negative result (Chen and Velikov).",
  "Chen and Velikov, FEDS 2020-039, May 2020 (published JFQA 2023 with 204 anomalies; I read the working paper, 120 anomalies). US equities, long-short, cost = half the effective bid-ask spread on every weight change (no impact, no short fees). Average anomaly, bp per month: gross in-sample 66. Academic implementation: net about zero in-sample (cost 61) and -3 post-publication (gross 30; two-sided turnover 30%/month times 111 bp spread paid = 32). Cost-optimised implementation (buy/hold exit threshold and equal/value weighting chosen in-sample): net in-sample 38 (turnover -35%, spreads paid -38%, gross given up only 7), but net post-publication 13 and net post-publication and post-2005 only 8 (s.e. 4). Out-of-sample selection: sorting anomalies on in-sample net Sharpe gives a top quartile of 21 bp/month post-publication and post-2005, non-monotonic and called very fragile by the authors; 11 bp at best when value-weighted. Buy/hold spreads help high-turnover anomalies and not low-turnover ones; the top turnover quartile gains significantly from a 20/50 band yet still has no positive net return on average (equal-weighted quintiles). The authors decline to optimise over more implementation choices because the extra in-sample gain would be overfitting. The published-version abstract (seen in a search record only, not read in full) gives 4 bp/month for the average anomaly.",
  "https://www.federalreserve.gov/econres/feds/files/2020039pap.pdf",
  "This improvement comes from a 35% decrease in turnover and a 38% decrease in the spreads paid, while the lost returns are just",
  "Read: abstract, introduction, Section 2 (cost optimisation), Section 3, appendix A.4 text (2020 working-paper version).",
  ["net-of-costs", "out-of-sample", "decay", "buy-hold-spread", "negative-result", "data-snooping"])

m("07_jkmp",
  "How much net Sharpe do cost-aware ML portfolios keep versus cost-agnostic ones, at what turnover, and is the net Sharpe ratio itself a sound target under costs (Jensen, Kelly, Malamud, Pedersen)?",
  "Jensen, Kelly, Malamud and Pedersen, SFI Research Paper 22-63, version of 12 Aug 2022 (later RFS). US stocks, monthly, out of sample 1981-2020 (hyper-parameters chosen on data from 1971), impact-type (quadratic) costs for a $10bn investor. Table 2 (annualised; turnover = monthly sum of absolute weight changes; leverage = sum of absolute weights): cost-agnostic Markowitz-ML gross SR 2.00, turnover 56.33 at leverage 53.15, net extremely negative; decile portfolio sort on 1-month expected return gross SR 1.10, net SR -11.87, turnover 2.60 at leverage 2.00; Static-ML (cost-agnostic forecast, then one-period cost-aware optimisation) gross 1.06, net 0.94, turnover 0.76 at leverage 11.21; with a second tuning layer (rows re-aligned from a garbled extraction): Static-ML 1.36 / 1.11 (turnover 0.61), Multiperiod-ML 1.33 / 1.16 (turnover 0.40); Portfolio-ML (learns weights directly under a net-of-cost utility, extending Garleanu-Pedersen) gross 1.43, net 1.38, turnover 0.32 at leverage 3.60. Paper's text: Portfolio-ML beats the sophisticated two-stage alternative by roughly 20% in net Sharpe. Cost-agnostic forecasts are dominated by fleeting signals (1-month reversal in small stocks); once costs enter the objective, persistent signals (value, quality) carry the feature importance. Evaluation point: with these costs the net Sharpe ratio declines along the frontier as the position is scaled up (Prop. 1), so net Sharpe can be raised by scaling the book down; the authors therefore maximise net return minus a risk penalty, not net Sharpe. Their costs grow with trade size; with a purely proportional cost both mean and cost scale linearly with size.",
  "https://www.aeaweb.org/conference/2024/program/paper/SYTF3aaz",
  "This lower trading cost is achieved via a lower monthly turnover of 32%",
  "Read: abstract, introduction, Proposition 1, Section 5.1 and Table 2 (Aug 2022 working-paper version).",
  ["net-of-costs", "machine-learning", "alpha-decay", "turnover", "evaluation-pitfall"])

m("08_fim",
  "Measured real-world trading costs and turnover of size, value, momentum and short-term reversal, and does combining signals cut turnover (Frazzini, Israel, Moskowitz)?",
  "Frazzini, Israel and Moskowitz, 'Trading costs of asset pricing anomalies', draft of 5 Dec 2012 (preliminary NBER conference version; marked incomplete). Live execution data of one large institutional manager, nearly $1 trillion of trades, 19 developed equity markets, Aug 1998 - 2011; cost = measured market impact / implementation shortfall, not spreads. Mean implementation shortfall 13 bp per trade (value-weighted 20.2 bp). US long/short factors, turnover = sum of long and short trades per dollar per month: SMB 50%, cost 1.46%/yr (24.2 bp per dollar traded); HML 68%, 1.54%/yr (19 bp); UMD 127%, 3.51%/yr (23 bp); short-term reversal 305%, 6.75%/yr (18.4 bp). Netting: a value+momentum combination turns over 79% and costs 2.18%/yr, below momentum alone, because the trades offset; all four combined 102% and 2.39%/yr. Short-term reversal nets only 1.52%/yr, marginally significant, and is the style most constrained by costs. The authors report costs less than a tenth of earlier estimates. Limits: one manager, mostly larger-cap trades, 13 years; Novy-Marx and Velikov and Chen and Velikov, using spread-based costs over all stocks, reach much less favourable net numbers.",
  "https://conference.nber.org/conf_papers/f68262/f68262.pdf",
  "with turnover of only 79% since value and momentum trades tend to offset each other, resulting in",
  "Read: abstract, introduction, Section III (US results around Table VII) of the Dec 2012 draft.",
  ["net-of-costs", "turnover", "short-term-reversal", "netting", "measured-costs"])

m("09_dmnu",
  "How much turnover does combining many signals save through netting of trades, and does it change which signals matter after costs (DeMiguel, Martin-Utrera, Nogales, Uppal)?",
  "DeMiguel, Martin-Utrera, Nogales and Uppal, RFS 2020 (accepted manuscript read). US stocks, 51 characteristics, monthly, Jan 1980 - Dec 2014, proportional costs that fall over time (about 180 / 100 bp for the smallest / largest firms in the 1980s, about 60 / 35 bp after 2002). Trading diversification: average monthly turnover to exploit one characteristic alone 24.09%, for an equal-weighted combination of the 51 only 6.71%, a 72.15% reduction. Analytically (Prop. 3; square roots restored by me from a garbled extraction) the ratio is sqrt((1 + (K-1)*rho)/K), i.e. 1/sqrt(K) when the K signals' trades are uncorrelated, where rho is the correlation between the signals' TRADES, not their levels. With costs in the objective the number of jointly significant characteristics rises from 6 to 15. Out of sample and net of costs, the regularised parametric portfolio on 51 characteristics has a Sharpe ratio about 100% higher than a 3-characteristic and 25% higher than a 4-characteristic parametric portfolio (all rescaled to about 100% monthly turnover). Short-term reversal is unprofitable alone after costs (the paper cites DeMiguel, Nogales and Uppal 2014: not profitable at even 10 bp proportional costs in isolation) but becomes useful inside the combination.",
  "https://lbsresearch.london.edu/id/eprint/1124/1/DeMiguel_TransactionCostPerspective.pdf",
  "weighted combination of characteristics is only 6.71%; that is, trading diversification",
  "Read: abstract, introduction, Section 4 (Proposition 3 and Figure 1 text), Section 7.2.",
  ["netting", "signal-combination", "turnover", "proportional-costs", "short-term-reversal"])

m("10_zwc",
  "How does expected turnover depend on signal autocorrelation, and does a cost-adjusted information ratio rise when turnover is limited?",
  "Zhang, Wang and Cao (Wells Fargo), 'Turnover-adjusted information ratio', arXiv:2105.10306, March 2021. Derivation plus simulation, no market data, not peer reviewed. Building on Qian, Sorensen and Hua (2007) and Ding, Martin and Yang, turnover of a mean-variance long/short portfolio driven by one standard-normal signal is proportional to the expected absolute change of the signal, hence a function of alpha decay = 1 - rho (rho = lag-1 signal autocorrelation), times target tracking error and the cross-sectional mean of inverse specific volatility (their eq. 4; the exact expression was garbled in my extraction and is not reproduced here). The cost-adjusted IR is the cost-free IR minus a cost-times-turnover term; it is always below the cost-free IR, can turn negative at high cost, and in their derivations and simulations can be raised by limiting or optimising turnover, contrary to the fundamental law's implication. The original Qian-Sorensen-Hua paper (J. Portfolio Management 2007) was not accessible and is known here only through this citation.",
  "https://arxiv.org/pdf/2105.10306",
  "managers may improve their investment performance or IR by limiting/optimizing trade or portfolio",
  "Read: abstract, Sections 1-2.",
  ["turnover", "signal-autocorrelation", "information-ratio", "alpha-decay"])

m("11_ik",
  "Can a fast-decaying signal whose stand-alone trading does not cover costs still be used? (Israelov and Katz; abstract only)",
  "Israelov and Katz, 'To trade or not to trade? Informed trading with short-term signals for long-term investors', Financial Analysts Journal 67(5), Sept 2011. ABSTRACT ONLY was accessible (AQR summary page); no numbers obtained. Claim: a short-term signal too costly to trade on its own can be used without paying additional transaction costs by letting it time the trades of a slower portfolio: the slow portfolio's trades are not made when they go against the fast signal ('never trade against the view'). It works only alongside a portfolio whose signals decay more slowly, and the authors say it also reduces the slow portfolio's transaction costs. Effect sizes, data and period are in the paywalled article and were not read.",
  "https://www.aqr.com/Insights/Research/Journal-Article/To-Trade-or-Not-to-Trade-Informed-Trading-With-Short-Term-Signals-for-LongTerm-Investors?aqrPDF=1",
  "Instead of trading the view, investors can simply make sure they never trade against the view.",
  "Abstract page only; posted as a pointer with that limitation stated.",
  ["short-term-signal", "trade-timing", "abstract-only"])
print("ok")
