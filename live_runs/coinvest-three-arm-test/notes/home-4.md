# Notes: published predictors versus the historical average

## Methods

### Haircut schedule for a published effect
- **Source:** Ioannidis, Stanley, Doucouliagos (2017), "The Power of Bias in Economics Research", Economic Journal; working-paper version, https://benny.aeaweb.org/conference/2017/preliminary/paper/38NK4SNb.
- **Quote:** "its magnitude needs to be reduced, typically by half or more, rather than taken at face value"
- **What it does, and the evidence that it works where it comes from:** 159 economics literatures: median power 8–18%; 51% of areas inflated twofold or more, 34% fourfold; adequate power needs effects above 2.8 standard errors. Finance: 97 stock predictors fell 26% on fresh pre-publication data and 58% after publication (McLean, Pontiff 2016, https://doi.org/10.1111/jofi.12365); a new factor needs t above 3.0 (Harvey, Liu, Zhu 2016, https://www.nber.org/papers/w20592). Chen, Zimmermann (2023 preprint, https://doi.org/10.1093/acrefore/9780190625979.013.888): bias-only shrinkage 10–15%; about 50% lost in other periods or countries; in equity-premium timing 10 of 21 published predictors kept their sign.
- **Mapping:** effect = a note's log odds ratio per standard deviation of its signal; standard error ≈ 1/√(0.21·n) for sample n (0.21 = loss variance); z = their ratio. Multipliers (my composition): large samples (N01, N07, N11 with controls; N03, controls unstated) 0.75–0.9; narrower or other population (N05, N04) half that; one small sample (N02, N12), uncontrolled comparison (N10), survey (N08) 0.25–0.5, zero when z < 2; N09 shares N01's data; N06 zero.
- **What must hold for it to carry over, and how to check that on the public table.** Notes must be selected as publications are: the strongest harmful (N02) and protective (N12) effects come from the two smallest samples. Compare each haircut slope with a one-signal fit on the 570 outcomes.
- **How it would enter a candidate:** each usable note becomes a constant log-odds slope: stated value times multiplier, on the note's own scale (log2 for per-doubling notes).

### Conservative constant slopes and sign clamps
- **Source:** Li, Li, Lyu, Yu (2025), "How to Dominate the Historical Average", Review of Financial Studies, https://doi.org/10.1093/rfs/hhaf010; Campbell, Thompson (2008), "Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average?", Review of Financial Studies, manuscript http://nrs.harvard.edu/urn-3:HUL.InstRepos:2622619.
- **Quote:** "Our predictive slope coefficient is a conservative constant that has a lower bias than the zero slope employed by the historical average, but has the same variance."
- **What it does, and the evidence that it works where it comes from:** a constant slope d of the right sign between zero and the true slope b beats the zero slope in mean squared error (theorem); recommended d is the published estimate's 95% confidence bound nearest zero, estimate × (1−1.96/z). Annual US equity premium, dividend-price ratio: out-of-sample R² 2.1% (p = .019), least squares insignificant; 15 of 23 predictors significant at 10%. Campbell and Thompson, S&P 500, 1927–2005, valuation ratios, monthly out-of-sample R²: −0.66% to 0.32% unrestricted; −0.45% to 0.43% with wrong-signed coefficients zeroed and forecasts truncated; 0.24% to 0.97% with coefficients fixed by theory.
- **Mapping:** incumbent = zero slope on every signal; d = a haircut note slope; squared error = Brier score; theory sign = the note's direction. Their bias term gives (my arithmetic) gain ∝ d(2b−d): half the true slope keeps 75% of the attainable gain, twice keeps nothing, four times loses eight times it. A twofold-inflated note at face value earns nothing.
- **What must hold for it to carry over, and how to check that on the public table.** Right sign (odds above 3 to 1 suffice), effect near-linear in probability, stable slope. Check each one-signal sign on years 0–14 and on both halves.
- **How it would enter a candidate:** no slope is estimated: fixed tilts on signals centred on deals offered so far are added to the logit of the running loss rate. A slope learned from history is clamped between zero and the note's value.

### Equal-weight combination of one-signal forecasts
- **Source:** Denk, Löffler (2024), "Predicting the Equity Premium with Combination Forecasts: A Reappraisal", Review of Asset Pricing Studies; January 2022 version, https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2022-Rome/papers/EFMA%202022_stage-3032_question-Full%20Paper_id-465.pdf; replicates Rapach, Strauss, Zhou (2010).
- **Quote:** "fail to find evidence of predictive ability in recent decades"
- **What it does, and the evidence that it works where it comes from:** one regression per predictor, forecasts averaged. Quarterly out-of-sample R², 1965–1992: mean 5.07%, performance weights 5.04%, elastic-net selection 2.35%; 1993–2020: mean −0.38%, all five methods negative. All predictors in one annual regression: 13.81% in sample, −139.03% out of sample (Welch, Goyal 2008, January 2007 draft, https://psc.ky.gov/pscecf/2012-00221/rateintervention@ag.ky.gov/10252012d/Goyal_and_Welch_2006_-_A_comprehensive_Evaluation_of_Equity_Risk_Premium_prediction_-_RFS.pdf).
- **Mapping:** predictors = usable notes; averaging k one-signal tilts multiplies every slope by 1/k: with 11 usable notes about 17% of the attainable gain is kept if the single slopes are right (my arithmetic).
- **What must hold for it to carry over, and how to check that on the public table.** Signals weakly correlated; check pairwise correlations on all 773 deals.
- **How it would enter a candidate:** average the one-signal tilts with equal weights; estimate no weights.

## Known failures and cautions
- Noise penalty (Clark, West 2007; NBER version, https://www.nber.org/system/files/working_papers/t0326/t0326.pdf): every estimated parameter whose true value is zero adds forecast noise. Brier gain = 2·mean[(q−r)(loss−r)] − mean[(q−r)²] (q candidate, r incumbent); on the host's random-outcome control only the second term remains in expectation. For k free slopes on n outcomes that term is about 0.21·k/n (textbook order, mine).
- Restrictions limit damage, not create skill: dividend-price, annual 1980–2005: −16.19% unrestricted, −1.38% bounded, −7.98% fixed (Campbell, Thompson).
- Look-ahead: in Welch and Goyal a predictor "constructed with look-ahead bias" beat the benchmark; its real-time twin "has had no superior OOS performance". N06 rests on `add_ons`, recorded after the decision and absent at prediction time, in realised deals only.
- Repeated looks: "there is no true OOS that uses historical data" (Harvey, Liu 2015, "Backtesting", https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF); a 0.75 Sharpe ratio over 240 months loses about 60% after 200 trials. Each selection look is a trial.
- Overlap: with a persistent predictor, one- and five-year estimates are 94.5% correlated under no predictability (Boudoukh, Richardson, Whitelaw 2008, https://www.nber.org/system/files/working_papers/w11841/w11841.pdf). Fifteen cohorts with five-year lives contain three non-overlapping windows: thin evidence for timing the base rate.

## Looked for and not found
- Full texts of Rapach, Strauss, Zhou (2010), Timmermann (2006), Diebold, Rudebusch (1989): paywalled or unreadable, so the quadratic probability score is unverified.
- A measured haircut for uncontrolled comparisons or surveys: those multipliers are judgment.
- A PET-PEESE procedure for one estimate per signal; a survivorship-bias source.
