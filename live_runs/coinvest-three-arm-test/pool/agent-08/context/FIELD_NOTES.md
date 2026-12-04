# Notes: credit-risk practice for few, slow outcomes

## Methods

### Transformed characteristics, few fitted weights
- **Source:** Falkenstein, Boral and Carty, 2000, "RiskCalc for Private Companies: Moody's Default Model", https://www.efalken.com/papers/riskcalc.pdf (author's copy, read in full).
- **Quote:** "This is simply too few defaults to estimate a model with 4 parameters."
- **What it does, and the evidence that it works where it comes from:** Each ratio is cut at its 2nd and 98th percentiles and replaced by its own default-frequency curve; a probit adds ten such inputs; the level is set afterwards. 28,104 private firms, 1,604 defaults, 1989-99. Fitted on public firms and tested on private ones, five-year accuracy ratio 0.369, against 0.325 for the Z-score (fitted on 33-53 defaults), 0.336 for a fitted hazard model and 0.338 for two ratios with unit weights. Sales growth: risky at both ends. Income over assets: protective to 3%, then flat; margins did worse. Size: protective, dampening.
- **Mapping:** Ratios: the 26 decision-time fields; default: `loss` on the 570 matured deals (about 170 events; RiskCalc had 160 per input). `revenue_growth`: U. `ebitda_margin`, `employees`: protective, saturating. `company_age`: failure falls with log age, extra risk at 3-9 years; `sector`: one log-odds variable (Altman, Sabato and Wilson 2010: non-financial variables lifted hold-out AUC 0.67 to 0.76). `ceo_tenure`: spreads fall over a CEO's first three years, then flatten (Pan, Wang and Weisbach 2016).
- **What must hold for it to carry over, and how to check that on the public table.** Class loss rates must differ beyond noise and keep their order across cohorts. Tabulate loss rate by tercile of each field for years 0-7 and 8-14; a U needs the middle tercile lowest in both.
- **How it would enter a candidate:** Three to five classes per field from matured history; a missing class where the notes say absence informs (N04, N09), the average value elsewhere, as RiskCalc does. Add class log-odds with equal weights or the notes' odds ratios; fit only a common multiplier and the level.

### Long-run level, checked on yearly cohorts
- **Source:** Basel Committee on Banking Supervision, 2005, "Studies on the Validation of Internal Rating Systems", Working Paper 14, https://www.bis.org/publications/studies-validation-internal-rating-systems-revised.pdf (default-probability chapters read).
- **Quote:** "to compute the Brier score relative to the trivial score"
- **What it does, and the evidence that it works where it comes from:** The trivial forecast (everyone gets the sample frequency p) scores p(1-p). Correlation breaks the binomial test: with 1,000 obligors and a 5% default probability the 99% critical count is 68 defaults if independent, 128 at 5% asset correlation, 252 at 20%. The "normal test" instead takes yearly default rates as observations, assumes independent years and admits dependence within a year; its power is "moderate" on short series.
- **Mapping:** Trivial forecast: the incumbent. Year: a decision-year cohort (15 matured). Normal test: the release test on 12 yearly sums.
- **What must hold for it to carry over, and how to check that on the public table.** Cohort effects must not be forecastable from outcomes five years old. Compare the spread of the 15 yearly loss rates with the binomial spread; correlate each cohort's rate with the cohort five years earlier (ten pairs).
- **How it would enter a candidate:** Keep the level at the pooled matured loss rate: rescale the score so its mean over matured deals equals that rate (Pluto and Tasche's scaling to a central tendency). Compare variants on dev by yearly sums, not deal-level tests.

### Logistic core, plain average of simple models
- **Source:** Lessmann, Baesens, Seow and Thomas, 2015, "Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research", https://doi.org/10.1016/j.ejor.2015.05.030 (accepted manuscript, read in full).
- **Quote:** "combine all base model predictions through (unweighted) averaging achieves competitive performance"
- **What it does, and the evidence that it works where it comes from:** 41 classifiers on eight retail data sets of 690 to 150,000 cases, repeated two-fold cross-validation (not out-of-time); ranks averaged over data sets, 1 best. Brier rank: logistic regression 13.3, random forest 12.6, boosting 25.2, neural network 27.5, support vector machines 31.8, regularised logistic 34.6; plain average of all models 6.6, best ensemble 5.8. Raw Brier scores sit in an appendix not read.
- **Mapping:** 570 matured deals and 26 fields: smaller than the smallest benchmark set (690 cases, 14 variables).
- **What must hold for it to carry over, and how to check that on the public table.** Members must err differently. Walk forward over years 5-14; compare the average with each member by yearly sums.
- **How it would enter a candidate:** Average two or three simple members: the equal-weight class score, a logit on a few blocks, and an index from regressing capped log `multiple` on the fields, mapped to loss frequency empirically.

## Known failures and cautions
- Working Paper 14: "at present no really powerful tests of adequate calibration are currently available".
- Duffie, Eckner, Horel and Saita (2009, https://www.darrellduffie.com/uploads/1/4/8/0/148007615/duffieecknerhorelsaita2009.pdf, read): an unobserved common factor moves the average default rate by "roughly a factor of two or more". In 1998-2002, 195 of 1,813 firms defaulted; the 99th percentile was 150 without common frailty, 265 with. "Allowing for frailty does not add significantly to firm-by-firm default prediction": cohort effects move the level, not the ranking. Its strongest covariate is distance to default, "a volatility-adjusted measure of leverage": try `leverage` over `entry_multiple`.
- Pluto and Tasche (2005, https://arxiv.org/abs/cond-mat/0411699, read): 12% asset correlation lifts a no-default portfolio's 99.9% upper bound from 0.86% to 5.29%. Such bounds are biased upward by design.
- Altman et al. (https://eprints.whiterose.ac.uk/id/eprint/219715/1/SME%20Risk%20Altman-Sabbato-Wilson.pdf): fitted in a benign period. Pan et al. (https://www.nber.org/system/files/working_papers/w22091/w22091.pdf): listed firms, spreads not defaults.

## Looked for and not found
- Scorecard texts (Thomas, Edelman and Crook; Siddiqi) on weight of evidence, classing and missing classes: paywalled. Read instead: Siddiqi's first chapter ("usually between 8 and 15 variables" per scorecard) and Crone and Finlay's (2012) abstract: the norm of 1,500 goods and 1,500 bads is "based largely on expert opinion", and larger samples did better. These imply 100-190 bads per characteristic (my arithmetic): 170 losses support one or two freely fitted characteristics.
- None found comparing a continuous-outcome model with a flag model. Bharath and Shumway (2008), abstract only: Merton's distance to default is no sufficient statistic, but "its functional form is useful for forecasting defaults".
- Customer concentration: Campello and Gao (2017), abstract only: concentration raises loan spreads and covenants; no default-rate shape.
- Unread: Kiefer (2009); Grunert, Norden and Weber (2005); Rajan, Seru and Vig (2015); Stein (2007); Merton (1974).
