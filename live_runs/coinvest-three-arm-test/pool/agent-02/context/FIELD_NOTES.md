# Notes: deal terms and sponsor record in buyouts

## Methods

### Previous-fund quartile as a bottom-heavy step
- **Source:** Harris, Jenkinson, Kaplan, Stucke (2020), "Has Persistence Persisted in Private Equity?", NBER Working Paper 28109, https://www.nber.org/system/files/working_papers/w28109/w28109.pdf
- **Quote:** "we find little or no evidence of persistence for buyouts, both overall and post-2000"
- **What it does, and the evidence that it works where it comes from:** Cross-tabulates successive funds' quartiles: 893 US buyout funds, vintages 1984-2014, net PME. By the predecessor's final quartile (top to bottom), 15.9%, 21.3%, 21.4%, 39.2% of next funds end in the bottom quartile: one step, at the bottom. By the quartile shown at fundraising: 23.8%, 19.8%, 25.5%, 24.5%. First-time funds: 28.9% bottom, 26.5% top quartile; in older, mostly venture, funds their PME was 0.10 lower (Kaplan and Schoar, NBER WP 9807). Deal level (Braun, Jenkinson, Stoff 2017, https://doi.org/10.1016/j.jfineco.2016.01.033; 7,568 realised deals, 1979-2012): a bottom-quartile deal is followed by another in 30-31% of cases against 23-24%, odds ratio 1.4-1.5. **N03: supported but smaller, bottom-heavy. N04: confined to its setting; buyout first-timers are more dispersed, not safer.**
- **Mapping:** `sponsor_prior_quartile` is that quartile, its NaN the first-time fund, `loss` the bottom tail.
- **What must hold for it to carry over, and how to check that on the public table.** The table's quartile must behave like the final figure, not the interim one. On years 0-14 compare loss by quartile: linear trend against a quartile-4 contrast; missing against quartiles 2-3.
- **How it would enter a candidate:** A shrunk quartile-4 indicator plus a small linear term, and a separate shrunk category for a missing quartile whose prior is centred on no effect.

### Leverage and price: year level against deal level
- **Source:** Axelson, Jenkinson, Strömberg, Weisbach (2013), "Borrow Cheap, Buy High?", Journal of Finance, accepted version, https://personal.lse.ac.uk/axelson/ulf_files/AJSWfinalversioncombined.pdf
- **Quote:** "time-series effects have explanatory power almost an order of magnitude larger than cross-sectional industry effects"
- **What it does, and the evidence that it works where it comes from:** In 1,157 large buyouts (1980-2008), year dummies explain 25% of log leverage, industry dummies 3%; price follows the high-yield spread (t=-6.9) and loads only about 0.1 on matched public multiples. Fund PME on deal log leverage: -0.24, falling to -0.12 (t=-1.9) with deal-year effects. Deal level, Brown et al. (2021, https://uncipc.org/wp-content/uploads/2021/01/IPC-PERC_PE-Debt-Leverage.pdf; 6,248 buyouts, entries 1984-2020): mean share of equity lost by net debt/EBITDA quartile 10.3%, 10.3%, 8.6%, 10.4%, flat; by debt/enterprise value 9.7% (lowest quartile) against 11.3% (highest). With year, sector and region dummies (n~5,400), percent of fund invested lowers direct alpha (-0.33 to -0.54, p<=0.002); the entry multiple does not (+0.006 per turn). **N05: confined to its setting at best: pooled, turns do not separate losses. N07: contradicted in sign by the nearest evidence (returns within year and sector); loss odds unmeasured. N11: supported in direction (returns); threshold and loss odds not addressed.**
- **Mapping:** Year means of `leverage` and `sector_median_multiple` are the credit-cycle level; `leverage` over `entry_multiple` is debt-to-value; `deal_to_fund_ratio` is percent of fund; `entry_multiple` over `sector_median_multiple` is relative price.
- **What must hold for it to carry over, and how to check that on the public table.** Risk must split likewise here. Fit loss on `leverage`, on debt-to-value and on both; compare the leverage slope within and across years (15 points) and in sectors 1, 4, 6 against the rest; tabulate loss by fund-share band.
- **How it would enter a candidate:** Year-mean leverage and sector multiple, against their trailing means, shift the quarter's base rate, heavily shrunk. Within the year: debt-to-value; turns of leverage only inside the cyclical sectors; fund share as a hinge above 10%; relative price with a prior centred on zero.

### Variance components: year, sponsor, deal
- **Source:** Korteweg and Sorensen (2017), "Skill and luck in private equity performance", Journal of Financial Economics 124(3), https://doi.org/10.1016/j.jfineco.2017.03.006
- **Quote:** "Past performance is noisy, with a low signal-to-noise ratio"
- **What it does, and the evidence that it works where it comes from:** Random effects split fund returns into firm, firm-year and noise: 562 liquidated buyout funds, 285 firms, vintages to 2001; the firm effect is 14-15% of fund-return variance. **Sponsor share of deal outcomes: about 4%** (4-6% across specifications), about 6% sponsor-period, 90% deal-specific (Brown, Fei, Robinson 2023, https://www.nber.org/papers/w31664; 5,925 buyouts, vintages 1999-2016); there a fund's largest deal, over one seventh of the fund, has median PME 1.01 against about 1.3 for ranks 5 onward. **Share of deals below cost: about a quarter**, one in ten returning nothing; by entry year total losses run from 4% (2002-04, still young) to 18% (2000), the cohort median multiple from 1.09 (2000) to 4.4 (1985) (Lopez-de-Silanes, Phalippou, Gottschalg, working paper of JFQA 2015, https://papers.tinbergen.nl/11035.pdf; 7,453 deals to 2005).
- **Mapping:** `sponsor` is the firm; its known `loss` outcomes in `history` are its record; `year` is the cohort, whose loss rate arrives five years late.
- **What must hold for it to carry over, and how to check that on the public table.** Sponsor loss rates must be more dispersed than binomial noise allows. On years 0-14 estimate the between-sponsor and between-year variances; test whether a sponsor's rate in years 0-9 predicts years 10-14.
- **How it would enter a candidate:** The sponsor's known loss rate is pulled to the pooled rate with a prior weight of at least 24 deals (0.96/0.04), or the weight the table's own variance implies.

## Known failures and cautions
- No source measures five-year loss odds, only returns or equity lost: carry over directions and shapes, not sizes.
- Persistence shrinks after 2000: sponsor effects on deal returns are insignificant for 2001-12 (F=1.11, Braun et al.); fund overlap inflates lagged-return coefficients by 34-168% (Korteweg and Sorensen).
- Samples are fundraising and due-diligence files: survivors, gross returns, unrealised deals at reported value.
- Leverage, debt-to-value and multiple are mechanically linked; EBITDA add-backs distort all three (Brown et al.).
- Harris, Axelson, Lopez-de-Silanes and both Brown papers were read as machine-extracted text: table columns may be misaligned.

## Looked for and not found
- Auction rounds, adviser standing: no direct evidence for buyout losses. Boone and Mulherin (2008, abstract only): bidder returns in auctions match negotiations.
- Sector: "We do not find any significant industry fixed effect" (Lopez-de-Silanes et al.). Region: total losses 12% US, 8% other developed, 11% developing; nothing on distance from the investor.
- Share of deals below cost by entry year: no table found (Burgiss holdings paper blocked).
- Fund-share threshold at 10%, cap at 20%, leverage by sector group: untested.
