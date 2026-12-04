# Notes: weather and climate forecast verification

## Methods

### Damping by the reliability slope
- **Source:** Mason (2004), "On using 'climatology' as a reference strategy in the Brier and ranked probability skill scores", Monthly Weather Review 132; Consensus full text, equations lost: https://consensus.app/papers/details/w:0c0a9fa6-92a8-47c2-ae7a-69cd53e085ac/?utm_source=claude_desktop
- **Quote:** "the expected value of these skill scores is less than 0 if nonclimatological forecast probabilities are issued"
- **What it does, and the evidence that it works where it comes from:** Gain over the reference is resolution minus reliability (RES−REL). With p=r+d and outcome frequency rising b per unit of d: RES=b²S, REL=(1−b)²S, S=mean(d²); gain=(2b−1)S, negative below slope ½ and −S with no information. Issuing a·d gives [b²−(a−b)²]S, greatest at a=b (my algebra). Practice: the Climate Prediction Center's recent-average tool damps amplitude by a-priori skill and shows nothing below correlation 0.3 (https://www.cpc.ncep.noaa.gov/products/people/wd51hd/ocn/readme.html).
- **Mapping:** r = running loss rate; d = cue-based departure; b = slope of loss−r on d in deals not used for fitting. Derived, not sourced: k free coefficients on m independent resolved deals give b≈V/(V+k·UNC/m), V the true resolution, uncertainty UNC≈0.21; each coefficient costs UNC/m of score, 0.0004 at m=570. Tippett et al. (2014, abstract only) report the same overconfidence; ridge reduces it.
- **What must hold for it to carry over, and how to check that on the public table.** A straight, stable reliability line. Predict years 5–14 from history only; regress loss−r on d with years as clusters; compare b with ½.
- **How it would enter a candidate:** Multiply every departure by a cautious estimate of b; return r when b cannot be told from zero.

### Paired yearly sums, centred departures
- **Source:** Geer (2016), "Significance of changes in medium-range forecast scores", Tellus A 68; Consensus full text: https://consensus.app/papers/details/w:d5edb6f1-c682-480b-b159-2c210b46ff54/?utm_source=claude_desktop
- **Quote:** "Identifying small genuine changes in forecast scores is difficult."
- **What it does, and the evidence that it works where it comes from:** Systems scored on the same cases share most score variability, so paired differences are t-tested. In 1,885 paired ECMWF forecasts autocorrelation fell from 0.76 (scores) to 0.15 (differences); a real 0.1-sd change was significant in 5 of 31 sixty-forecast blocks, a null change in 3. Twelve tests at 5% give 46% odds of a false positive; Šidák tests each at 1−0.95^(1/tests).
- **Mapping:** Unit = decision year; G=Σ[2d(loss−r)−d²] per year. Release needs √12·mean(G)/sd(G)≥1.80. Equal gains in k years, none elsewhere, give t=√(11k/(12−k)): 1.0, 1.5, 1.9 for k=1, 2, 3. Derived, not sourced: the year's shared shock u enters G only as 2u·Σd, so it cancels when a year's departures sum to zero, leaving variance near 4·UNC·Σd². Then t≈½√(N·RES/UNC)·(2−a/b): at N=480 and a=b, t=1.8 needs RES≈0.006; halving a keeps 75% of the gain and raises t by half.
- **What must hold for it to carry over, and how to check that on the public table.** Independent yearly gains. On dev: the ten yearly G, their t, the count positive (sign test: 9 of 10; 10 of 12 on a slice), and Σd per year.
- **How it would enter a candidate:** Centre cue values so a year's departures sum near zero; damp below the score-optimal a while the gain stays clear of 0.002.

### A no-skill null for the whole pipeline
- **Source:** DelSole and Shukla (2009), "Artificial skill due to predictor screening", Journal of Climate 22; Consensus full text: https://consensus.app/papers/details/w:839bcc51-912a-4f06-9e98-90814feead62/?utm_source=claude_desktop
- **Quote:** "a 5% rare event becomes a virtual certainty if just 100 time series are examined"
- **What it does, and the evidence that it works where it comes from:** Random series screened on the full record, then cross-validated, show skill: with 30 years and 100 series, at least one passes the 5% correlation threshold (0.34) with probability 99.4%. Split-half stability screens left the bias. The Indian monsoon scheme's real-time error for 1999–2007 was 10.5 against 8.8 for climatology.
- **Mapping:** Pool = 25 cues plus missing-value flags and transforms; units = resolved deals, or resolved years for cues that move mainly by year; cross-validating after screening = choosing cues on the table, then reading the dev score. Notes N02 and N12 (64 and 48 deals) are probably screened results.
- **What must hold for it to carry over, and how to check that on the public table.** Every data-driven choice is repeated inside the null. Shuffle `loss` within decision year, rerun selection and fit a few hundred times; the real dev gain must beat the 95th percentile.
- **How it would enter a candidate:** Fix the cue list and signs from the large-sample notes before reading outcomes; let outcomes set one damping factor.

## Known failures and cautions
- Drifting base rate (Livezey et al. 2007, read in full: https://consensus.app/papers/details/w:9d661955-0ef3-484a-bbb6-91b68f2c3195/?utm_source=claude_desktop): an N-year mean used τ years after its last year has error ≈(1+γ)/((1−γ)N)+β²(τ+(N−1)/2)², in year-to-year variance units; β is trend per year in sd, γ lag-1 autocorrelation. US operational windows: 10 years (temperature), 15 (precipitation). At τ=5, γ=0 (my arithmetic) the best N is 24, 15, 11 for β=0.01, 0.02, 0.03, and 10–15 years beat 26 only above β≈0.015. Fifteen yearly rates give β a standard error of 0.06: the table cannot justify a recent window.
- Pooled base rates (Hamill and Juras 2006, full text, machine-converted: https://webarchive.library.unt.edu/web/20090115024627/http:/www.cdc.noaa.gov/people/tom.hamill/skill_overforecast_QJ_v2.pdf): a precipitation reforecast's threat score was 0.415 pooled, 0.28 within six base-rate classes. Check: dev gain against each year's own loss rate; a cue varying mostly between years has only as many cases as years.
- A level learned from the scored period (Risbey et al. 2021, read in full: https://consensus.app/papers/details/w:cf2ac9c1-f250-4adf-aff2-1e69af332133/?utm_source=claude_desktop): such forecasts won 80% of comparisons against fair ones at six months' lead for four of nine models; leave-out cross-validation did not repair it. So score `fit`-based candidates from history only.
- Binned REL and RES are biased upward: REL by 0.0032 on a true 0.034 with 250 cases (Siegert 2014, full text, machine-converted: https://ar5iv.labs.arxiv.org/html/1303.6182); apply the Ferro–Fricker correction.
- Ten units cannot reveal their own dependence (Geer: inflation estimated as 0.87 against 1.22); the sign test ignores magnitudes and assumes independence (DelSole and Tippett 2016, full text, machine-converted: https://repository.library.noaa.gov/view/noaa/65048/noaa_65048_DS1.pdf).

## Looked for and not found
- Full texts of Murphy (1973), Bradley et al. (2008), DelSole and Tippett (2014), Wilks (2010), Huang et al. (1996), Wilks's textbook: blocked or scanned, abstracts only.
- A closed-form damping factor in sample size and screened-pool size; DelSole and Shukla give Monte Carlo only.
- Verification with informative missing inputs, proposer-controlled inputs or multi-year outcome lags.
