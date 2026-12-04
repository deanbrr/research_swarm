# Notes: informative missingness in health records

## Methods

### Absence coding: flag with fixed fill, pooled to a count
- **Source:** Sisk et al. 2021, "Informative presence and observation in routine health data: a review of methodology for clinical risk prediction", https://doi.org/10.1093/jamia/ocaa242
- **Quote:** "Combining missing indicators into one summary, or implementing a dimension-reduction technique such as Lasso, also overcomes the issue of including multiple missing indicators."
- **What it does, and the evidence that it works where it comes from:** A 0/1 absence flag beside a filled value. Groenwold 2020 (https://doi.org/10.1186/s41512-020-00077-0; synthetic, 20,000 rows to fit, 20,000 to apply, same mechanism): flag model Brier 0.197, against 0.209 with the value never absent and 0.216 for multiple imputation. Sisk et al. 2023 (https://doi.org/10.1177/09622802231165001; simulation): "minimal impact" in most settings; below 5,000 rows, more overfitting with flags and their interactions than without. Mercaldo and Blume 2020 (https://doi.org/10.1093/biostatistics/kxy040; 9,103 inpatients): one model per absence pattern gained nothing on real data, about halved imputation's error after an induced not-at-random shift, and needs about 2p rows per pattern.
- **Mapping:** Never asked: `response_days` NaN becomes a "no request" flag plus log2(days/6) filled with 0; the flag is then N09's contrast, the slope N01's. No past: `sponsor_prior_quartile` NaN is a "first fund" flag (N04) beside a centred quartile filled with 0 (N03). Not reported: `management_rollover`, `revenue_growth`, `ebitda_margin`, `customer_concentration`, `ceo_tenure` get fixed fills and one count of unreported items, per deal and as each sponsor's running share.
- **What must hold for it to carry over, and how to check that on the public table.** Absence must mean the same later as before: compare flag coefficients fitted on years 0 to 7 and on years 8 to 14. Count resolved deals per absence pattern; each needs about 50 for 25 cues.
- **How it would enter a candidate:** Smallest coding first: two flags and the count as main effects, no flag-by-value interactions, shrunk towards zero or towards N04 and N09; fills fixed once and applied identically in every call (Tsvetanova et al. 2025, arXiv:2504.06799).

### Process cues as their own block, tested against reported values
- **Source:** Agniel, Kohane and Weber 2018, "Biases in electronic health record data due to processes within the healthcare system: retrospective observational study", https://doi.org/10.1136/bmj.k1479
- **Quote:** "the predictive value of healthcare process variables is often stronger than the result of the test"
- **What it does, and the evidence that it works where it comes from:** Per laboratory test, four nested models: base, plus result value, plus ordering time and gap, plus both. 669,452 patients, two Boston hospitals, 2005 to 2006, three-year survival. Order presence alone was associated with death for 233 of 272 tests (odds up for 211, down for 22). Of 210 tests, both blocks together were best for 127, process alone for 21, values alone for 26, neither for 36; whether out of sample, the main text does not say. A normal white-cell count ordered at 4 am went with 85.4% survival; abnormal ones at 4 pm with over 91%.
- **Mapping:** An order's presence is the assessor's request (`response_days` not NaN) and each item the sponsor reports; timing is `response_days` and `days_to_decide`; volume and breadth are `data_room_size`, `deck_pages`, `site_visits`, `syndicate_breadth`, `board_seats`; result values are `leverage`, `entry_multiple` over `sector_median_multiple`, `revenue_growth`, `ebitda_margin`.
- **What must hold for it to carry over, and how to check that on the public table.** The process-setter must know more than the reported values show. Run the nested models walk-forward on years 5 to 14, compare Brier differences summed by year, and repeat with `loss` shuffled within year.
- **How it would enter a candidate:** Process terms as one shrunken group; each cue as the sponsor's usual level and the deal's departure from it, since signal lay in non-routine acts; N02 (64 deals) and N10 (unadjusted) are weak centres.

### Outcome-free check that the recording process has not drifted
- **Source:** Debray et al. 2015, "A new framework to enhance the interpretation of external validation studies of clinical prediction models", https://doi.org/10.1016/j.jclinepi.2014.06.018
- **Quote:** "if the membership model discriminates poorly (or well), both samples are strongly (or not much) related"
- **What it does, and the evidence that it works where it comes from:** A logistic "membership" model separates fitting from target rows; its c-statistic measures how unlike they are. Thrombosis example, 1,295 fitting patients: c 0.56 (0.54 to 0.59) for a similar sample of 791; 0.71 and 0.68 for dissimilar ones. What drift costs (Groenwold 2020): cue always present at use, calibration-in-the-large -0.467 and Brier 0.220; absence turned random, c 0.541 instead of 0.699. Kopanitsa 2026 (https://doi.org/10.1371/journal.pdig.0001534; four deployed hospital models, one author, one organisation): input missingness, visible before outcomes, tracked calibration loss (standardised coefficients -0.21 to -0.42); demographic shift did not.
- **Mapping:** Fitting rows: the 570 resolved deals (years 0 to 14). Target rows: the 203 unresolved (years 15 to 19). Inputs: absence flags, unreported count, process cues. Debray's model also uses the outcome; omitting it is my adaptation.
- **What must hold for it to carry over, and how to check that on the public table.** Deals of one year share conditions, so the reference distribution must come from shuffling whole years; twenty years give little power. Also tabulate each cue's absence rate by year. The check sees how often a cue is absent, not what absence means.
- **How it would enter a candidate:** Recompute absence rates in `predict` from `history` and `current`; when a cue's recent rate departs from its rate among resolved deals, shrink that cue's flag towards zero.

## Known failures and cautions
- Feedback: once those who control the record learn absence is scored, they change it (Groenwold 2020; Sisk et al. 2021). A clinician has no stake in the forecast; a sponsor has.
- Signs are local: Agniel's authors say their model may hold only at those hospitals; N04 comes from another population.
- Goldstein et al. 2016 (https://pmc.ncbi.nlm.nih.gov/articles/PMC5152663; automated extraction): adjusting for encounter count cut an odds ratio from 2.15 to 1.36; read the unreported count against `data_room_size`.

## Looked for and not found
- Full texts of van Smeden, Groenwold and Moons 2020 and Sperrin et al. 2020 (paywalled, no preprint); both known only second-hand.
- Any reported test of these codings at a few hundred cases with many cues; small-sample runs used two predictors and were barely reported.
- Guidance on "not applicable" gaps; answer delay tested as a predictor; gaps set by a party with a stake.
