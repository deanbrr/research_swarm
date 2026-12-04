# Notes: Co-investment selection, sponsor stakes and conduct

## Methods

### Same-fund comparison of offered deals
- **Source:** Braun, Jenkinson and Schemmerl (2020), "Adverse selection and the performance of private equity co-investments"; working paper, https://ssrn.com/abstract=2871458
- **Quote:** "finds no significant evidence of selection bias"
- **What it does, and the evidence that it works where it comes from:** Compares co-invested deals with the same funds' other deals: 365 buyout co-investments against 5,399, 1980-2010. Gross PME (multiple against a public index) 1.76 against 1.70, 44% of each below 1, regressions agree. Verdict: the same on average; worse in boom years (2000: 23% of 71 beat their fund) and for funds of funds (their discretionary vehicles 0.14 PME behind the main fund, financial institutions' 0.18 ahead; Lerner and others 2018, https://www.nber.org/papers/w24941); large deals slightly worse whether offered or not.
- **Mapping:** Every row is an offer; selection enters only through `deal_to_fund_ratio` (size drives offers) and the year.
  - `syndicate_breadth`: adverse selection or logistics; more losses; direct: log syndicate size (participants, not invitees) -0.41 (s.e. 0.17) on PME relative to the fund, buyouts, deal size uncontrolled; loan syndicates point the other way.
  - `days_to_decide`: time pressure; shorter, more losses; no co-investment estimate; acquirers' shorter due diligence goes with more write-offs (Wangerin 2019, abstract only); confound: `auction_rounds`.
  - `site_visits`: logistics; no direct evidence; confounds: `region`, window.
  - `board_seats`: bargaining; no direct evidence; seats and visits go to large investors (Da Rin and Phalippou 2017, https://doi.org/10.1016/j.jfi.2016.07.001); confound: breadth.
- **What must hold for it to carry over, and how to check that on the public table.** Breadth must predict loss within bands of `deal_to_fund_ratio`, the window within `auction_rounds` levels; tabulate loss rates in those cells.
- **How it would enter a candidate:** Log2 breadth and log2 window as weak terms beside `deal_to_fund_ratio`. N02: one investor's 64 deals; 2.5 per doubling is not credible; keep the sign, shrink hard. N10: nothing held fixed; direction plausible, size unreliable.

### Stake-against-outcome regressions
- **Source:** Robinson and Sensoy (2013), "Do private equity fund managers earn their fees? Compensation, ownership, and cash flow performance"; NBER working paper, read through a text proxy, https://www.nber.org/papers/w17942
- **Quote:** "no evidence that higher compensation or lower managerial ownership are associated with worse net-of-fee performance"
- **What it does, and the evidence that it works where it comes from:** Regresses fund PME on contract terms within vintage years: 542 buyout funds, 1984-2009, one investor's records. The sponsor's commitment is 1% for 35% of funds, lower for 23%, higher for 43%; against the 1% group, lower scores +0.20 (s.e. 0.07), higher +0.10 (0.06).
- **Mapping:**
  - `gp_commitment`: alignment; fewer losses; direct at fund level: no gradient; risk falls only when commitment is scaled by managers' wealth (Bienz, Thorburn and Walz 2023, abstract only); confounds: fund size, first funds.
  - `fee_terms`: bargaining power; no direct evidence (co-investment fees unobserved in all three studies); fund fees unrelated to net performance; confound: sponsor demand.
  - `management_rollover`: insider signalling and alignment; fewer losses; thin: 163 buyouts of listed firms, distress 12% with rollover against 17% with heavy cash-out, untested (Ang, Hutton and Majadillas 2010, working paper); confounds: auction sales, replaced managers.
- **What must hold for it to carry over, and how to check that on the public table.** Commitment must vary within sponsors; with one value per sponsor the sample is the number of sponsors. Count values per sponsor; compare loss rates below, at and above the modal value.
- **How it would enter a candidate:** N12: 48 deals against 542 funds showing no such gradient; strong prior at zero. N08: a practitioner survey; small prior with the note's sign, plus a flag where rollover is not reported. `fee_terms`: no prior.

### Disclosure timing and silence
- **Source:** Johnson and So (2018), "Time will tell: information in the timing of scheduled earnings news"; author manuscript, part read, https://hdl.handle.net/1721.1/122364
- **Quote:** "Firms that schedule later-than-expected announcement dates subsequently announce worse news"
- **What it does, and the evidence that it works where it comes from:** Reads the informed party's delay, against its own usual date, as news: 18,959 schedulings, 2006-2013; firms delaying over a week then report negative average return on assets and trail early schedulers by 2.6% within a month. On silence: where posting a hygiene grade was optional, 66% of A but 30% of C or D posted, yet 49% of non-posters merited an A (Bederson and others 2018, part read, https://doi.org/10.1257/mic.20150178).
- **Mapping:** Sponsor as firm; request as expected date.
  - `response_days`: disclosure timing; slower, more losses; analogy only; confounds: sponsor staffing, request size.
  - `response_days` missing: the investor's own screen; fewer losses; no direct evidence; confounds: known sponsor, full data room.
  - `data_room_size`: disclosure volume; direction open; no direct evidence; confounds: `employees`, `company_age`.
  - `deck_pages`: no mechanism; no direct evidence.
- **What must hold for it to carry over, and how to check that on the public table.** Delay must be read against the sponsor's own norm: relate loss to `response_days` over that sponsor's earlier median, and to the medians; check whether the no-request share drifts by year.
- **How it would enter a candidate:** N01: the best design here (2,300 deals, controls); log2 days centred at six, lightly shrunk. N09: same sample; a separate flag. Closing: "no request made" is the investor's choice, so unraveling does not apply; it records the investor's own first reading. "Not reported" is the sponsor's silence: under free, verifiable disclosure it means the worst case; with reporting costs or a sponsor who may not know, below average but not worst. Flag each such field, expect more losses, never fill in the mean.

## Known failures and cautions
- Every direct estimate is an in-sample association with returns relative to a fund or index, not with the frequency of losses.
- Selection results turn on vintage and investor: seven large investors' co-investments underperformed, half the compared deals from 2006-07 (Fang, Ivashina and Lerner 2015, working-paper text, https://doi.org/10.1016/j.jfineco.2014.12.002); no study sees offers every investor declined.
- Loan syndicates run against N02: broad syndicates go with transparent borrowers (11 lenders against 5), loan size drives both, and the lead's stake reflects effort, not quality (Sufi 2007, https://doi.org/10.1111/j.1540-6261.2007.01219.x).
- Timing is a weak signal: earnings news explains 4% or less of announcement timing (Begley and Fischer 1998, abstract only).

## Looked for and not found
- Any study relating response time, decision window, data-room size, deck length, site visits, board seats or deal-level fee terms to co-investment outcomes.
- Kothari, Shu and Wysocki (2009): paywalled.
