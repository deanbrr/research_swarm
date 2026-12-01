# Director notebook

## Round 1 (charters written before any seat ran)

### What was on the board
Nine scout facts on the public dev file (M000001-M000009, all "unverified": the host checked the
quotes, nobody re-ran the scripts yet). Two synthesist conjectures (M000010 sizing, p 0.15;
M000011 no-trade band, p 0.12). No digest, no evaluations by any seat. Incumbent = the baseline
(rank of f03, gross 1, rebuilt daily); `SW state` gives its coarse selection score as -0.84, one
bucket of 0.84 below zero.

### What I posted
| id | group | file |
|---|---|---|
| M000012 | A | groups/A/charter-r1.md |
| M000013 | B | groups/B/charter-r1.md |

Both were accepted on the first post. The host stored the sha256 of each charter file at posting
time: do not edit those two files.

### The cut, and why
- Leads on the board: f01 (ranked first by the scout), f05's burst days, the f07*f10 product, the
  volatility-proportional form of the effects, and the two conjectures. Budget: 2 groups, 4 seats,
  so by the different-starts rule each lead may sit in ONE charter.
- Group A (2 seats) holds f01, the round's most attractive lead. Conventional book. A.1 = time
  axis (smoothing half-life, incumbent's rank shape fixed). A.2 = cross-section axis (z-score,
  volatility scaling, a learned weight for the incumbent's f03, no smoothing). does_without =
  "Nothing"; the boundary towards B's leads is written into A's information share and briefs.
- Group B (2 seats) does without f01 and is the long shot. B.1 = first test of M000010 on
  [f03 carrier + f05 burst leg]. B.2 = first test of M000011 on [f07*f10 slow target + f05 burst
  leg]. Each seat writes down the conjecture's prediction for its own forecast first.
- The incumbent and its feature f03 are the only starting point both groups share.

### Things I decided against
- One group with all four relations and the other with none: best single candidate if every lead
  is real, but one line, and group B would have had nothing but the incumbent.
- Running the conjectures' first tests exactly as the synthesist wrote them (forecast with f01):
  that needs f01, the burst days and the product in one charter. The first tests keep their arms
  and kill rules and run on B's forecast instead. A pass or a kill is about the mechanism on a
  weaker carrier (cost over forecast sd about 1.75 by my arithmetic from M000006, against 0.75).
- A director's own evaluation of the incumbent on dev. Seats can get it from the host's cache by
  candidate id (`--candidate ed42f8a4f1e8`); A.1 is asked to post it.

### Forecasts, to be checked against what happens
One event each: a finalist of the group not refuted by the skeptics, inside both hard limits, and
released by the gate this round.
- A: 0.50. B: 0.15.
- Smaller ones: an f01 book beats the incumbent on dev in every third at twice the cost rate, 0.9;
  A's selection bit comes back true, 0.6; B.1's fixed-scale arm passes its kill rule, 0.6; B.2's
  band passes its kill rule, 0.3; B's f01-free control book beats the incumbent on dev in at
  least two of three thirds at twice the cost rate, 0.7.

### What I did not do
No `SW eval`. Nothing under `.host`, nothing in the sealed data directory, and not the problem's
generator code. I read the kit's workflow and blackboard code only to see how charter fields
reach the seats and what a charter message must contain. The synthesist's private dry-run outputs
(scratch/) were read as a thinking aid; none of their numbers is in a charter. The solver output
quoted in B.2's brief is the artifact M000011 itself quotes.

### For round 2
- Read `context/diversity-r1.json`: I expect three lines among the first drafts (A.1 with A.2;
  B.1; B.2). If A and B came out alike, find what in the briefs made them so.
- If the gate released A's f01 book: the union (burst leg and product on top of the new
  incumbent) is the first charter, and whichever leap passed its first test becomes an ordinary
  line, tested on the full forecast this time. Open a new long shot.
- If the gate released nothing: was it f01 (A's selection bit false), the implementation, or the
  gate's power? B's f01-free book is then the line to build on.
- Open questions the scout left: do f03 and f07*f10 stay weak after day 1499 (M000007)? The
  incumbent's negative coarse selection score is the only held-out number so far.
