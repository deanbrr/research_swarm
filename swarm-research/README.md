# swarm-research

A Claude Code plugin that runs a research swarm on hard quantitative problems: financial
modelling, complex optimization, forecasting and other predictive analytics. Groups of agents
explore different approaches in parallel, exchange checkable evidence instead of arguments, and
their output is judged by machinery that does not move: a frozen evaluator, a trial ledger, a
release gate on fresh data, a single-use vault, and a certificate that says what was checked and
what was not.

It is built around one idea from the recent agent-swarm mathematics results and one from the
research on when agent groups actually help:

- The mathematics efforts could afford noisy, parallel search because the search ended in a
  proof checker. Quantitative work has no proof checker, so the kit builds the nearest
  equivalent first and makes everything else answer to it.
- A controlled study (He et al., arXiv:2611.32606) found that most multi-agent methods do not
  beat the same compute spent on independent agents, and that the ones that do move *facts* no
  single agent held. The kit is organised around those findings, and includes the study's own
  test, the equal-budget ladder, so you can measure whether a swarm was worth it on your problem
  instead of assuming it.

## What is in it

| | |
|---|---|
| `skills/solve` | `/swarm-research:solve` - frame, launch, continue, certify and report a swarm run |
| `skills/frame` | `/swarm-research:frame` - turn a problem into a contract and an evaluator that is hard to fool |
| `skills/audit` | `/swarm-research:audit` - audit a backtest, forecast comparison or optimization result with the kit's statistics, no swarm |
| `workflows/swarm-loop.js` | the loop: scout (data reconnaissance and deep research of the literature and of distant fields), leap conjectures, direct, explore (blind draft, then exchange where the preset has an exchange stage), verify, consolidate, gate, redirect, certify |
| `workflows/swarm-ladder.js` | the equal-budget comparison against independent agents; given a contract and no swarm run, the pool check: whether independent agents can be told apart from each other at all |
| `agents/` | the roles as subagents: explorer, scout, synthesist, skeptic, consolidator, director, judge, host, replicator, scribe |
| `roles/` | the role cards those agents follow (source of `agents/`) |
| `scripts/swarm.py`, `scripts/swarmlab/` | the host: seat keys and the host key, evidence blackboard, trial ledger, evaluator runner, candidate lint, release gate, vault, mechanical verification, credit, how different the lines were, ladder, certificate, report, statistics |
| `examples/` | six complete problems with planted answers: a trading signal, a demand forecast, a facility-location problem with exact bound certificates, and three from finance practice (the probability that a co-investment loses capital, from sparse data; non-linear forecasts of weekly series; trade tickets checked against the market and the book). `examples/README.md` is the index. In each, `problem/` is what a swarm is pointed at; the files beside it are the maintainer's |
| `references/` | principles and sources, the contract reference, the operating guide, coordinator mode, domain verification guides |
| `tests/` | the test suite and a no-cost dry run of the workflow scripts |

## Install

Requires Claude Code with workflows, and [uv](https://docs.astral.sh/uv/).

From the folder that contains this plugin (it ships with a local marketplace manifest):

    claude plugin marketplace add <path to the folder containing swarm-research>
    claude plugin install swarm-research@swarm-research-local

or, for one session without installing: `claude --plugin-dir <path>/swarm-research`.

Then check the installation:

    uv run "<path>/swarm-research/scripts/swarm.py" selftest

## Try it

    /swarm-research:solve <path>/swarm-research/examples/finance-signal/problem smoke

A smoke run is about twenty agent sessions. It creates a run directory, runs one round and, when
certification completes, ends with a certificate and a report. An example is laid out in two
levels. `examples/<name>/problem/` is the problem folder a swarm is pointed at (`contract.json`,
`PROBLEM.md`, `CANDIDATE.md`, `baseline/`, `evaluator/`, `data/`). `examples/<name>/` holds the
maintainer's material: a `README.md` that says what was planted in the data and what the
verification layers are supposed to catch, an `ANSWER_KEY.md` that is for you, not the swarm,
and `prepare.py`, `candidates_for_testing/`, `tools/` and `tests/`. All six examples have
these files; `examples/README.md` is the index.

If the problem lives in an existing codebase, run the frame skill inside the repository: it wraps
the component that can be scored (the current implementation becomes the baseline, the
repository's own evaluation becomes the frozen evaluator), and a run launched with
`codebase: "<path>"` has a scout map the code first. The swarm reads the repository and never
writes to it; it improves something measurable and does not build features or refactor.

For your own problem: `/swarm-research:frame <description or data folder>`, then
`/swarm-research:solve <problem folder> smoke` to check that the contract, the evaluator and the
permissions work, then a `wide` run. `wide` is the first real run: six independent lines of one
seat each (one of them a long shot), no exchange between seats, about thirty agent sessions with
the web research that precedes them, and the same verification,
gate and certificate as the larger presets. `standard` and `deep` add rounds and an exchange
stage inside each group; exchange has to earn its cost, and the ladder is how you measure
whether the whole run beat independent agents (not which part of it did). Before a larger
preset, the pool check (`ladder --pool-only`, through the solve skill) runs independent agents
alone and says whether the contract's own test can tell separate attempts apart at all; where it
cannot, keeping the best of several has nothing to work with.

## Research and leaps

Two steps exist to give a run a chance at more than an increment, and neither weakens the
checking.

- **Deep research.** With the web on, the literature is not searched once. Each share is planned
  by a lead, read by several researchers (primary sources in full, the citation trail followed,
  numbers taken down with their conditions) and synthesised with every source cited; the larger
  presets send researchers back for the gaps. The first web share is the field's own record,
  what works and what fails. The second is **problems of the same structure in distant fields**:
  the lead states the problem with no word from its home field and the researchers bring back
  methods with an explicit mapping and the conditions for a transfer. From the second round the
  director can ask for research on a question that is holding a line back.
- **Leaps.** Before the director writes each round's charters, a synthesist reads the whole board
  and posts conjectures that join things nobody had joined: a transplanted method, two results
  from different groups, an inverted assumption, an explained anomaly. Each carries a mechanism,
  an honest low probability and a cheap first test. The director must give one of them a line
  every round. A leap that fails its first test is a recorded dead end; one that survives is
  scored, attacked and gated like any other candidate.

What this is: a way of putting unlike knowledge on the board on purpose and forcing someone to
combine it. What it is not: evidence that breakthroughs follow. `stop_after: "direct"` runs the
research, the conjectures and the plan and stops, so you can read them before paying for
exploration.

## Different lines, measured

A round keeps the best of its lines, which helps only if the lines differ. In round 1 of the
recorded run on the trading example they did not. One scout had ranked a feature first on the dev
split, and the director wrote that feature into all four briefs: as a reference, a fixed base or
a frozen forecast. Every seat's first draft was built on it, the four candidates were 0.79 to
0.96 alike, and the feature was the one planted to fail out of sample. The round released
nothing. Round 2, redirected after the gate's refusal, had three distinct lines among its first
drafts and produced the release. Three things follow in the current build.

- **Different starts.** The director writes an unconfirmed lead into at most half of the groups'
  charters, and every other charter names it as something that group does without. The only
  starting point all groups share is the incumbent. These are instructions to the director and
  the seats; the host does not enforce them. They halve the effort on a lead that is real until
  the gate releases it. That is the price of not losing a whole round to one that is not.
- **A measurement.** After each round the host compares the candidates the seats put forward:
  each seat's last finalist, unit by unit on the dev split, with the incumbent's scores regressed
  out. Seats that are 0.8 or more alike count as one line (`swarm diversity`). The next round's
  director is told, a round whose first drafts were all one line raises a warning, and the report
  has the table.
- **A tally.** In the statistical regime, after the gate of a round whose charters named a lead,
  the host records what became of it (`swarm lead save`): a candidate on the line of the groups
  that held it passed the gate, or was tested at the gate and showed no gain, or failed on the
  selection split, or held-out data did not settle it. `swarm lead tally` adds these records up
  over runs. Different starts pay only if unconfirmed leads often fail, and no single run shows
  how often they do.

A fresh run of that first round with the first two in place had three distinct lines among its
first drafts, and the gate released the finalist of the group that did without the feature on
the first fresh slice (listed below with the other live runs).

What this is: a check that the swarm searched several ideas and not one idea several times. What
it is not: evidence that different lines find more (that is still the ladder's question), or a
verdict on which line is right.

## Questions with no scorer

Some questions cannot be scored by a program: an investment thesis, a strategy call, the cause
of a failure. Framed in the `judgment` regime, such a run ends in a panel. Groups cast in
different directions work apart; a fresh challenger tries to break each report; the findings go
onto one ballot with their authors removed and the strongest challenge attached; judges who saw
none of the work rank them from assigned seats, and the host counts the votes. The output is a
ranked list of findings to verify, the disagreements with the assumption behind each, and what
nobody could check. It says of itself that every agent is the same model, so it is a ranking and
not proof. Where a scorer exists the kit uses it and no vote replaces it.

Two habits from that protocol apply to every run. What each seat and reviewer says it could not
check is pooled, and a gap that several name independently becomes a finding. And a hypothesis
you bring (`focus`) goes to one group as its direction, never into every agent's prompt, so the
swarm does not simply hand your own view back to you; constraints (`scope`) go to everyone.

## More than one window

One window is the normal way to run this, and nothing below is needed for it. When you want
more seats on a problem than one session will run at a time, open further Claude Code windows
and join them to the run: `/swarm-research:solve <run folder> wing 2`, then `wing 3`, and so on
up to 9. The first window leads and keeps the gate and the vault. Each wing adds groups of its
own to every round, under its own director, on lines the lead's groups do not cover. Everyone
shares one blackboard and one ledger, and the lead waits for the wings before it verifies.

## How a run is judged

1. **Scores come only from the evaluator.** Agents do not state their own numbers: a result
   message takes its score from the ledger, where the host records every evaluation it runs, so
   the number of candidates scored through the host is known.
2. **Messages carry evidence.** A claim on the blackboard must point at an evaluation or quote
   its output file verbatim. The host checks what can be checked mechanically: that references
   exist, that quotes are verbatim in the cited file, that a score is the one in the ledger and
   that a result cites its author's own evaluation. It cannot check that a quoted file was
   produced by the stated command, or that a URL says what is quoted; reviewers do that, on a
   sample.
3. **Held-out data is rationed.** The dev split is open. The selection split returns a coarse
   score, a few looks per seat. Confirmation slices and the vault are scored only by host
   commands, which need the host key. In a run with seat keys (the default) each seat acts under
   a key the host checks, every blackboard lookup is made under a seat id, and an exploring
   seat's key is issued for one stage, so it cannot read its peers during the blind first stage.
   The host, not an agent, picks the challenger, on exact selection scores it does not show to
   seats.
4. **A release needs fresh data.** A challenger replaces the incumbent only if it beats it on a
   confirmation slice no earlier round used, paired unit by unit, by a margin in standard errors,
   while passing the health gates. Otherwise the round is flat. A candidate gets one
   confirmation attempt, and a round is decided once. How often the default test releases when
   there is no gain was measured (between 4.6% and 5.3% at a nominal 5% on slices worth at least
   25 independent units, with AR(1)-shaped dependence); `references/contract.md` has the table
   and the two cases the test does not handle well.
5. **Verification before trust.** The host re-executes every result on the split the gate ranks
   on and, where the contract has placebo data, runs a placebo control on it; results on other
   open splits are re-executed on a sample (the most cited first, up to 12 per call) and the
   rest get integrity checks only. Skeptics with different lenses try to break the finalists; a
   refutation has to cite the skeptic's own evaluation or a quoted output file. The gate takes
   only finalists the host itself re-executed, and in the loop only those a reviewer also marked
   verified. The champion is rebuilt from its written description by an agent that is given that
   description and told not to open the code. The replicator scores its rebuild, and the host
   compares the rebuild's per-unit scores with the champion's (a correlation of 0.995 or more
   passes); it cannot check that the rebuild was made without sight of the code.
6. **One unbiased look.** The vault is opened once, at the end, and not for a champion that has
   no such replication or no reviewer verdict of `verified` or `refuted` on record, unless you
   override that. Opening it closes the run: no further rounds.
7. **A tiered verdict.** `certified`, `supported`, `unconfirmed`, `refuted` or `no_improvement`,
   with each check, its scope, and a list of what was not checked.

## What it will not do for you

- Decide whether your evaluator measures what you care about.
- Make a backtest on real market history clean when the model writing strategies has read about
  that history. Use a test period after the model's training data ends, or anonymised data.
- Provide security isolation. Agents run code on your machine with your permissions, and held-out
  data is protected by procedure and audit, not by a sandbox. The audit log records what goes
  through the host (host commands, requests to evaluate held-out data, rejected attempts to cite
  the host's files); it cannot see a process that reads the files directly. See the operating
  guide.
- Prove that a swarm was needed. Run the ladder for that.

The one ladder run so far did not favour the swarm. A `smoke` run on a toy regression problem
(21 agent sessions, 1,642,869 tokens, 76 minutes) ended `certified`: its champion beat the
baseline on the vault by 5.38 with a standard error of 0.51. The ladder then ran eight
independent agents, each alone, at about 74,000 tokens each, and scored everyone on the same
vault. The swarm had cost as much as about 22 of them and came out at **level 0**: its champion
scored -0.8611, the independent agents averaged -0.8561 and the best of them scored -0.8483.
Regraded on a copy, the ladder now finds the eight agents `unclear` on the vault (no pair of
their seven distinct candidates is told apart once the number of pairs is allowed for; the best
and the worst are 0.0128 apart, with a standard error of 0.0055), and the pool check finds them
`apart` on the last confirmation slice (12 of 21 pairs). So the separate attempts did differ,
and the champion stood with the weakest of them on the vault: the level 0 is not explained by
there having been nothing to gain.
What this shows: that build of the loop ran end to end, and a certificate means that the
champion beats the baseline on untouched data, not that a swarm was needed to find it; on that
problem one agent did as well for about a twentieth of the cost. What it does not show: anything
about harder problems, about the `wide`, `standard` or `deep` presets, or about swarms in
general. It is one run against one pool, on a problem a single agent solves, and it was made
with an earlier build, before seat keys and the stricter gate and certification rules. Until a
ladder on your own problem says otherwise, assume that independent attempts plus the evaluator
would do as well.

The build has been run live in seven ways, none of them with a ladder. Five were made before the
different-starts rule and the line measurement described above were added; the round with
different starts is the only swarm run with them, and the last involved no swarm at all. What
each shows is stated with it; none of them shows that a swarm beats independent agents.

- **Round 1 on `examples/finance-signal`** (`smoke`; 19 agent sessions, plus 12 that a spending limit
  cut off before the run was resumed; about 1.8 million tokens). The explorers reached a development
  Sharpe of 4.95 against the baseline's 0.27 with a strategy half built on the feature that is planted
  to work in the development period only. The host re-executed 52 results (19 verified, none refuted),
  two leakage reviews found nothing, and the gate tested the finalist once on a fresh slice: gain
  0.095, standard error 0.86. Nothing was released. A result that looked large in-sample was stopped.
- **Round 2 of the same run** (21 sessions, about 1.9 million tokens). The director read the digest
  and the gate result and redirected both groups. One seat built on the other group's slow-trading
  rule and added a burst-day tilt learned from past data only. The gate released it on the next fresh
  slice: paired gain 1.47, standard error 0.50, z 2.93. A rebuild from the written method card alone
  reproduced it exactly, and the red team found no leak. It contains two of the three effects planted
  in the example. That launch left the vault sealed, because it had been asked for a second round
  and not for certification. Certified afterwards on request (6 more sessions): the vault, opened
  once, gave the champion a Sharpe of 2.01 against the baseline's 0.94, a paired gain of 1.08 with a
  standard error of 0.43 (z 2.48), and every check the certificate lists passed. Tier: `certified`.
- **Round 1 again, with different starts** (a fresh run of the same problem, `smoke`; 20 agent
  sessions, about 6.0 million tokens, 287 minutes over two launches, the first stopped by a network
  error after the scout). The scout again ranked the planted feature first. The director gave it to
  one group and named it in the other group's `does_without`. The host measured three distinct
  lines among the four first drafts (how alike: -0.02 to 0.90, mean 0.18), against one in the first
  round above (0.79 to 0.96). Neither first draft built on the feature beat the incumbent on the
  selection split, and one of those two seats moved off it in the second stage. The gate released
  the other group's finalist on the first fresh slice: paired gain 3.72, standard error 0.74, z
  4.99, where the first round above had found a gain of 0.095. The vault was left sealed, because
  certification was not requested. One run, on an example built with a trap that rewards a second
  line: it shows that the rule changes what a round puts forward, not how often that pays on other
  problems.
- **Deep research, leap conjectures and the plan** on a fresh run of the same problem (`wide`,
  stopped after the charters; 14 sessions, about 2.0 million tokens, 54 minutes). Six researchers
  posted 72 sourced notes. The distant-fields share found that inventory theory, online algorithms,
  predictive control and signal denoising all derive the same rule for a cost charged in proportion
  to each change, a band with a move to its nearest edge, which the example's own answer key lists
  as unexplored. The synthesist then found the third planted effect, an interaction of two features
  that no earlier round had found, before any explorer ran. The director's six charters cover all
  three planted effects and the band rule; the interaction is the round's long shot.
- **Two sessions on one run** (a toy regression problem; 9 sessions in the lead, 6 in the wing). The
  wing waited for the lead's charters, joined the round, chartered a long shot of its own and posted
  a dead end; the lead's verification step found one wing joined and none unfinished, and its digest
  combined both sessions' work.
- **A question with no evaluator** (whether a trend-following allocation improves a stock and bond
  portfolio; three groups, 17 sessions, about 1.6 million tokens). The owner's hypothesis reached one
  group's brief and no other. Six gaps were named independently by two or three groups. Three
  challengers weakened most findings with specific counter-evidence; three judges ranked a ballot of
  fifteen, all putting the same finding first, and a shared gap second. The written findings say the
  owner's hypothesis was weakened and that the panel's confidence is low to moderate. The step that
  saves the written findings failed in that run and was fixed afterwards.
- **Twelve independent agents on `examples/coinvest-screen`, no swarm** (a test of whether charging
  agents with another field of research helps; 10 sessions of research and 12 of building, 3.3
  million output tokens by the transcripts). Four agents were each given a distant field and a
  reader's notes on it, four an angle of the problem's own field and notes, four nothing; the
  design and the bar were written down first, though not committed before the run. Scored on 96
  fresh worlds from the example's generator, the arms ended level: mean
  gains over the incumbent of 0.0233, 0.0234 and 0.0236, against 0.0250 for the example's reference
  solution. All twelve finalists were one line by the measure above, and the pool check called
  them `level`. Every far-field agent did carry something from its notes into its finalist; the
  agents without a charge reached the same kind of model unprompted. One synthetic problem with a
  conventional planted structure, four agents an arm: it does not say what a distant field would
  do where the problem's own literature stops short. In this run eight of the twelve agents first
  took the incumbent's coarse selection score in `state` for its dev score; `state` now names both.

Not yet run live: a `wide` run past its plan (its six lines, gate and certificate), the `standard`
and `deep` presets, the exact regime, the ladder on the current build, the workflow of the pool
check (its command was run on copies of recorded runs and on those twelve agents), the research
the director can request in later rounds, the scout that maps an existing codebase, a later
round's director reading the line measurement, and the different-starts rule across wing
sessions.

## Development

From the kit directory:

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest tests -q
    uv run tests/check_workflows.py          # parse and dry-run the workflow scripts, no tokens spent
    uv run scripts/build_agents.py           # regenerate agents/ after editing roles/

The tests run as `python -m pytest` inside an environment uv builds for the command; there is no
project environment to activate, and the suite takes several minutes. `check_workflows.py` also
compares the seat keys the workflow scripts derive with the host's.

Licence: MIT.
