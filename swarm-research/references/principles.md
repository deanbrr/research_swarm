# Why the kit works the way it does

Every mechanism in this kit is there because of a measured result, a documented failure, or a
defect that an adversarial review of the kit itself demonstrated, not because it seemed like a
good idea. This page gives the reasoning and where it comes from, so that you can judge it, and
change it when better evidence appears.

## What the evidence does and does not show

Four kinds of source shaped the design: three controlled studies, first-party accounts of large
efforts, the literature on fooling yourself with data and, since its first runs, the kit's own
run records. They are not equally strong, and the kit leans on them in proportion.

**A controlled study of agent groups.** He et al., *Recursive Collective Intelligence: Emergence
on an Equal-Budget Ladder in Multi-Agent LLM Systems* (arXiv:2611.32606, November 2026). It
grades groups of language-model agents against the *same compute spent on independent agents*,
and finds that most multi-agent methods do not beat that baseline. Its results are the hard
constraints of this kit:

- A group beats independent agents only when interaction **moves information that no single agent
  holds**. When every agent sees the whole problem, debate, shared blackboards and coordinators
  stayed at or below a plain vote over independent answers.
- **Facts help; arguments mislead.** Groups that forwarded facts verbatim beat every possible
  selection among independent answers. Groups that exchanged conclusions and reasons did not:
  readers adopt a confident conclusion in place of the facts they lack. A comment attached to the
  facts misled even an agent that held every fact.
- **Designed organisation is cheaper than negotiated organisation.** Groups that organised
  themselves spent about two thirds of their tokens on coordination. (The paper's "less than half
  the tokens" comparison for prompted organisation is labelled descriptive by its authors.)
- **A new generation is released only on fresh evidence**: the candidate must beat its parent on
  tasks no earlier round used, paired by task, by a margin measured in standard errors, while
  passing health gates. A confirmation set that is reused inflates whatever it once selected.
- **Credit must charge wrong claims to their author** and split duplicated findings; rewarding
  each agent's own success, or the team as a whole, made agents claim more and worse.

Its experiments use small open models on hidden-profile, document, planning and card-game tasks.
Whether the same holds for frontier models on quantitative research has not been measured. That
is what this kit's ladder is for.

**A second study, of teams against independent agents.** Wang et al., *Test-Time Compute Scales
Better with Parallel Agent Teams* (arXiv:2611.09798, November 2026). On twelve long optimisation
tasks where a verifier scores every attempt, it compares three ways of spending a budget of
agents: independent agents with the best kept, one large team sharing a forum, and several small
teams with a forum each and the best team kept. With a 27B open model in twelve-hour sessions,
ten teams of ten beat the best of 100 independent agents on 10 of 12 tasks and beat one team of
100 on all four tasks where that was run. Teams in which one agent assigned the work scored
below flat teams on all four tasks tested and below independent agents on three.

- What it adds to He et al.: when every attempt can be scored, agents create information as they
  work (what was tried and what it scored), and sharing those results helped small groups even
  though every agent saw the whole problem. That is the same condition, information no single
  agent held, met by the search itself.
- What limits it here: with a stronger model the teams' lead disappeared on five of eight tasks;
  the frontier model in the study ran only as independent agents; team members used up to 2.2
  times the tokens of an independent agent; and every score came from a verifier the agents could
  query freely, with no held-out data to protect.
- What it does not show: that its arrangement beats this kit's. Its one arm with assigned work
  is a manager who hands out tasks during the work while the workers never hear from each other,
  and that arm did worst. The kit's director writes charters once per round, and the seats then
  work, and exchange inside their group, without it; the paper has no such arm, none with a
  blind first stage and none with a gate on fresh data, and its smallest budget for comparing
  team sizes is twenty agents. The kit's team sizes, its director and its blind stage were left
  as they are.
- What the kit took from it: the paper's account of why keeping the best of N attempts helps.
  The expected best is the attempts' mean plus their spread times a factor that grows slowly
  with N, so attempts that barely differ leave nothing to select. The paper's weak model varied
  a great deal from run to run; its frontier model did not, and more runs of it added little.

**A third study, of one agent's runs against each other.** Cai et al., *Fork-and-Flush: Escaping
Idea Basins in Autoresearch Agents* (arXiv:2610.07447, October 2026). On thirteen long
optimisation tasks scored by a deterministic checker (on one of them the score is read on a
sealed test split) it compares three ways of spending the same compute: one agent with the whole
budget, four independent agents with a quarter each and the best kept, and its own scheme, in
which four copies of the leading agent restart at fixed points from its files with an empty
conversation and the best scorer carries on. Normalised mean scores were 0.47, 0.54 and 0.78.
The scheme had the higher mean than the four independent agents on all thirteen tasks (our count
from its table; four or five runs a cell, three of the gaps are tiny, and the paper reports no
significance test).

- What it adds: with frontier models, separate runs of one agent on one task end far apart and
  stay there (eight runs on one task fell into five groups of approach and finished between
  68.3 and 100.0), and that spread is what selection and restarts feed on. Its authors'
  hypothesis is that the spread is largest at the edge of what a model can do. They tested it
  on one family of problems of graded size, with small open models: the spread was largest
  where the model reached about half of what a reference solver reaches, and vanished where
  the problem was easy for it or out of its reach.
- What it means for the ladder: agents that never communicate, but restart from the best state
  so far, beat the best of the same compute spent on independent attempts. Beating independent
  agents, even at level 3, is therefore not evidence that exchange produced the gain.
- What limits it here: its scores are exact, so keeping the top-scoring copy is safe. Here a
  score is an estimate from a data split, and picking the best of four is what the gate exists
  to check. Its budgets were set where single runs had flattened, which is where a restart
  helps most. The schedule was chosen on development runs of six of the thirteen tasks, and on
  four of the six benchmark tasks added afterwards the gain over independent agents is under
  3%. A fresh conversation alone beat one long run on six of eleven tasks and lost on five;
  copies that kept the conversation, with the best kept, won on ten of eleven.
- What it does not show: that its scheme beats this kit's. No arm has agents that exchange
  anything (its authors name that as future work), and none has a blind stage, a gate or a
  confirmation on fresh data. The loop already has the parts the study isolates: seats work in
  parallel and the host selects among them, every stage is a new session on the seat's own
  files, and every brief says where the incumbent's code is. The loop was left as it is. Its
  nearest configuration to the scheme is `scale: "wide"` with `rounds` above 1: lines that
  are independent inside a round and can restart from the incumbent in the next. It is not
  the same thing (seats read earlier rounds' posts and the digest, and each round spends a
  confirmation slice), and it has not been run live.
- What the kit took from it: the ladder now reports whether the independent agents could be
  told apart from each other by the contract's own paired test (`apart`, `unclear` or
  `level`), and words its reading accordingly; the same check can be run on independent agents
  alone, before a larger run is paid for (the pool check, `ladder --pool-only`; "Is there
  anything for more agents to find?" in the operating guide); and the ladder's description no
  longer steps from level 3 to exchange. Its readings of levels 2 and 3 name building on the
  incumbent among the things that may have produced a gain.
- A word that must not be confused: `level` here is a verdict on scores, from held-out data.
  It is not the "alike" of `swarm diversity` below, which says how closely two candidates move
  together unit by unit on the dev split. The eight agents of the toy pool were 0.98 to 1.00
  alike by that measure and `apart` by this one on a confirmation slice: candidates can move
  together almost perfectly and still differ in score by more than noise.

**This kit's own records.** The kit's measurement of how alike candidates are (`swarm
diversity`, described in the operating guide) applied to the recorded rounds. In round 1 of the
run on the trading example, one scout had ranked a feature first on the dev split and the
director wrote it into all four briefs, as a reference, a fixed base or a frozen forecast; every
seat's first draft was built on it, the four candidates were 0.79 to 0.96 alike, the feature was
the one planted to fail out of sample, and the round released nothing. In round 2 the first
drafts fell into three distinct lines, and that round released. On the toy problem, eight
independent agents given one prompt ended 0.98 to 1.00 alike, six of the eight on the identical
score (each agent has a run folder of its own, so this figure comes from the same arithmetic
applied across the eight folders, not from the command). Two rounds and one pool at toy scale,
not a study, and nothing here shows that more different lines find more. They are why the
director is now told to keep an unconfirmed lead out of half of the charters, and why the lines
are measured afterwards. A fresh smoke run of round 1 with that instruction in place had three
distinct lines among its four first drafts (-0.02 to 0.90 alike, mean 0.18), and the gate
released, on its first fresh slice, the finalist of the group that did without the feature. One
run, on an example built with a trap that rewards a second line.

**Accounts of large coordinated-agent research efforts.** In 2026 several laboratories reported
mathematical results obtained with many coordinated agents, ending in machine-checked proofs.
The accounts are first-party and none includes a compute-matched baseline. What they describe:
agents split into groups that were given different variants of the problem, including opposite
hypotheses; an easier related problem solved first and handed on as context; periodic
consolidation of intermediate results into follow-up prompts; and a final formal check. They
also describe failures worth more than the successes: free-form collaboration in which agents
lost track of the project state; a scripted fan-out of many short-lived agents that produced
nothing usable where a coordinator writing detailed briefs for a few dozen agents did; and
"isolated" agents that opened their own channels through shared storage. One of the laboratories
has said on record that it attributes little of its result to the multi-agent arrangement and has
not run the single-agent comparison. Read these accounts as engineering notes, not as evidence
that swarms work. (This paragraph summarises what a research pass retrieved from the
laboratories' own posts and interviews in late November 2026. It was cross-checked by a second
pass but not by a person; go to the primary sources before you rely on any detail of it.)

**The literature on fooling yourself with data.** Backtest overfitting (Bailey and Lopez de
Prado), data-snooping tests (White; Hansen), adaptive data analysis (Dwork et al.; Blum and
Hardt), forecast comparison (Diebold and Mariano; Hansen, Lunde and Nason), and the audits of
automated-discovery systems that found them selecting on test data and exploiting their own
checkers. A swarm is a machine for producing many hypotheses quickly, which is exactly the
situation that literature is about.

## The rules, and what enforces each

| rule | what the kit does | why |
|---|---|---|
| The check is written before the search | A contract with a frozen, hashed evaluator. `init` refuses a contract without a valid baseline, and an evaluator that scores the baseline differently twice unless the contract declares it non-deterministic. Every later command that reads the frozen contract re-checks it against the host's hash, and every evaluation re-hashes the evaluator. | Every published automated-discovery system whose checker could be gamed had it gamed. |
| Scores come from the host, never from an agent | For a seat the only path to a score is `swarm eval`. A `result` message carries numbers the host copied from the ledger, and must cite an evaluation its own author requested. | Self-reported metrics are the most common source of fabricated or optimistic results in agent pipelines. |
| Evidence, not arguments | Typed messages; a fact must point at an evaluation or quote its artifact. The host checks what can be checked mechanically: references exist, quotes are verbatim in the cited file, a score comes from the ledger, a result cites its author's own evaluation. It cannot check that a quoted file was produced by the stated command, or that a URL says what is quoted; reviewers do that, on a sample. | He et al.: fact forwarding reached the top of the ladder, argument exchange did not. |
| Independent first drafts | Stage 1 of every round is blind: under the stage id `r<N>e1` the host keeps round N's messages by other exploring seats out of a seat's searches, reads, threads and finds. Exchange starts in stage 2. In a run with seat keys an exploring seat's key is issued for one stage and works with no other, so a seat cannot declare itself out of its blind stage; with a stage-free key, or in a run without seat keys, the stage is the caller's own statement. | Seeing peers' answers shrinks diversity and raises confidence without raising accuracy. |
| Information is split on purpose | The director gives each group a different approach family, problem variant and share of the material; scouts each read a different share. A lead the gate has not released is written into at most half of the groups' charters, and every other charter names it as something its group does without; the only starting point all groups share is the incumbent. These are instructions to the director and the seats: the host does not enforce them, and its measurement (next row) shows how alike the lines turned out, not whether a group kept to its restriction. | Agents that see the same thing are extra samples, bounded by the best of them. In the recorded run it was the director's own briefs that put one unconfirmed feature under all four seats. |
| The lines are measured, not assumed | After each round the host compares the candidates the seats put forward (each seat's last finalist; unit-by-unit scores on the dev split with the incumbent's regressed out), counts the distinct lines among the first drafts and at the end of the round, tells the next round's director, and prints it in the report (`swarm diversity`). | Keeping the best of N attempts gains with how much the attempts differ (Wang et al.: the expected best is the mean plus the spread times a slowly growing factor). A charter's title is not evidence that they do. |
| How often leads survive is counted, not assumed | In the statistical regime, after the gate of a round whose charters named a lead, the host records what became of it: a candidate on the line of the groups that held it passed the gate, or was tested at the gate and showed no gain, or failed on the selection split, or held-out data did not settle it (`swarm lead save`). `swarm lead tally` adds the records up over runs. | Giving a lead to half of the groups trades effort on a real lead for protection against a false one. Which way that trade goes depends on a rate that no single run shows. |
| Organisation is designed, not negotiated | The loop is a deterministic script; roles and hand-offs are fixed; reading is budgeted. | Self-organisation cost about two thirds of tokens in He et al. |
| The challenger is chosen by rule, on scores no seat has seen | Finalists are ranked by the host on their exact selection scores; seats see a coarse value and a rank. The gate takes the best one that the host itself re-executed (its own `verified` verdict from `verify`; a reviewer's does not replace it) and against which no refutation stands; with `--require-review`, as in the loop, at least one reviewer must also have marked it `verified`. Naming a challenger restricts the rule to it; it does not force it through. | A choice made by an agent, or on numbers agents can see, is one more thing the search adapts to. |
| Identities are keyed | Runs have seat keys by default. A seat's key is an HMAC of its id under a secret the host holds, so one key does not give another; the host refuses a seat id without its key, and host commands without the host key. An exploring seat's key is bound to its stage as well, every board lookup is made under a seat id, and a role is the first dot-separated part of an id, matched exactly. This binds actions that go through the kit. It is not a sandbox: a process that reads the host's directory has every key. | Budgets, reading limits and reviewer independence are per seat, so a seat id has to mean something. The first version's keys could be computed from one another. |
| Selection feedback is rationed | The selection split returns a coarse score and one bit, on one shared grid for the whole run that is re-anchored on each released champion. A seat gets a few looks per stage, and a bound per round that holds whatever stage labels it uses; looks are reserved before the evaluator runs. | Agents that share a blackboard are one adaptive analyst; full-precision feedback on a reused set is how it gets overfit. |
| Releases need fresh data | One confirmation slice per gate, a paired test on exactly the same units for challenger and incumbent, a threshold in standard errors, health gates. Where one slice must be reused, each gate tests at alpha divided by the planned number of gates and publishes the decision only. | He et al.'s gated recursion; the reusable-holdout guarantees are vacuous at realistic sample sizes, fresh slices are not. |
| One confirmation attempt per candidate | A challenger that was tested and not released is never offered again, and neither is a behaviour twin of it (per-unit selection scores correlating at 0.995 or more). The gate passes it over and says why. | A candidate re-tested on fresh slices until it passes has not passed; that is the multiple-testing error the slices exist to prevent. |
| One decision per round | A gate asked again for a decided round returns the recorded decision and runs nothing. `round save` cannot overwrite a round's snapshot. | An orchestrator that retries after a timeout must not get a second test out of it. |
| The winner is discounted | The ledger counts every candidate scored through the host; the certificate reports the optimism of a best-of-N choice, deflated statistics, and the winner's-curse-corrected gain. | The best of N noisy scores looks good by construction. |
| One unbiased look | The vault is opened once, after the search, for one pre-registered comparison. `certify` opens it only for a champion with a replication the host can recompute and a reviewer's verdict of `verified` or `refuted` on record, unless told otherwise; it checks that before it runs anything. Opening it closes the run: every later gate is refused. A run whose held-out data was probed for acceptance testing can never be certified. | It is the only number in the run that no decision depended on. |
| A control where the claim must fail | Placebo splits: data with the signal destroyed. A significant gain there refutes the candidate. | Borrowed from the mathematics efforts' "proves too much" tests. |
| Mechanical checks come first | `verify` re-executes every result on the split the gate ranks on and, where the contract has placebo data, runs the placebo control on it. Results on other open splits are sampled, the most cited first, up to 12 per call; the rest get integrity checks only. A failed re-execution is decisive on its own. The gate takes no finalist without the host's own verdict from `verify`, and a certificate whose champion has none ("mechanical verification: not run") is `supported` at best. | Panels of model judges are highly correlated, so mechanical checks carry the weight. |
| A refutation needs a demonstration and is not outvoted | Skeptics hold one lens each. The host rejects a reviewer's `refuted` verdict unless it cites an evaluation that reviewer itself requested (not the one the target rests on) or a quoted output file. One standing refutation keeps a result out of the gate however many reviewers found nothing, and one standing reviewer refutation of the champion caps the certificate at `supported`. Verdicts are not tallied; a verdict its reviewer withdrew counts for nothing. | A count of referees who found nothing is not evidence against one who showed a failure, least of all when the referees share a model family. |
| Rebuild it from the description | Clean-room replication from a method card, by an agent that is given the card and told not to open the code. The replicator scores its rebuild as a candidate of its own and cites that evaluation; the host compares the rebuild's per-unit scores with the champion's and accepts a `verified` replication only at a correlation of 0.995 or more. A verdict that cites no such evaluation does not count. The host cannot check that the rebuild was made blind. | Catches results that depend on something nobody wrote down. |
| Wrong claims cost their author | Credit penalises refuted messages, splits duplicates, and flows along citations. | He et al.'s Shapley credit; the alternatives reward volume. |
| Lineage is logged | Append-only blackboard with citations, a read log, content-addressed candidate snapshots. An audit log records what goes through the host: host commands, requests to evaluate held-out data, rejected attempts to cite the host's files. It cannot see a process that reads the files directly, and the certificate says so. | Without it nobody can say where a result came from, including the swarm. |
| The champion follows from the host's records | The host keeps its own copies of the gate records and its own champion pointer; the copies agents read decide nothing. `certify` checks that the champion is the one those records release and recomputes every statistical release from the stored per-unit series. A mismatch is decisive. | A pointer that anyone on the machine can edit must not be what names the winner. |
| Measure whether the swarm was needed | The equal-budget ladder against independent agents. It also reports whether those agents could be told apart from each other by the contract's own paired test, and the same check runs on a pool alone before a larger run (`ladder --pool-only`). | Nobody else has measured it for you. The spread between separate attempts is what selection among them feeds on (Cai et al.); where the contract's test cannot see one, a level 0 says little. |

## When not to use a swarm

- One agent is usually right already, or the work is a single tightly coupled derivation: use one
  strong agent and spend the budget on depth.
- Every agent would see the same information and the check is cheap: run independent attempts
  and keep the best by the evaluator. That is the level-2 baseline, and it is strong. (Give the
  attempts different starting points: the same model given the same prompt eight times ended
  0.98 to 1.00 alike on this kit's toy problem, six of the eight on the identical score.)
- The pool check finds the independent agents `level`: the contract's own test sees no
  difference between separate attempts, so selection among them has nothing to work with.
  (`unclear` is not this case: it means the slice could not say. And the check says nothing
  about what agents that are given different starting points, or that exchange findings,
  would reach.)
- There is no executable check: a swarm then amplifies confident error as readily as insight.
- The data cannot support fresh confirmation slices with useful power: more agents will not
  create evidence that is not there.

## What this kit cannot do

- It cannot tell you whether the evaluator measures what you care about. The evaluator is the
  definition of success; everything downstream is only as good as it is.
- Its sealing of held-out data is procedural, and so are its seat keys. Agents are told not to
  read the host's directory, what goes through the kit is logged, and candidates are linted, but
  a process on the same machine can open a file, and the log does not see it. For
  adversarial-grade isolation the evaluator has to run somewhere the agents cannot reach.
- It cannot tell whether a review was carried out, or whether a rebuild was made without sight
  of the champion's code. It requires the verdicts to be on record before the loop's gate and
  before the vault, it rejects a refutation without the reviewer's own demonstration, and it
  recomputes a replication from the rebuilt candidate's scores; but a reviewer's `verified`
  verdict is a statement, and the host takes it as given.
- Its release test holds its level only for dependence it can see. Measured on AR(1)-shaped
  differences with no true gain, the default test (`gate.se: ewc`, nominal 5%) released between
  4.6% and 5.3% of the time on slices worth at least 25 independent units. Persistence hidden
  under noise is not detected (9.7% on 250 units in the case measured), and overlapping units
  are treated too cautiously unless the contract fixes `gate.ewc_dof`. The figures and their
  limits are in `contract.md`, "How often the gate releases by chance".
- Its referees are instances of one model family. Their errors are correlated; adding more of
  them, or other model families, buys much less independence than the count suggests.
- A language model has read about the real world up to its training cut-off. On real market data
  only a test period after that date is clean.
- The scripted loop is a design choice that has not been shown to beat a human-steered
  coordinator, or independent agents, on your problem. The one comparison recorded so far, a toy
  regression at `smoke` scale, came out at level 0: the swarm cost about 22 times one
  independent agent, and its champion did not beat the average of eight such agents on the
  vault. Regraded on a copy, the ladder now finds those eight agents `unclear` on the vault (no
  pair of their seven distinct candidates could be told apart once the number of pairs was
  allowed for; the best and the worst were 0.0128 apart with a standard error of 0.0055), and
  the pool check finds them `apart` on the last confirmation slice (12 of 21 pairs). So the
  separate attempts did differ, the swarm's champion stood with the weakest of them on the
  vault, and the level 0 is not explained by there having been nothing to gain. (The two
  outputs are in `live_runs/toy-ladder-independent-agents/regrade/`.)
  That grades one run on one small problem, not swarms in general. The ladder and the
  coordinator mode (`coordinator-mode.md`) exist so that you can find out rather than assume.
