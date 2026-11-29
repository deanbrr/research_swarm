# Coordinator mode: running the swarm by hand

The scripted loop (`swarm-loop`) decides who works on what once per round. That is reproducible
and hands-off, but it is also rigid: nothing reacts to a result until the round ends. The best
documented small-scale coordinated-agent research (a few dozen subagents) was not scripted at
all. One long-lived coordinator read each agent's final report, wrote the next agent's brief as a
research memo, and launched agents as fronts opened or closed.

Coordinator mode is that way of working, on top of the same toolkit. You, the main session, are
the coordinator. The blackboard, the evaluator, the gate, the vault and the certificate are
exactly the same commands; only the orchestration changes. Nothing here has been shown to beat
the scripted loop, or the reverse. If it matters to you which is better on your kind of problem,
run both and put each on the ladder.

Use it when the problem is exploratory enough that a fixed round structure would waste most
seats, when you want to steer closely, or when the run is small. Prefer the scripted loop when
you want a run you can repeat, compare and leave alone.

## Setup

    SWBIN = uv run "<kit>/scripts/swarm.py"
    SWBIN init --contract <problem>/contract.json --run <run>     (prints host_key once: note it)
    SW    = SWBIN --run "<run>"
    SWH   = SW --key <host key>                                   (host commands; keep it to yourself)
    SWH key --seat director                                       (a stage-free key: your own seat)
    SWD   = SW --key <director key>                               (your own seat on the blackboard)
    SWH key --seat A.1,A.2,B.1 --stage r1e1                       (stage keys: one per exploring seat, for round 1, stage 1)

`init` creates a run with seat keys. It prints `host_key` and `seat_secret` once, and no command
prints them again. You work with the host key: it authorises the host commands (here `key`,
`verify`, `gate` and `certify`; `roles/host.md` lists them all). You do not need `seat_secret`
(it is for orchestration scripts that derive keys themselves) and you never need the host token:
`SW token` is recorded in the audit log, and the certificate marks a token issued in a keyed run.

The host accepts a seat's commands only with that seat's key, so an agent cannot borrow another
seat's selection looks or sign a verdict under another role's name. Mint a key for each agent
when you are about to launch it, and give the agent a command prefix that carries its own key
and only that key. There are two kinds of key:

- **Stage keys for exploring seats.** `SWH key --seat A.1,A.2 --stage r1e1` returns keys that the
  host accepts only together with `--stage r1e1`. The agent's prefix is
  `SW --key <its key> --stage r1e1`, and it adds no `--stage` of its own. With such a key a seat
  cannot declare itself out of its blind stage or relabel its selection looks. An exploring seat
  that goes on to a second stage, or works in a later round, gets a new key for that stage
  (`--stage r1e2`, `--stage r2e1`). Name exploring seats `<group>.<number>` (`A.1`, `B.2`); the
  host's blind-stage rule recognises them by that form.
- **Stage-free keys for every other role.** `SWH key --seat director` (and likewise
  `consolidator`, `scribe`, `replicator`, `scout.1`, `skeptic.<lens>.<message id>`). The prefix
  is `SW --key <its key>`. The role of an id is its first dot-separated part, matched exactly,
  so `skeptic.leakage.M000012` is a skeptic and has to be spelt that way.

`--key` and `--stage` are accepted before or after the subcommand. In a run with seat keys every
blackboard lookup is made as somebody: `bb search`, `bb read`, `bb thread` and `bb find` all
need `--seat <id>` and that seat's key. The host key is not a seat: it cannot post or `bb read`
as one (it can run `bb search`, `bb thread`, `bb find` and `bb dump` without a seat). For your
own charters and reading you use the director's seat (`SWD`).

Read `roles/CONSTITUTION.md`, `roles/TOOLS.md`, `roles/director.md` and `roles/host.md`. If the
problem deserves outside knowledge, dispatch scouts first (`roles/scout.md`: one on the dev data,
and for each web share a lead and researchers following the card's deep research protocol), and
before you write each round's charters dispatch a synthesist (`roles/synthesist.md`, seat
`synthesist`, a stage-free key) for leap conjectures; one line per round is a long shot. In this
mode you hold the director's role and the host operator's role yourself, and the same discipline
applies: **you do no exploration with your own hands.** A coordinator that starts computing stops
coordinating, and its context fills with detail it then cannot afford to carry.

## The loop you run

1. **Open fronts.** List the distinct lines worth trying (approach families, problem variants,
   the opposite hypothesis, an easier rung). Record a forecast for each: your probability that it
   yields a verified improvement. Post each as a `charter` message so the record shows what you
   intended before you knew the outcome:

       SWD bb post --file <charter.json>                (the message's author is "director")

2. **Brief and launch.** For each front, launch one `swarm-research:explorer` subagent (Agent tool)
   with a brief you write for it. Launch independent fronts in the same message so they run
   concurrently. A brief contains, in this order:

   - the run directory and the agent's command prefix (`SW --key <its stage key> --stage r<r>e1`),
     to be used verbatim; the seat id (`A.1`) and the round number, which it passes as
     `--seat A.1 --round <r>` where a command takes them. With the stage `r<r>e1` the host keeps
     round r's messages by other exploring seats out of that seat's searches, reads, threads and
     finds (a first, independent draft). To let a seat read its peers, launch it for an exchange
     stage with a key minted for `r<r>e2`;
   - **READ FIRST**: specific paths and message ids, each with the one fact it carries;
   - **IDEA TO DEVELOP**: two or three sentences;
   - **DO**: three to six numbered steps;
   - **RED-TEAM**: the specific way the idea could be empty, and the test that would show it;
   - **DELIVERABLE**: evidence posted to the blackboard, a notebook checkpointed early, and a
     final message of at most 300 words, **verdict first** (`viable`, `partial` or `empty`),
     listing the message ids posted and the top remaining risk.

   The subagent sees nothing but its brief and the files it names. It cannot see your
   conversation or the other agents. Whatever it needs to know must be in the brief, as a path or
   as a fact, not as your paraphrase of somebody's conclusion.

3. **Read verdicts, not transcripts.** When an agent returns, read its final message and, if you
   need more, the messages it posted (`SWD bb read --ids <ids> --seat director`; `SWD bb search
   --q <words> --seat director` finds others). Do not pull its working files into your context.
   If it died mid-way, its notebook and posted messages are still there: launch a new agent in
   the same seat, with the same key and stage, told to continue from them.

4. **Verify before you build on anything.** Run the host's mechanical check on what was posted,
   then send skeptics at the candidates that matter:

       SWH verify --round <r>
       SWH key --seat skeptic.<lens>.<message id>       (each reviewer has a seat and a stage-free key of its own)
       Agent: swarm-research:skeptic, one lens each, told which message to attack

   `verify` re-executes every result on the selection split, posts the host's own verdict on
   each (lens `mechanical`) and, where the contract has placebo data, runs the placebo control
   on it. The gate takes no finalist without that host verdict, so `verify` is not optional.
   Results on other open splits are sampled, the most cited first, up to 12 per call.
   `integrity_only` in the reply counts what got no host verdict: the results beyond that
   sample, and every fact or source that rests on a file or a URL. `verify` does not re-run the
   command behind a quoted file or open a URL; a skeptic with the `source-check` lens does that
   for the facts you lean on.
   Keep skeptics blind to one another: each gets the claim and its lens, not the other verdicts.
   A skeptic posts its verdict under its own seat id. The host rejects a `refuted` verdict
   unless it carries the reviewer's own demonstration: `evidence.eval_id` naming an evaluation
   that skeptic itself requested (a variant scored on the dev split under its own seat id; the
   evaluation the target rests on, or another seat's, is refused), or a quoted output file. A
   reviewer withdraws a verdict by posting a later one on the same target that names the first
   in `supersedes`; a withdrawn verdict counts for nothing at the gate or in the certificate.

5. **Consolidate.** Launch `swarm-research:consolidator` (seat `consolidator`) to write the
   digest for the round, or write it yourself from `SWH bb dump --round <r>` following
   `roles/consolidator.md`: facts with message ids, dead ends, conflicts, nothing persuasive. A
   `digest` message is accepted only from the author `consolidator`, so to post your own you
   mint that seat's key (`SWH key --seat consolidator`) and post with it.

6. **Gate.** When a verified finalist that a reviewer could not break beats the incumbent on the
   selection split:

       SWH gate --preview --require-review --round <r>  (who qualifies, and why the others do not; spends nothing)
       SWH gate --auto --require-review --round <r>     (decides round r; spends a confirmation slice if a challenger qualifies)

   The rule picks the challenger: the best finalist, on the exact selection scores the host
   holds, that the host itself re-executed in step 4 (a standing host verdict, lens
   `mechanical`, `verified`), that carries no standing refutation, is healthy, beats the
   incumbent, has not been tested before, and that at least one reviewer marked `verified`. Do
   not overrule it. `--challenger <id>` only restricts the rule to that candidate, which still
   has to qualify. A reviewer's `verified` does not replace the host's re-execution: before
   `verify` has run, the preview passes every finalist over with "the host has not re-executed
   it". A candidate scored on other units than the baseline carries the health violation
   `units_scored` and is never a finalist.

   The gate decides each round once. `gate --auto` closes round r even when nobody qualifies
   (`no_challenger`, no slice spent), and a second call for the same round returns the recorded
   decision (`already_decided`) and runs nothing. So look at the preview first, and run the gate
   when the reviewers have posted. The next gate needs the next round number.

   A candidate gets one confirmation attempt. One that was tested and not released is passed over
   from then on, and so is a near-copy of it (per-unit selection scores that correlate at 0.995
   or more). A flat result is final for that candidate: a challenger that keeps being re-tested
   until it passes has not passed. When the slices are used up the gate answers `no_slice`.

7. **Redirect.** Close fronts whose dead ends cover them, move seats to what the evidence
   supports, hand verified artifacts from one front to another by id, and open the next rung.
   `SW credit` shows which lines produced verified, cited and released evidence. Then go to 2.

8. **Certify once**, when you stop. Ask the host who the champion is (`SW state`) and which
   message reported it (`champion_message` in the gate's reply, or
   `SWD bb find --cand <id> --seat director`):

       SWH key --seat scribe,replicator,skeptic.redteam.<lens>      (stage-free keys)
       Agent: swarm-research:scribe       (method card of the champion)
       Agent: swarm-research:replicator   (rebuilds it from the card alone; verdict with lens "replication")
       Agent: swarm-research:skeptic      (final red team, lenses not yet used; seat skeptic.redteam.<lens>)
       SWH certify
       SW report

   The replication is something the host recomputes, so the replicator has to leave it the
   means. Its seat id is exactly `replicator`. It writes its rebuild as a new candidate file,
   scores it on the dev split under its own seat
   (`SW --key <replicator key> eval --candidate <rebuild> --split <dev split> --seat replicator --round <r> --stage replicate`),
   and posts a `verdict` on the champion's result message with `"lens": "replication"` and
   `"evidence": {"eval_id": "<that evaluation>"}`. A verdict that cites no evaluation of the
   replicator's own, or one of the champion's own snapshot, does not count. The host compares
   the rebuild's per-unit scores with the champion's; a `verified` replication passes at a
   correlation of 0.995 or more, and the comparison is in the certificate
   (`champion_record.replication_checks`).

   `certify` checks its review precondition before it runs anything: the vault is opened only
   for a champion whose result message carries such a replication verdict and at least one
   standing reviewer verdict of `verified` or `refuted` (an `inconclusive` one is not a review).
   Without them it stops with an error that names what is missing, and the vault stays sealed.
   `--allow-unreviewed` opens it anyway, with a tier of `supported` at best; that choice belongs
   to the person who owns the run. Opening the vault closes the run: every later gate is
   refused, so certify when the search is over, not before. If nothing was released, `certify`
   reports `no_improvement` and leaves the vault sealed. (An exact-regime problem has no vault:
   there `certify` does not stop for a missing verdict, the tier is then `supported`, and the
   run is not closed.)

## Rules that matter more in this mode

- **The host key stays with you.** Never put it in a brief, a message or a file. An agent gets
  its own seat key and nothing else: an exploring seat a stage key, never a stage-free one.
- **One attempt, one decision.** The host gives a candidate one confirmation attempt and a round
  one decision, whoever asks. Do not look for a way around either: the same idea under another
  name or in another round is still the same test.
- **Brief for independence.** If two fronts should be independent attempts, do not tell either
  what the other found until both have reported.
- **No unlogged channel.** Everything one agent learns from another goes through the blackboard.
  Do not relay a result from memory in a brief; cite the message id and let the agent read it.
  Your summaries are where attribution errors enter.
- **A fixed budget of looks.** The selection budget and the number of confirmation slices do not
  grow because you are steering by hand. The host counts selection looks per seat: per stage, and
  between two round closes whatever stage ids you hand out (a round is closed by its gate
  decision). A coordinator who peeks is the most adaptive analyst of all, and `probe` on a
  held-out split is a peek: it makes the run uncertifiable.
- **Count what you spend.** The ladder needs the swarm's cost. Note the output tokens of each
  agent you launch, or use the session's usage report, so the comparison can be made at equal budget.
