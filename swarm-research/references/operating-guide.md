# Operating guide

## Requirements

- Claude Code with the Workflow tool (multi-agent orchestration) available.
- [uv](https://docs.astral.sh/uv/). Every Python entry point in the kit runs through
  `uv run`, which provisions Python 3.10+ with numpy and scipy on first use. A system Python is
  not needed and is not used.
- Check the installation once: `uv run "<kit>/scripts/swarm.py" selftest` must print `"ok": true`.

## Scale and cost

One "agent session" is a full agentic run (reading, coding, running experiments), not one model
call. The counts below are what `workflows/swarm-loop.js` launches for each preset on a scored
problem when every group delivers a finalist:

| | smoke | wide | standard | deep |
|---|---|---|---|---|
| groups x seats x stages | 2 x 2 x 2 | 6 x 1 x 1 | 3 x 2 x 2 | 4 x 3 x 3 |
| rounds | 1 | 1 | 3 | 5 |
| preflight (once) | 1 | 1 | 1 | 1 |
| scouting (first round only): the data scout, and for each web share a lead that plans, its researchers, a second pass in `standard` and `deep`, and the lead's synthesis | 1 (data only) | 11 (2 web shares) | 19 (2 web shares) | 41 (4 web shares) |
| explorer sessions per round | 8 | 6 | 12 | 36 |
| skeptic lenses per finalist | 1 | 1 | 2 | 3 |
| finalists sent to skeptics per round | 2 (each group's best) | 3 (`attack: 3`) | 3 (each group's best) | 8 (each group's best two) |
| other sessions per round: synthesist, director, verify, skeptics, source-check, consolidator, gate | 8 | 9 | 12 | 30 |
| research the director may ask for, per later round | none (one round) | none (one round) | up to 2 | up to 2 |
| certification: champion check, scribe, replicator, red team, certify | 5 (1 red-team lens) | 6 (2) | 7 (3) | 8 (4) |
| **total when every round releases** | **23** | **33** | **103** | **388** |
| total when nothing is released | 20 | 29 | 72 | 178 |

When nothing is released the method card, the replication and the red team are skipped
(certification is then two sessions), and `standard` and `deep` stop after two rounds in a row
without a release (`patience`). A group with no finalist gets no skeptics, so real runs land at or
below these totals. With `web: false` the scouting row is 1 for every preset. Measured on the
current build: one `smoke` round on the trading example, 19 to 21 sessions and 1.8 to 1.9 million
tokens; the research, the leap conjectures and the plan of a `wide` run, 14 sessions, 2.0 million
tokens and 54 minutes; a question with no evaluator with three groups, 17 sessions and 1.6
million tokens. The larger presets have not been run live.

What the presets are for:

- `smoke`: find out that the contract, the evaluator and the permissions work end to end. Not a
  search.
- `wide`: the first real run after a smoke run. Six groups of one seat with one blind stage, so
  the lines are independent and nothing is exchanged between seats; then the same mechanical
  verification, one skeptic lens on the best three finalists, the same gate and the same
  certificate. It is the cheapest configuration that still ends in a certificate, and it has one
  round, so it makes at most one release attempt.
- `standard`, `deep`: several rounds, with an exchange stage inside each group. Exchange between
  seats has to earn its cost. The ladder says whether the whole run beat independent agents, not
  which part of it did (see "Token accounting" and the section after it).

Every number is an argument you can override (`groups`, `seats`, `rounds`, `stages`, `scouts`,
`skeptics`, `finalists`, `attack`, `experiments`, `redteam`, `patience`). `experiments` is the
number of dev-split experiments each seat aims for per stage and is the main dial on the cost of
one session. `attack` is the number of finalists per round sent to the skeptics, best first by
the host's rank (0 means every group's top `finalists`); the gate takes only reviewed finalists,
so it also bounds what can be released. The script caps groups at 8, seats per group at 6 and
stages at 4; a missing or misspelt `scale` runs `standard`. The runtime runs at most 16 agents at
a time (fewer on a machine with few CPUs) and at most 1,000 per workflow run.

Rules of thumb:

- Start every new problem with `smoke`, then `wide`.
- More rounds are only useful while release attempts remain. A statistical-regime contract with
  three confirmation slices supports three release attempts, whatever `rounds` says, and a
  candidate that was tested and not released is not offered again.
- The presets use one seat per group (`wide`), two (`smoke`, `standard`) or three (`deep`); no
  sizes have been compared with each other on this kit. Add groups (different lines) before
  seats, and check afterwards that the lines were different ("How different the lines were").
  One study with a weaker model in twelve-hour sessions found a team's advantage growing up to
  ten members, and found a pair no better than two separate attempts on the one task where it
  separated the two (Wang et al., see `principles.md`).
- Before a `standard` or `deep` run, find out whether separate attempts differ on the problem at
  all (the pool check, "Is there anything for more agents to find?" below). Where the contract's
  own test cannot tell them apart, selection among them has nothing to work with.
- `scale: "wide"` with `rounds` above 1 keeps the lines independent inside a round and lets each
  restart from the incumbent in the next, with no exchange stage. Each round spends a
  confirmation slice, seats still read earlier rounds' posts and the digest, and it has not been
  run live.
- A stronger model for skeptics, consolidator and director than for explorers is a sound way to
  cut cost: `models: {explorer: "sonnet"}`. A weaker reviewer than the workers is not.

## Permissions

The swarm's agents run `uv run ...` many times (the host command, and their own experiment
scripts) and write files in the run directory. In a session that asks before each of those, a
background workflow stalls waiting for approval.

Every command an agent sends to the host starts the same way:

    uv run "<kit>/scripts/swarm.py" --run "<run>" --key <key> <command> ...

(`init`, `init-many` and `selftest` follow the script path directly, a run without seat keys
has no `--key`, and an exploring seat's prefix continues with `--stage <stage id>`.) The rules
below match on that beginning, so they cover the keyed command lines as they are; do not put a
key or a run directory into a rule.

Options, least to most permissive:

1. Allow only the host command, and approve the agents' own experiment scripts as they come up
   (workable for a smoke run you are watching). In the project's `.claude/settings.local.json`:

   ```json
   {"permissions": {"allow": [
     "Bash(uv run \"<kit>/scripts/swarm.py\" *)",
     "PowerShell(uv run \"<kit>/scripts/swarm.py\" *)"
   ]}}
   ```

2. Allow `uv run` in general. This lets an agent run any Python script it writes without asking,
   which is what exploring needs, and it is a real grant of trust:

   ```json
   {"permissions": {"allow": ["Bash(uv run *)", "PowerShell(uv run *)"]}}
   ```

3. Run the session in a permission mode that accepts edits and commands for the duration of the
   run.

Notes: write `<kit>` with forward slashes and no trailing slash, which is how the workflow
scripts write it in every agent's command prefix. On Windows add the `PowerShell(...)` twin of
every `Bash(...)` rule, since agents use either shell. A rule matches the start of the command:
agents are told to use their command prefix verbatim, and a command that is prefixed with an
environment-variable assignment or chained with `&&` no longer starts that way. Deny rules always
win. Scouts with a web share use the web search and fetch tools; if your session asks before
those, allow them too, or launch with `web: false`, which leaves only the scout that works on the
dev data. Allowing the host command
is not a way of limiting what an agent can reach: host commands are refused without the host key,
but the files of the run, held-out data included, are on disk. Consider running long swarms in a
container, a VM or a dedicated user account: agents execute code they wrote, on your machine,
with your permissions.

## Identities: seats, seat keys, the host key

A *seat* is one agent's identity in a run (`A.1`, `scout.1`, `director`,
`skeptic.leakage.M000012`). The *host* is the part of the kit that scores held-out data, runs the
gate, opens the vault and writes the certificate. The host commands are `verify`, `diversity`,
`gate`, `lead save`, `vault`, `certify`, `ladder`, `probe`, `key`, `token` and `round save`.

- `init` creates a run with seat keys unless you pass `--no-seat-keys`. Such a run holds one
  secret, `<run>/.host/seat_secret`. A seat's key is an HMAC-SHA256 of its seat id under that
  secret, cut to 24 hexadecimal characters; the **host key** is the key of the seat id `host`.
  Knowing one key does not let you compute another.
- A key travels as `--key`, before or after the subcommand. With seat keys on, the host refuses
  `eval`, `seat`, `bb post`, `bb read`, `bb search`, `bb thread`, `bb find` and `ledger evals`
  unless the command names a seat (`--seat`, or the message's `author`) and the key belongs to
  that seat, and refuses a host command unless it comes with the host key (or the host token as
  `--token`). Every board lookup is therefore made as somebody; the host key may run `bb
  search`, `bb thread` and `bb find` without a seat. `bb dump` is for coordination roles and the
  host. `state`, `report` and `ledger sealed` need no key.
- **Stage keys.** A key can be bound to one stage: the HMAC of `<seat id>@<stage id>`. The host
  accepts a stage key only together with the stage it was issued for, passed as `--stage` (a
  global option, like `--key`). A stage-free key is accepted with any `--stage`, and the stage
  is then taken on the caller's word. The blind first stage of a round (`r<round>e1`) and the
  per-stage count of selection looks depend on the stage, so exploring seats get stage keys and
  cannot declare themselves into another stage.
- **Roles.** The role of an id is its first dot-separated part, matched exactly
  (`skeptic.leakage.M000012` is a skeptic; `directorX` is not the director). The CLI, the
  blackboard, the gate and the certificate read roles this way.
- `init` prints `host_key` and `seat_secret` once and does not print the host token. No command
  prints them again. `state` shows `seat_key_fingerprint`, a check value of the secret that
  reveals no key. `key --seat director,replicator` (a host command) returns stage-free seat
  keys and `key --seat A.1,A.2 --stage r1e1` stage keys, for steering by hand.
- In the loop, the preflight agent reads `.host/seat_secret` and reports it to the script, which
  checks it against the fingerprint (a mismatch stops the run at preflight), derives every key
  and writes each into that agent's command prefix: a host operator gets the host key, every
  exploring seat a stage key (its prefix ends `--key <key> --stage r<round>e<stage>`), and
  reviewers, the director, the consolidator, scouts, the scribe and the replicator stage-free
  keys. Each reviewer has its own seat (`skeptic.<lens>.<message id>`,
  `skeptic.source-check.r<round>`, `skeptic.redteam.<lens>`). In a run with seat keys no prompt
  contains the host token, and the workflow's result contains no key.
- **The session that owns the run.** The session a person talks to launched the run and may be
  asked for a host command after the workflow has returned (grading the ladder, `certify
  --allow-unreviewed`). It never held the host key: the preflight agent saw the secret once. For
  such a command it reads the one line in `<run>/.host/token` and passes it as `--token`. That
  file is the only thing under `.host` it reads, and the token never goes to a subagent. The
  audit log records the command with `auth: token`. Used this way the token does not make the
  certificate's access check warn; an issue through `swarm token` in a keyed run does.
- **A run without seat keys** (`init --no-seat-keys`, or `seat_keys: false` to the loop) has no
  identity checks: seat ids are taken on trust, and `token --seat <who>` hands the host token to
  anyone who can run it. It is for work by hand and for tests. The ladder's independent arm also
  uses such runs (`init-many`), one agent per run, where there is nobody to be mistaken for.
  Do not run a swarm in one.

What this is and is not. Keys make identities mean something for commands that go through the
host: a seat cannot spend another seat's selection looks, sign a verdict in a reviewer's name,
read ahead of its blind stage or run a host command. They are not a sandbox. The secret, the host token and the held-out scores
are files under `<run>/.host`, readable by any process running with your permissions; role cards
forbid reading them, and nothing in the kit prevents it.

The audit log (`swarm --run <run> ledger sealed`) records what goes through the host: every host
command, granted or refused, with how it was authenticated; every request to evaluate a held-out
split, granted or refused; each issue of the host token; and rejected attempts to cite the host's
files as evidence. A refused evaluation or citation is recorded with the seat that asked; a
refused host command with the seat whose key came with it, when the run has seen that seat
(it has an evaluation or a message), and otherwise with `seat: "?"`. The log
does not record a seat command refused for a wrong seat key, and it cannot see a process that
reads the files directly. The certificate's "held-out data access" check reads this log: `fail`
if a held-out evaluation was granted to a non-host seat or the vault was evaluated outside
certification and the ladder, `warn` if there were refused attempts or if the host token was
issued through `swarm token` in a run with seat keys, otherwise `pass`. A `pass` means the log is
clean, not that nothing read the files.

The same holds for a problem's answer. The role cards tell every agent to read, of the kit, its
`roles/` folder and the files its brief names, and of the problem only the files under
`<run>/context/` and the public data directory; nothing enforces that either. For a shipped
example it matters: its public data sits inside the kit's `examples/` folder, beside the
example's answer key, generator and test candidates. For a strict test on a shipped example,
launch with `kit` set to a copy of the plugin without `examples/` and `tests/`, and with the
contract in a copy of the `problem/` folder alone. `live_runs/coinvest-three-arm-test` was run
that way.

## Token accounting

Two counts exist, and they are not the same thing.

- `output_tokens` in the loop's result (`total`, `by_kind`, `exploration_share`) is read from the
  session's token meter between phases. That meter is shared by the main session and every
  workflow in the turn, so anything else that ran at the same time is included. Treat the split
  by kind of work as indicative.
- `subagent_tokens` in the workflow's completion notification counts the workflow's own agents
  and nothing else. The solve skill stores it under `usage` in
  `<run>/reports/workflow_result.json` (with `agent_count` and `duration_ms`), and the report
  prints it. This is the swarm's cost.

The ladder's budget is the swarm's cost divided by the mean cost of one independent agent, and it
is set in two steps. Inside `swarm-ladder` both arms are costed from the token meter
(`swarm_tokens` as passed in, and the meter's change while the independent agents ran); if
either is missing the budgets are assumed equal and the result says so. Afterwards the solve
session grades once more with `swarm ladder --swarm-cost ... --independent-cost ...` from the two
completion records, and reports that grading. The ladder's completion record also counts its two
host sessions (preflight and grading), so it overstates the independent arm a little and the
budget comes out slightly small. `budget.basis` in the ladder's output states whether costs were
measured or assumed. A pool smaller than the budget is graded at the pool size, which is a more
lenient test: level 0 there is conclusive, a higher level is provisional.

Measured once: the smoke run above cost 1,642,869 tokens; eight independent agents cost 594,601
tokens, about 74,000 each; the swarm's budget was therefore about 22 independent agents, and the
ladder placed it at level 0.

If a token target was set for the turn, the loop does not start a round with fewer than 150,000
tokens left and a group skips its remaining stages below 75,000; `stop_reason` and `warnings` in
the result say when that happened.

## Is there anything for more agents to find?

Keeping the best of several attempts and restarting from the leader both feed on one thing:
separate attempts ending in different places (Cai et al., see `principles.md`). The kit asks
that question in two places, with one measure.

**The measure.** Agents whose candidates score the same on every unit, to rounding, count once.
Every pair of the distinct candidates goes through the contract's own paired test, the one that
decides releases, on data none of the agents chose their finalist on. Each p-value is made
two-sided and multiplied by the number of pairs, and the smallest of those corrected p-values
gives a verdict:

| `verdict` | what was found | what it means |
|---|---|---|
| `apart` | the smallest corrected p-value is at most 0.05, for a gain the contract would release (above `gate.min_effect`) | separate attempts differ by more than noise: selection among them has something to work with |
| `level` | it is above 0.5: the most distinct pair is no more distinct than the most distinct pair of equally good agents usually is | selection among attempts like these has nothing to work with. It is not proof that they are equal: with P pairs, a gap under about `z_needed` standard errors (3.0 for 21 pairs) is not told apart |
| `unclear` | in between, or a pair could not be tested | the split cannot say. A longer slice could; more agents alone would not |

With an exact score there is no noise: the agents are `apart` when two of their scores differ by
more than `gate.exact_tolerance`, and `level` otherwise. The 0.5 is a convention, not a test.
Equally good agents are called `apart` about one time in twenty and `level` more often than not,
whatever the size of the pool, provided the contract's test holds its level on the data. That
was measured at 0.04 to 0.06 under the default `gate.se: ewc` with lag-1 autocorrelation up to
0.6, under `iid` on independent units and under the bootstrap. Where the test itself runs above
its level, testing every pair makes it worse: up to 0.52 under `hac` and 0.78 under `iid` on
dependent units. This `level` is not the "alike" of the next section, which compares how
candidates move unit by unit on the dev split: candidates can be 0.99 alike there and `apart`
here.

**In a ladder.** The result's `spread` holds the verdict for the independent agents that brought
a finalist, on the comparison split, and the reading uses it. A level 0 against agents that
were `apart` means that there was something to gain and the swarm did not gain it. A level 0
against agents that were `level` or `unclear` is weak evidence about swarms. A level above 0
does not show that exchange produced the gain: agents that only restart from the best state so
far beat independent attempts too.

**Before a larger run: the pool check.** Launch `swarm-research:swarm-ladder` with a contract in
place of a swarm run:
`args: { kit, contract: "<problem>/contract.json", independent_run: "<new directory>", agents: <n> }`
(8 agents unless you say otherwise; `experiments`, `models` and `efforts` as for the ladder).
Each agent works alone in a run directory of its own, from the same brief, and brings one
finalist. The host then runs `swarm ladder --pool-only --independent <directory>` under the
token of the pool's first run, and the result is written to `<directory>/pool.json`. What the
command does and does not do:

- **It compares only agents that brought a finalist.** An agent that produced nothing did not
  end anywhere, and the baseline is not scored in its place. With fewer than two finalists
  nothing is scored.
- **Statistical regime: one look at the last confirmation slice.** Each finalist is scored once
  there, because on the selection split every finalist is the best of its agent's looks, which
  overstates how far apart they are. The scoring happens in a run the command creates for
  itself under `<directory>/.pool/scoring` and marks as one that can never be certified, so no
  agent's run is touched and no slice is left looking fresh after it has been looked at.
- **What it writes where agents could read it has no scores.** `pool.json` and the printed
  result carry the verdict and the counts (agents, distinct candidates, pairs, pairs told
  apart). The scores, gaps and p-values are statistics of a slice that no gate has spent; they
  stay under the scoring run's `.host`.
- **What it refuses.** A contract with one slice for every gate to test on (a single
  confirmation slice, or `gate.reuse: alpha_spending`): that slice is the gate's, so give the
  contract one slice more than the gates you plan. And a directory that holds any run that
  `init-many` did not make, or one with seat keys, a gate or a closed round on record: a run
  that a swarm works in keeps its slices for its gate.
- **What it cannot know.** The runs of a pool have no seat keys, so an agent that broke its
  role card could have evaluated held-out data there, as it could with `probe`. The command
  counts the runs whose audit log shows such a look and says so in its reading.
- **Exact regime.** Nothing is scored: the agents' own results are compared as they stand.

What to keep in mind when you read a verdict:

- It costs `agents` explorer sessions and two host sessions. Measured once, as the independent
  arm of the ladder above: eight agents on the toy problem cost 594,601 tokens, a little over a
  third of the smoke run they were compared with.
- The slice it looks at is the last one a release gate would take, so it is the least likely to
  be needed, but it is the same data: a swarm run that reaches its last release attempt on that
  problem is then tested on a slice that the decision to run it was partly based on.
- A verdict is one pool on one slice. On copies of the recorded toy runs, the ladder found the
  eight independent agents `unclear` on the vault (no pair of their seven distinct candidates
  after the correction; the best and the worst 0.0128 apart with a standard error of 0.0055),
  and the pool check found the same eight `apart` on the last confirmation slice (12 of 21
  pairs). Both outputs are in `live_runs/toy-ladder-independent-agents/regrade/`.
- The agents of a pool share one brief. The check does not say what agents with different
  starting points, or agents that exchange findings, would reach, and it says nothing about
  what a swarm would find. It says whether the contract's test can see a difference between
  separate attempts for selection to work with.
- The pool can serve later as the independent arm of a ladder: grade the certified swarm run
  against the same directory with `swarm ladder --independent <directory>` and both costs. A
  pool that exists before the swarm runs sits on disk where the swarm's agents could read it,
  and the ladder cannot detect that. For a strict comparison run a fresh pool afterwards.
- Under a test that resamples (`gate.se: bootstrap`, or a median or RMSE objective) every pair
  costs a resampling run, so a pool of several dozen agents takes minutes to compare.
- The command has been run on copies of recorded runs, against stub agents, and once on a live
  pool: twelve agents on the coinvest-screen example, which it called `level`
  (`live_runs/coinvest-three-arm-test`; those agents were given three different briefs, so that
  is a use the check was not written for). The workflow that launches the agents for it has not
  been run live.

## How different the lines were

A round keeps the best of its lines, so it gains nothing from lines that turn out to be the same
line. Whether they did is measured, not assumed from the charters:

    uv run "<kit>/scripts/swarm.py" --run "<run>" diversity --round 1 --token <host token>

**What is compared.** For each exploring seat, the candidate it put forward: the one it last
brought to the selection split, or its best valid candidate on the dev split if it brought none
(a finalist that scores below the incumbent on dev is taken for a control and passed over). Only
the candidate's identity comes from the selection split; every number is computed from its
per-unit scores on the dev split, which every seat can see. There are two views of a round: the
**first drafts** (the blind stage, in which the host withholds the other seats' messages of the
round) and the **end of the round** (everything a seat did in it).

**How.** The incumbent's per-unit scores are regressed out of each candidate's, and what is left
is correlated between seats. Regressing out, and not subtracting, matters: when the incumbent is
weak, every repair of it gains on the same units, and plain differences against the incumbent
make unrelated candidates look alike. Seats joined by pairs that are 0.8 or more alike are
counted as one line. `distinct_lines` is how many different things the round had to choose
from; `closest_lines_alike` says how far apart the nearest two lines are, so that the count does
not hide a 0.79; and each line carries its least alike pair, because a chain of pairs can join
seats that are not alike (a line whose least alike pair is below 0.5 is reported as a chain, not
as one idea). `--pairs` lists every pair, `--threshold` moves the 0.8.

**In the loop.** The host's verify step runs it with `--save` after each round's verification.
The next round's director is given the one-line summary and told that seats measured as one line
were working variants of one thing; the loop's result carries it as `rounds[i].lines`; a warning
is raised when three or more seats' first drafts were all one line; and the report has a table
for every round in which nobody is drafting any more. `--save` needs `--round` and writes
`<run>/context/diversity-r<N>.json` once: not while a wing session is still working on the round
(the output then says `not_saved`), and not over an earlier measurement that differs unless
`--replace` is given. Without `--round` the command measures the latest closed round.

**What it showed on the recorded runs.** Round 1 of the smoke run on the trading example: one
scout had ranked a feature first on the dev split, the director wrote it into all four briefs
(the reference of one seat, the fixed base of another, the frozen forecast of the other two),
every first draft was built on it, and the four candidates were 0.79 to 0.96 alike: one line. It
was the feature planted to work in the development period only, and the round released nothing.
Round 2, after the gate's refusal and the director's redirect: three distinct lines among the
first drafts, the closest two 0.73 alike, and the round released a candidate from one of them.
The toy run: two lines among the first drafts and one at the end of the round, after the
exchange. The rules for the director that follow from the first of them are on its role card
under "Different starts". A fresh smoke run of round 1 with those rules in place: the director
gave the feature to one group and named it in the other's `does_without`; three distinct lines
among the first drafts (-0.02 to 0.90 alike, mean 0.18) and three at the end of the round (0.04
to 0.83, mean 0.26); the gate released the finalist of the group that did without the feature on
the first fresh slice. These rounds are not evidence that more different lines find more in
general: the example was built with a trap that rewards a second line.

**Limits.** It describes behaviour on the open dev split and says nothing about which line is
right; two candidates can be alike there and differ on fresh data. 0.8 is a convention, not a
test. Candidates that gain mostly from the same change, for example trading more slowly than the
incumbent, are alike by this measure whatever signal they use. It needs per-unit scores: with an
evaluator that returns one headline number the command says "not measured" (the exact-regime
example is such a case). It is a host command, because during a blind stage it would tell a seat
about its peers. And it cannot tell whether a group kept to what its charter said it does
without: that is an instruction to the seats, and the measurement shows only how alike the lines
turned out.

## What became of a round's lead

Different starts give an unconfirmed lead to at most half of the groups. That costs effort when
the lead is real and saves a round when it is not, so whether the rule pays depends on how often
such leads survive held-out data. One run cannot say. The host keeps one record per round, and a
second command adds the records of many runs up:

    uv run "<kit>/scripts/swarm.py" --run "<run>" lead save --round 1 --file labels.json --token <host token>
    uv run "<kit>/scripts/swarm.py" lead tally --dir <a directory that holds runs>

**What is recorded.** The labels say which groups held the lead and which did without it:

    {"groups": [{"group": "A", "does_without": false}, {"group": "B", "does_without": true}]}

Everything else comes from the ledger. The *lead's line* is the first drafts of the groups that
held the lead; a candidate is on it when it is 0.8 or more alike one of them, by the measure of
the section above. A candidate *counts for the lead* when it is on the line and a seat of a group
that held the lead brought it to the selection split in that round. The outcome is one of four:

| outcome | meaning |
|---|---|
| `survived` | a challenger that counts for the lead passed the gate |
| `failed_gate` | the gate tested such a challenger on fresh data and found no gain |
| `failed_selection` | candidates that count for the lead were brought to the selection split and none beat the incumbent there by one paired standard error |
| `unresolved` | held-out data did not settle it, or the records cannot tell the lead apart; `detail` says which |

A round is `unresolved` when nothing on the line was brought to the selection split, when
something on it passed there and the gate did not test it, and when the challenger was turned
away for its health. It is also `unresolved` when a candidate like the lead's line came from a
group that did without the lead, or from a group the labels do not name: the line then does not
isolate the lead. And a round is not called a failure while a candidate of a group the labels do
not name is still standing (released, or past the selection split and not turned down by the
gate), because such a group may hold the lead on an angle of its own. This is what a wing
session does to a record: a wing's groups are not in the lead session's labels.

A line that passed the selection split and was not taken to the gate is settled later if the
gate of a later round tests that same candidate. The tally and the report count that test and
name the round; the earlier round's file is not rewritten.

**In the loop.** In the statistical regime, after the gate of a round in which at least one
charter named something to do without, a host step writes the labels and runs `lead save`. The
step is handed group ids and true or false, none of the director's wording. The record goes to
`<run>/context/lead-r<N>.json`, once (`--replace` overwrites a different one), and not while a
wing session is still working on the round. The loop's result carries its summary as
`rounds[i].lead`, and the report has a table. A round in which no charter named anything has no
lead under the rule and gets no record. To record a finished run by hand, write the labels
yourself: `does_without` may also be the charter's own text, and when every group held the lead,
name it in a `"lead"` field beside `"groups"`.

**The tally.** `lead tally` needs no key: it reads the records, which every seat can read too. A
run is a directory that holds `run.json`. The command looks for runs in the directory given and
up to three levels below it, and counts a copy of a run once. It prints the count of each
outcome, the reasons behind the unresolved rounds, the share of settled rounds in which the lead
survived with a 90% interval, and one row per round. It calls a rate only from ten settled rounds
that come from at least five runs, and says so otherwise.

**Limits.** "On the lead's line" is behaviour on the dev split, not a reading of the code: a seat
that kept the lead and changed everything else can fall off the line. A lead that failed one test
is not thereby false, because one confirmation slice misses real gains too; the tally counts how
often leads survive, which is what the rule's cost depends on. A line that passed the selection
split and that no gate ever tested stays unresolved, while one that failed there is counted at
once, which leans the count against leads; the tally says how many such rounds there are. The
unit is a round: rounds of one run, and runs of one problem, are not independent, and the
interval is computed as if they were. Nothing in a record comes from held-out scores: the
selection split contributes the one bit each seat was already told, and the gate its public
outcome.

## Starting the workflows

The solve skill launches the loop by name (`swarm-research:swarm-loop`). If the plugin's
workflows are not registered in the session, it falls back to `scriptPath`, and if the session
refuses script paths outside its own workflow store, to reading the file and passing its text as
the `script` argument. All three run the same script.

After editing a workflow script or a role card, run `/reload-plugins` (and
`uv run scripts/build_agents.py` if you changed a role card, to regenerate the subagent
definitions). `uv run tests/check_workflows.py` parses both workflow scripts, dry-runs them
against stub agents without spending a token, and compares the keys the scripts derive with the
host's; run it after any edit to a workflow.

## More than one session on one run

A run can be worked by several Claude Code windows at once. One leads: it runs the loop and owns
verification, the digest, the gate and the vault. The others join as wings (`wing: 2` to `9`):
each waits for the lead director's charters, adds its own groups (`A2`, `B2`, ... under
`director.w2`) to the open round, explores and reports done. All of them write to the same
blackboard and ledger, which are safe for many processes. The coordination is a few small files
under `<run>/state/wings/` behind the host command `swarm wing` (`next`, `join`, `done` for a
wing; `wait`, `close`, `finish` for the lead; `status`). A round is open for wings from the
moment the lead director's charters are posted until the lead closes it, just before it
verifies. A lead with no wings asks once and gets its answer at once. A wing that dies leaves
its round marked running; the lead waits for a bounded time (`wing_wait`, default 45 minutes),
closes the round and reports which wings had not finished. Wings need the seat secret like the
lead, so they are sessions of the run's owner on the same machine, not a way to let someone
else in.

## Resuming and continuing

- A run folder can be moved or copied. It carries its own frozen copy of the evaluator and uses
  that copy wherever the folder sits; the copy's recorded hash is what is checked. The data is
  not in the run: it stays in the problem folder the run was created from. If that folder moves,
  an evaluation stops with a message naming the path, while the commands that only read the run
  (`state`, `report`, the blackboard, `credit`) keep working.
- A run directory is the whole state of a run. To continue a run for more rounds, launch
  `swarm-loop` again with the same `run` and no `contract`. It starts at the round after the last
  completed one, with the last digest as shared context. A launch that continues a run leaves the
  vault sealed unless it is given `certify: true`: opening the vault cannot be undone and closes
  the run to further rounds, so it is never a side effect of asking for more rounds.
- If a workflow is interrupted mid-round, the evidence already posted stays on the blackboard.
  Relaunching repeats the interrupted round's exploration with that evidence visible. If the gate
  for that round had not run, no slice was spent; if it had, the round is complete and the
  relaunch starts the next one. A round is decided once: asking the gate again for a decided
  round returns the recorded decision and runs nothing. Selection looks already used in the
  interrupted round still count, because the budget is kept per seat between two round closes.
- `swarm --run <run> state --rounds` shows where a run stands: champion, release attempts left
  (`splits.confirm_left`), whether the vault is open, `closed`, `acceptance_run`, counts.
- To run only the certification phase (a run stopped with `certify: false`, or one whose
  certification did not complete), launch `swarm-loop` with the same `run`, `rounds: 0` and
  `certify: true`.

## Closed runs and acceptance runs

**Closed.** A statistical-regime run is closed once its vault has been opened; `state` shows
`closed: true`. The vault gives one unbiased estimate, and it was spent on the champion it was
opened for. From then on the gate refuses every request, `swarm-loop` returns `ok: false` at
preflight when asked for rounds, and `certify`, if run again, returns the stored vault result
without a second look. The report and the certificate stay valid for that champion, and the
ladder can still be graded. To continue the search, start a new run; a new vault needs data the
closed run never scored.

A run certified as `no_improvement` is not closed: when the baseline is still the incumbent,
`certify` leaves the vault sealed, and more rounds are possible while release attempts remain.

**Before the vault opens.** `certify` refuses to open the vault when the champion (not the
baseline) lacks either of two things on its result messages: a replication verdict by the
`replicator` seat that cites the replicator's own evaluation, on an open split, of a rebuilt
candidate (not the champion's own snapshot), or a standing reviewer verdict of `verified` or
`refuted` (an `inconclusive` one is not a review). It checks this before it runs anything, and
the error names what is missing. In the loop this happens when the scribe, the replicator or
the red team did not deliver; repeat the certification phase (`rounds: 0`). For a replication
that is on record the host compares the rebuilt candidate's per-unit scores with the champion's:
below a correlation of 0.995 the certificate's replication check fails and the tier is
`supported` at best. `certify --allow-unreviewed` opens the
vault anyway, and the tier is then `supported` at best. That decision belongs to the person who
started the run; host operators are told not to take it, and the solve skill does not. An
exact-regime run has no vault: there `certify` does not stop for a missing verdict, the tier is
then `supported`, and the run is never closed.

**Acceptance run.** `swarm probe --candidate <path> --split <split>` (a host command) scores a
candidate on any split, held-out ones included, and returns the exact score under `host_view`. It
exists for testing an evaluator while framing a problem. A probe that scored a held-out split
(selection, confirm, vault or placebo) marks the run (`acceptance_run: true` in `state`), and
`certify` refuses such a run from then on, because its held-out data has been looked at outside
the gate. A probe of the dev split, or one that fails before anything is scored, leaves the run
as it was. Probe in a scratch run and create a fresh run for the search.

## Unattended runs

    claude -p "/swarm-research:solve <problem folder> wide" --output-format json

Requirements that are easy to miss: the slash command must be the first thing in the prompt; the
permission rules above must be in place (a headless run denies what an interactive one would ask
about); `Workflow` must be allowed; and the default ceiling on how long a headless run waits for
background work is ten minutes, far too short for a swarm, so set
`CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0`. Bare mode cannot run workflows. Set a spending limit
with `--max-budget-usd`.

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `init` fails with "invalid problem contract" | The `problems` list says exactly what is missing. A statistical contract needs `selection`, at least one `confirm` slice and a `vault`. |
| `init` fails on the baseline | The baseline is invalid on the dev split, or the evaluator gave two different scores for it: read the error. Fix the evaluator or the baseline, or declare the evaluator non-deterministic as the message says; a swarm cannot start without an incumbent. |
| `init` fails with "a run already exists" or "is not empty and holds no run" | `init` needs a new or empty run directory, never the problem folder. Inspect an existing run with `state`, or choose another directory. |
| a command is refused as "a host command" | It needs the host key of the run as `--key` (or the host token as `--token`). The refused attempt is in the audit log and makes the certificate's access check `warn`. An exploring agent that runs into this is ignoring its role card. |
| "this run requires a seat key" | The command named a seat without that seat's key, or with a stage key and not the stage it was issued for (the message then says so). Agents must use their command prefix verbatim and add no `--stage` of their own; by hand, mint the key with `key --seat <seat>` (add `--stage <stage id>` for an exploring seat). |
| "`bb search` needs --seat" (also `bb thread`, `bb find`) | In a run with seat keys every board lookup is made as a seat: add `--seat <your seat id>`; the key in the prefix must be that seat's. |
| the loop stops at preflight: "the seat secret ... does not match the run" | The preflight agent copied `.host/seat_secret` wrongly. Nothing was started; launch again. |
| the loop stops at preflight: "this run is closed" | The vault has been opened. See "Closed runs and acceptance runs". |
| every round is `flat` | Either the selection split is being overfitted (ask for simpler candidates, larger effects), or the confirmation slices are too small to detect the gains on offer. Each gate reports `mde80`, the gain it could have detected; compare it with the gains being claimed. With `gate.se: ewc` or `bootstrap` a slice that is short for the persistence of its per-unit differences is tested with a much wider standard error, or not at all; `references/contract.md`, "How often the gate releases by chance", says when. |
| every round is `no_challenger` | No finalist qualified. `selection.passed_over` in the gate's output gives the reason for each: the host has not re-executed it (`verify` did not run for the round; a reviewer's verdict does not replace it), it is not verified (the host's re-execution or a reviewer refuted it), its selection score does not beat the incumbent's, it or a candidate that behaves like it already had its confirmation attempt, or no reviewer examined it (a skeptic failed, or `attack` left it out). Look also at the refutations and dead ends in the digest; the lines may be exhausted, or a health gate may be rejecting everything (a candidate that was scored on other units than the baseline fails the rule `units_scored` and is not listed at all). |
| "selection budget for this stage is spent" / "for this round is spent" | Working as intended. Seats iterate on the dev split and bring finalists only; the budget is counted per stage and per seat between two round closes. |
| "message rejected by the blackboard host" | The `problems` list says why: a missing reference, an unbacked claim, a quote that is not verbatim, an evaluation that belongs to another seat. Nothing was written; fix and repost. |
| "the frozen evaluator has been modified" | Something changed a file under `<run>/evaluator`. Scores are no longer comparable. Restore it from the problem folder or start a new run. |
| "the frozen contract of this run was modified" | `<run>/contract.json` no longer matches the hash the host kept. Every command that reads the contract fails until it is restored (only `key`, `token`, `seat`, `credit`, `round list`, `stats` and `selftest` still answer). |
| `certify` refuses: "has not been through certification review" | The champion has no replication verdict that cites the replicator's own evaluation of a rebuilt candidate, or no reviewer verdict of `verified` or `refuted`; the error says which, and nothing was run. See "Before the vault opens". |
| `certify` refuses: "used for acceptance probes" | A held-out split of the run was scored with `probe`. See "Acceptance run". |
| denied attempts in the certificate | A request for a held-out evaluation, a host command without the host key, or an attempt to cite the host's files was refused and logged; `ledger sealed` shows when and which seat (for a refused host command: the seat whose key came with it, if the run has seen that seat, else `?`). Repeated attempts mean a role card is being ignored. |
| the certificate says `supported`, not `certified` | A secondary check is missing or adverse; `reasons` lists which. Most often there was no clean-room replication or the rebuilt candidate did not behave like the champion (per-unit correlation below 0.995), a reviewer's evidenced refutation stands (one is enough; verdicts are not tallied), the champion's result has no standing host verdict ("mechanical verification: not run"), or the vault was opened with `--allow-unreviewed`. |
| the ladder workflow says "certify the swarm run first" | In the statistical regime the ladder scores on the vault, so the champion's own look must come first. A run that released nothing is not asked for this: the ladder returns level 0 for it without running an independent arm, and its vault stays sealed. |
| a native package fails to load on Windows | Application-control policies sometimes block a wheel's DLL. Use an alternative (for example Clarabel instead of SCS) and keep the kit itself to numpy and scipy. |

## Hygiene

- One run directory per run. Never point two workflows at the same run at once.
- Do not edit anything under a run directory by hand. The contract's hash is re-checked by every
  command that reads the contract, and `certify` checks the evaluator, the data, the champion's snapshot and that the
  public gate records match the host's own copies.
- Keep `swarm_runs/` out of version control, or commit runs you want to keep as records.
- At a model upgrade, re-run the ladder on a problem you care about. Coordination machinery that
  earned its cost with one model can be dead weight with the next.
