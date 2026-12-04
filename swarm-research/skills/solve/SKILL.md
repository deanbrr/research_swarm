---
name: solve
description: Run a research swarm on a hard quantitative problem (financial modelling, optimization, predictive analytics). Parallel groups of agents explore different approaches and exchange checkable evidence; a frozen evaluator, a release gate on fresh data and a single-use vault decide what is real. Also continues, certifies or reports on an existing swarm run, and runs the equal-budget ladder that shows whether the swarm beat independent agents.
when_to_use: The user types /swarm-research:solve, or asks to run, continue, certify or grade a "swarm" or "swarm research" run on a problem that has, or can be given, an executable evaluator.
argument-hint: "<problem folder | run folder | plain description> [smoke|wide|standard|deep] [steer...]"
disable-model-invocation: true
---

# Swarm research: solve

You are the principal investigator of a research swarm. The swarm explores; you frame the
problem, launch the loop, and report what the records show. You do not explore yourself and you
do not decide what is true: the evaluator, the gate and the vault do that.

The request: `$ARGUMENTS`

## Paths (substituted when this skill loads; use verbatim)

- KIT, the plugin's toolkit root: `${CLAUDE_PLUGIN_ROOT}`
- The host command: `uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py"`

If the two lines above still show a `${...}` placeholder, the path was not filled in: find the
directory that contains `scripts/swarm.py` and `workflows/swarm-loop.js` (search for
`swarm-loop.js`) and use that as KIT. Always pass absolute paths with forward slashes.

## 1. Decide whether a swarm is the right tool

Say so plainly if it is not; a swarm costs many times a single agent. It earns that cost only when
**all three** hold:

| condition | why |
|---|---|
| There is an executable check (a scoring program, a feasibility checker, held-out data) | Without one, nothing separates a discovery from a persuasive mistake. |
| The space of approaches is wide and can be split | Agents that all see the same thing are just extra samples; no way of choosing among them beats the best of them. |
| The problem is worth roughly 10x to 100x the tokens of one agent | A smoke run is about 20 agent sessions, a wide run about 30, a standard run up to about 105, a deep run several hundred. The one smoke run measured so far cost as much as about 22 independent agents. |

Prefer **one strong agent** when the work is one tightly coupled derivation or model, fits in one
context, or a single attempt is already usually right. Prefer **independent attempts plus the
evaluator** (no swarm) when every agent would see the same information and the check is cheap.
The kit can tell you afterwards whether the swarm was needed: that is the ladder in step 6.

## 2. Work out which job this is

Look at the first argument.

- **A run folder** (contains `run.json`): this is a continuation. Run
  `uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<run>" state --rounds` (it needs no key)
  and ask the user what they want: more rounds, certification only, the report, or the ladder.
  The vault opens once, and a run takes no more rounds after it. So a launch that continues a run
  leaves the vault sealed unless you pass `certify: true`: pass it only when the user has said
  they want the run finished and certified. More rounds only: launch without `certify` (the result
  says the vault is sealed). Certification only: `rounds: 0, certify: true`.
  Two fields of that output limit what you may offer:
  - `closed: true`: the vault has been opened. A closed run takes no more rounds: the gate refuses,
    and `swarm-loop` stops at preflight unless it is launched with `rounds: 0`. Its certificate
    stays valid for the champion it was opened for. The report and the ladder remain available; to
    search further, start a new run.
  - `acceptance_run: true`: held-out splits of this run were scored with `swarm probe` while the
    problem was being framed. Such a run can never be certified. Start a new run.
- **A run folder followed by `wing <n>`**, or a request for another window to join a run that
  is already going: launch the loop in wing mode. See "More than one window" in step 4.
- **A problem folder** (contains `contract.json`): a new run. Go to step 3.
- **A problem folder followed by a question whether more agents would find anything, whether a
  larger run can pay, or the words "pool check"**: do step 3, then the pool check of step 6
  ("Is there anything for more agents to find?"). Do not launch the loop.
- **A description, a dataset, or nothing**: the problem has no contract yet. A swarm must not start
  without one. Follow the framing skill (`/swarm-research:frame`, or read
  `${CLAUDE_PLUGIN_ROOT}/skills/frame/SKILL.md` and do it now with the user), then come back.
- To try the kit, use one of the examples, each a complete problem with a planted answer. The
  problem folder, which is what a swarm is pointed at, is the `problem` directory of each:
  `${CLAUDE_PLUGIN_ROOT}/examples/finance-signal/problem`,
  `${CLAUDE_PLUGIN_ROOT}/examples/demand-forecast/problem`,
  `${CLAUDE_PLUGIN_ROOT}/examples/facility-location/problem`,
  `${CLAUDE_PLUGIN_ROOT}/examples/coinvest-screen/problem`,
  `${CLAUDE_PLUGIN_ROOT}/examples/nonlinear-forecast/problem`,
  `${CLAUDE_PLUGIN_ROOT}/examples/trade-check/problem`.
  `${CLAUDE_PLUGIN_ROOT}/examples/README.md` is the index. The files beside `problem`
  (`README.md`, `ANSWER_KEY.md`, `prepare.py`, `candidates_for_testing/`, `tools/`, `tests/`)
  are the maintainer's material and say what was planted: keep them out of anything you pass
  to the swarm (the `focus` argument, a brief).

## 3. Preflight (once per session)

1. `uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" selftest` must report `"ok": true`. If it does
   not, stop and show the failures: the statistics that gate releases are not trustworthy.
2. Read the problem's `contract.json` and `PROBLEM.md`. Check the things that most often make a
   run worthless, and raise them with the user **before** spending anything:
   - *Statistical regime*: how many fresh confirmation slices are there, and can one slice detect
     the gain being hoped for? (`swarm stats units_needed`, and for Sharpe ratios the slice-length
     calculators in `swarm stats list`.) A slice that cannot detect the effect guarantees flat rounds.
     Persistent per-unit differences shorten a slice: with lag-1 autocorrelation rho, n units are
     worth about n(1-rho)/(1+rho) independent ones, and below about 25 of those the gate widens
     its standard error until little can pass. `references/contract.md`, "How often the gate
     releases by chance", has the measured rates and the two cases the gate does not handle well.
   - *Finance on real market data*: a language model remembers market history up to its training
     cut-off. A backtest on dates the model has read about is contaminated however careful the
     evaluator is. The vault must post-date the model's knowledge, or the data must be anonymised.
     Say this explicitly.
   - *Baseline*: is it a serious naive alternative? Beating a straw man certifies nothing.
3. Permissions. The swarm's agents run many `uv run ...` commands and write files in the run
   folder. If the session asks for approval on each one, the run will stall. Tell the user once,
   and let them choose: run the session in a mode that does not prompt for these, or add allow
   rules for the host command (see `${CLAUDE_PLUGIN_ROOT}/references/operating-guide.md`,
   "Permissions"). Do not edit their settings yourself unless they ask.

## 4. Agree the scale, then launch

Choose a run directory: `<project>/swarm_runs/<problem>-<n>` unless the user names one. Never
reuse a run directory for a different problem.

| scale | groups x seats x stages | rounds | agent sessions | use for |
|---|---|---|---|---|
| `smoke` | 2 x 2 x 2 | 1 | about 20 (at most 23) | checking that a new problem, its evaluator and the permissions work end to end; no web research |
| `wide` | 6 x 1 x 1 | 1 | about 30 (at most 33); about 20 with `web: false` | the first real run after a smoke run: deep research of the field's own record and of distant fields, then six independent lines (one of them a long shot), no exchange stage, then the same verification, gate and certificate |
| `standard` | 3 x 2 x 2 | 3 | up to about 105 | several rounds with exchange inside each group; two-pass deep research, and research on the director's request in later rounds |
| `deep` | 4 x 3 x 3 | 5 | up to about 390 | a problem that justified a standard run and has slices left; research covers all four web shares |

The counts are what the script launches when every group delivers a finalist and every round
releases; a run that releases nothing skips the method card, replication and red team, and
`standard` and `deep` stop after two rounds in a row without a release.

Unless the request already fixed the scale, ask once (AskUserQuestion: scale; whether scouts may
use the web; anything they want the swarm steered toward or away from). State the cost in agent
sessions, not in adjectives. A new problem always starts with `smoke`. The first real run after
it is `wide`: one seat per group and one blind stage, so nothing is exchanged between seats, one
skeptic lens on the best three finalists, one round and so at most one release attempt. It is the
cheapest configuration that still ends in a certificate. Exchange between seats (`standard`,
`deep`) has to earn its cost. The ladder in step 6 says whether a whole run beat independent
agents, not which part of it did: do not move a problem to `standard` on the assumption that
exchange helps. Before a `standard` or `deep` run, offer the pool check of step 6 ("Is there
anything for more agents to find?"): it runs independent agents alone and says whether the
contract's own test can tell separate attempts apart at all. If its verdict is `level`, say
so, with what that does and does not mean, and let the user decide.

Then launch the loop. **This command authorises the workflow.** Call the Workflow tool:

```
Workflow({
  name: "swarm-research:swarm-loop",
  args: {
    kit: "${CLAUDE_PLUGIN_ROOT}",
    run: "<absolute run directory>",
    contract: "<absolute path to contract.json>",   // new runs only
    scale: "smoke" | "wide" | "standard" | "deep",
    scope: "<constraints every agent must respect: period, universe, what is out of bounds; omit if none>",
    focus: "<the user's hypothesis or preferred approach, verbatim; omit if none>",
    web: true | false
  }
})
```

What the user tells you about the problem comes in two kinds, and they must not be mixed. A
**constraint** goes in `scope` and reaches every agent. A **hypothesis or preference** ("I think
the costs are the issue", "try a regime model") goes in `focus`: the director gives it to one
group as its assigned direction and no other agent reads it, because a swarm in which every
agent starts from the user's view returns that view. When the run ends, say plainly whether the
user's hypothesis held or lost; the result's `owner_hypothesis` names the group that carried it.

Always pass `scale`, spelt as above: the script runs `standard` when the scale is missing or not
one of the four. `web` defaults to true; with `web: false` only the scout that works on the dev
data runs. With the web on, each web share gets deep research (a lead plans angles, researchers
read primary sources in full, the lead synthesises); `research: "quick"` gives one scout and one
pass per share instead.

To read the research, the long-shot conjectures and the director's plan before paying for
exploration, launch a new run with `stop_after: "direct"` (or `"scout"` for the research alone).
It ends with no gate and no certificate. To go on from there, launch again on the same run folder
with `scout: false`: the sources are on the board, and the synthesist and the director work from
them.

If the workflow is not registered under that name, pass
`scriptPath: "${CLAUDE_PLUGIN_ROOT}/workflows/swarm-loop.js"` instead of `name`, with the same
`args`. If the session refuses that path (some sessions only accept script paths the Workflow
tool issued itself), Read that file and pass its full text as `script` instead. All three run the
same script. Pass `args` as a JSON object, not a string. Optional arguments, each overriding the
preset: `groups` (1 to 8), `seats` (1 to 6), `stages` (1 to 4), `rounds`, `scouts`, `skeptics`
(lenses per finalist), `finalists` (per group), `attack` (how many finalists per round go to the
skeptics, best first; 0 means every group's top `finalists`), `experiments`, `redteam`, `patience`
(numbers),
`angles` (researchers per web share, 1 to 6), `passes` (1, or 2 to send researchers back for the
gaps), `requests` (research questions the director may ask per later round), `leaps` (long-shot
conjectures the synthesist may post per round; 0 switches that step off), and
`codebase: "<absolute path>"` when the problem comes from an existing repository: one more scout
maps the code before the charters are written (what was built, what the current method does,
what was tried and abandoned, what is unfinished), and every agent is told where the code is and
that it is read-only. The swarm never writes there; bringing a certified candidate into the
repository is an ordinary change for the user to review; `certify: false` to stop before the
vault; `scout: false`;
`models: {explorer, skeptic, director, consolidator, scout, scribe, replicator, host}` to run
roles on different models (a stronger model for skeptics than for explorers is a sound
configuration; a weaker one is not) and `efforts` with the same keys; `agent_types: true` to ask
for each role to run as the plugin's registered subagent (`swarm-research:<role>`). The gate
takes only finalists that the host re-executed and that a reviewer examined and marked verified,
so a finalist the skeptics were not sent to (`attack`) is not released.
New runs are created with seat keys: each agent's command prefix carries a key that the host
requires on that seat's commands, and only the host operators' prefix carries the host key, so a
seat cannot act as another seat and cannot run a host command. An exploring seat's key is
issued for one stage (its prefix ends `--key <key> --stage r<round>e<stage>`), so it cannot
read its peers during the blind stage or relabel its selection looks. The script derives the
keys; you never see them and the result does not contain them. Leave this on (`seat_keys: false` creates a
new run without identity checks, and is only useful when debugging by hand).

The workflow runs in the background and can take a long time. Tell the user it has started, what
it will do, and that `/workflows` shows live progress. Do not poll it and do not start a second
run on the same directory.

### More than one window (optional)

One session's workflow runs a limited number of agents at a time. To put more seats on the same
problem, open further Claude Code windows on the same machine and have them join the run as
**wings**. A run with one window is not affected by any of this.

- The first window is the **lead**: it launches the run as above and owns verification, the
  digest, the gate and the vault. If you know how many wings will join, pass `wings: <n>` so that
  the lead waits for them to arrive. Without it the lead still waits for every wing that has
  joined a round by the time its own seats finish.
- Each further window runs `/swarm-research:solve <run folder> wing <n>`, with a different digit
  from 2 to 9 in each. Launch the same workflow with `{kit, run, wing: <n>, scale}` (or `groups`,
  `seats`, `stages`, `experiments`) and no `contract`. A wing waits until the lead director has
  posted a round's charters, joins that round, charters its own groups (ids such as `A2`, under
  its own director `director.w<n>`, on lines the lead's groups do not cover), explores, reports
  done and waits for the next round. It never scouts, verifies, gates or certifies, and it stops
  when the lead ends the run. `rounds: <k>` limits how many rounds it follows.
- Every window shares one blackboard and one ledger. A wing's seats read the lead's evidence, and
  the lead verifies, attacks and gates a wing's finalists like its own. The lead waits a bounded
  time for wings that have not finished (`wing_wait`, minutes, default 45), then closes the round
  and goes on with what is on the board.
- Start the wings after the lead has created the run. Agent sessions and tokens add up across
  windows: say so before a second window is opened. When a wing returns, report the rounds it
  worked and the messages its seats posted; the certificate is the lead's.

## 5. When it returns

1. Save the workflow's returned JSON to `<run>/reports/workflow_result.json`, exactly as returned,
   plus one added top-level key copied from the `<usage>` block of the completion notification:
   `"usage": {"subagent_tokens": <n>, "agent_count": <n>, "duration_ms": <n>}`. That is the
   swarm's own cost. `output_tokens.total` and the `output_tokens.by_kind` split inside the
   result are read from the session's shared token meter, so they also count anything else that
   ran in the session.
2. Run `uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<run>" report`.
3. Read `<run>/reports/REPORT.md` and, if one was issued, `<run>/reports/certificate.json`.
4. Report to the user, following the rules in the next section.

Read the result before you report:

- `ok: false` with `stage: "arguments"` or `"preflight"`: nothing ran beyond the preflight agent.
  The `error` says why (no run and no contract, an invalid contract, a modified evaluator, a seat
  secret that did not match the run, or a closed run asked for more rounds). Lead with it.
- `warnings` not empty: lead with them. A failed agent, a round whose gate did not run and a
  certification that did not complete are all reported there, and the result is still `ok: true`.
- `stop_reason` says why the rounds ended (planned rounds done, no release within `patience`
  rounds, no confirmation slice left, the director recommended stopping, token budget).
- `certificate` is `null` (certification was switched off, the problem has no evaluator, or the
  host agent failed) or has `ok: false`: **no certificate was reported.** Run `state` and read
  `splits.vault_opened` to see whether the vault is still sealed. The usual cause is that
  `certify` refused to open the vault because the champion's result has no replication verdict
  that cites the replicator's own evaluation of a rebuilt candidate, or no reviewer verdict of
  `verified` or `refuted` (the scribe, the replicator or the red team did not deliver);
  `certificate.error` then names what is missing and the vault is still sealed. Report that as
  the outcome. You may offer to repeat the certification phase (step 6, "Certification only").
  Do not run `certify --allow-unreviewed` on your own: it opens the vault, which happens once,
  and the tier is then `supported` at best. Only the user can decide that; if they do, it is a
  host command, run as described under "Host commands after the workflow has returned".
- `certificate.tier` is `no_improvement`: nothing was released, the baseline is still the
  incumbent and the vault was left sealed. The run is not closed.
- `rounds[i].lines` is the host's measurement of how alike the candidates were that the seats
  put forward in that round (`swarm diversity`), and `summary` says it in one sentence. When
  `measured` is true, `first_drafts_lines` and `end_lines` count the distinct lines among
  `first_drafts_seats` and `end_seats` seats, and `first_drafts_one_idea` is true when all of the
  first drafts were variants of one thing. When `measured` is false there is no count: the
  numbers are 0, the alike values are -2, and `summary` gives the reason (for example an
  evaluator that returns no per-unit scores, as in the exact regime, or fewer than two seats
  with a comparable candidate). A wing's result has no `lines`; the lead's has. The report's
  section "How different the lines were" has the table.
- `rounds[i].lead` says what became of the round's unconfirmed lead (`swarm lead save`). `outcome`
  is `survived`, `failed_gate`, `failed_selection` or `unresolved`. `winner` says whether the
  round's new champion came from the lead's line or from another; it is empty when nothing was
  released or the records cannot tell. `summary` says it in one sentence. `recorded` is false,
  and `outcome` empty, when the record was not written. `lead` is null when no charter named
  anything to do without, outside the statistical regime, when the gate did not run, and when
  the host step failed (a warning says so). `swarm lead tally --dir <a directory of runs>` adds
  the records up over runs; one round is not a rate, so do not report it as one.

## How to report a result (not optional)

- **Lead with the tier and the vault.** `certified`, `supported`, `unconfirmed`, `refuted` or
  `no_improvement`, then the paired gain on the vault with its standard error. Use the report's
  words for the tier; do not upgrade them.
- **Never quote a selection-split or dev-split score as a result.** The best of N noisy scores is
  inflated by construction. Only the vault number (statistical regime) or the independently
  checked objective (exact regime) is a result.
- **Say what was not checked.** The certificate lists it. At minimum: the evaluator is the
  definition of success, and every referee was an instance of the same model family.
- **"Unconfirmed" and "no improvement" are findings, not failures.** A swarm that correctly
  reports that nothing beat the baseline has done its job. Do not soften it and do not hunt for a
  more flattering number.
- **Do not claim the swarm was necessary** unless the ladder was run and reached level 2 or 3.
  The published evidence is mixed and none of it is for models of this class on problems like
  this one (`references/principles.md`, "What the evidence does and does not show"); a single run
  that found something is not that evidence. The one ladder graded on this kit so far (a smoke
  run on a toy regression problem) came out at level 0. And do not credit a level to exchange:
  agents that only restart from the best state so far beat independent attempts too (Cai et
  al., in the same file). When you report a ladder, give what its `reading` says about whether
  the independent agents could be told apart from each other (`spread.verdict`: `apart`,
  `unclear` or `level`), in the reading's own words. A level 0 against agents that were
  `level` or `unclear` is weak evidence about swarms; against agents that were `apart`, there
  was something to gain and the swarm did not gain it. That verdict is about scores on
  held-out data. It is not the "alike" figure of the next bullet, which is about how
  candidates move on the dev split.
- **Say how different the lines were**, where it was measured. Give the number of distinct lines
  among the seats' first drafts from `rounds[i].lines` and the range of how alike they were. If
  `first_drafts_one_idea` is true for three or more seats, say that the round chose among
  variants of one thing, whatever the charters were called. It describes how the candidates
  behaved on the dev split, not which of them is right; do not present it as more.
- Point to the champion's code (`<run>/candidates/<id>/`), the method card, and the dead ends
  section: what did not work is often the most reusable part.

## Host commands after the workflow has returned

You are the session the user talks to, and you own the run. The host commands (`verify`, `gate`,
`vault`, `certify`, `ladder`, `diversity`, `lead save`, `probe`, `key`, `token`, `round save`) need host authority. In a
run with seat keys you do not have the host key: the workflow's preflight agent saw the seat
secret once, and the result contains no key. When the user asks for something that needs a host
command (the ladder's second grading in step 6, `certify --allow-unreviewed`, a seat key for a
single role), do exactly this:

1. Say which host command you are about to run and why.
2. Read the single line in `<run>/.host/token`. It is the one file under `<run>/.host` you ever
   read: not `seat_secret`, not the gate records, not the held-out scores.
3. Run the command yourself with `--token <that line>`, for example
   `uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<run>" key --seat skeptic.leakage.M000012 --token <T>`.
4. Never hand the token to a subagent or a workflow, and do not copy it into a file, a message,
   a brief or your report. It appears on your own command lines and nowhere else. A subagent
   that needs to act gets a seat key that you mint (`key --seat <id> --token <T>`), never the
   token and never the host key.

The command is recorded in the run's audit log as a host command authenticated by token. Do not
use `swarm token` in a run with seat keys: it needs the host key, and the certificate marks its
use. In a run without seat keys (`state` shows `seat_keys: false`) there is no host key at all;
`uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<run>" token --seat coordinator` returns
the token, and the same rules apply to it.

### A question with no evaluator

A problem framed in the `judgment` regime (a thesis, a strategy question, a root-cause hunt) has
nothing executable to score against, so the run cannot end in a certificate. It ends in a
**panel**, and you report it as what it is:

- The groups are cast by direction (history, mechanism, numbers, contrarian, outside view,
  failure first, adapted to the question) and work apart.
- A fresh challenger per group tries to break its report and returns, per finding, `stands`,
  `weakened` or `falls`.
- The findings are pooled onto one ballot of at most fifteen, rewritten to the same length and
  wording with their authors removed, each with the strongest challenge it faced and the number
  of groups that reached it independently. Gaps that several groups named go on the ballot too.
- Fresh judges (`judges`: 3 in `smoke`, 9 otherwise, three to a table), each from a seat that
  matters, name the three findings they would act on and the one they trust least. Each table
  reads the ballot from a different place. The votes are counted by the host (`swarm panel
  tally`), never by an agent.
- The result's `panel` holds the ranking; `<run>/reports/FINDINGS.md` holds the answer in three
  sentences, the ranked findings, the disagreements with the assumption behind each, what could
  not be checked, and the next three checks. `panel: false` skips the panel. If `panel.findings_text`
  is not empty, the writer could not publish its report: save that text to a file in the run's
  `tmp` folder and publish it yourself with `swarm panel publish --file <file> --token <host token>`
  (the owner's route to a host command, described under "Host commands after the workflow has
  returned").

State its limits every time: every team, challenger and judge is the same model and shares its
blind spots, so their agreement is weaker evidence than agreement between independent people.
The ranking is an order in which to verify findings, not proof. Sources must be checked by a
person before anything is acted on. The panel ranks; the user decides.

Where an evaluator exists, none of this replaces it: a vote among agents is weaker than a test
on held-out data, and scored runs end in the gate and the certificate as before.

## 6. Follow-ups you can offer

- **More rounds**: launch `swarm-loop` again with the same `run` (no `contract`). It starts at the
  round after the last completed one, with the last digest as shared context, and it leaves the
  vault sealed unless you also pass `certify: true`. Possible only
  while the run is not closed and, in the statistical regime, release attempts remain: `state`
  shows `closed` and `splits.confirm_left`. A statistical-regime run that was certified with a
  released champion is closed (its vault has been opened); one certified as `no_improvement` is
  not, because its vault was left sealed.
- **Certification only** (a run that was stopped with `certify: false`, one you steered by hand,
  or one whose certification did not complete): launch `swarm-loop` with the same `run`,
  `rounds: 0` and `certify: true`. It skips exploration, asks the host who the champion is, and runs the method card,
  clean-room replication, red team, vault and certificate for that candidate.
- **Was the swarm worth it?** Offer this only for a run with a released champion: if the champion
  is still the baseline the answer is level 0 by construction and there is nothing to launch. In
  the statistical regime the run must be certified first, because the ladder scores every
  candidate on the vault. Launch `swarm-research:swarm-ladder` (or
  `scriptPath: "${CLAUDE_PLUGIN_ROOT}/workflows/swarm-ladder.js"`) with
  `args: { kit, swarm_run: "<run>", independent_run: "<new directory>", agents: <n>, swarm_tokens: <output_tokens.total in workflow_result.json> }`
  (optional: `experiments`, the dev experiments each independent agent aims for, default 12;
  `models`; `efforts`). It creates one private run per independent agent, with no blackboard in
  common and no exchange, has each bring one finalist, and places the swarm's champion on the
  equal-budget ladder: level 1 beats one independent agent, level 2 beats keeping the best of n
  on validation, level 3 beats the best of n chosen with hindsight.
  `agents` is the size of the independent pool (default 8, from 2 to 64). The budget is the
  swarm's cost counted in independent agents; the one smoke run measured so far cost about 22.
  A pool smaller than the budget is graded at the pool size, which is a more lenient test than
  the budget calls for: level 0 there is conclusive, a higher level is provisional, and the
  `reading` says so. The ladder costs `agents` explorer sessions plus two host sessions; offer
  it, do not assume it.
  The budget is set in two steps, and you report the second.
  1. Inside the workflow, both arms are costed from the session's token meter (`swarm_tokens`
     as you passed it, and the meter's change while the independent agents ran). That is right
     only if nothing else ran in the session during either run. If `swarm_tokens` is missing the
     budgets are assumed equal and the result's `warnings` say so.
  2. When it returns, grade once more from the two completion records, which count each
     workflow's own agents and nothing else. `ladder` is a host command and the workflow does
     not hand you the run's host key: get the token `<T>` as described under "Host commands
     after the workflow has returned" (read the single line in `<run>/.host/token`; hand it to
     no subagent). Then run
     `uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<run>" ladder --independent "<the independent directory>" --token <T> --swarm-cost <usage.subagent_tokens of the swarm run> --independent-cost <subagent_tokens from the ladder's completion notification>`
     and then `report` again. The grading is recorded in the run's audit log as a host command.
  Report that second grading: the level, the `reading` in its own words, and the budget basis
  (`budget.basis` states whether costs were measured or assumed equal). One ladder grades one
  run against one pool; it does not grade swarms in general.
- **Is there anything for more agents to find?** (the pool check.) Offer it before a `standard`
  or `deep` run, or when the user asks whether a larger run can pay. It needs no swarm run and
  launches no loop. Read `"Is there anything for more agents to find?"` in
  `${CLAUDE_PLUGIN_ROOT}/references/operating-guide.md` first; in short:
  - Look at the contract before you offer it. In the statistical regime it takes one look at
    the last confirmation slice, and the command refuses a contract with one slice for every
    gate to test on (a single confirmation slice, or `gate.reuse: alpha_spending`). Tell the
    user about the look, and that a contract meant for the check should carry one slice more
    than the gates planned.
  - Launch `swarm-research:swarm-ladder` (or
    `scriptPath: "${CLAUDE_PLUGIN_ROOT}/workflows/swarm-ladder.js"`) with
    `args: { kit, contract: "<the problem's contract.json>", independent_run: "<new directory>", agents: <n> }`
    and no `swarm_run` (optional: `experiments`, `models`, `efforts`; `agents` defaults to 8).
    Use a new directory every time: a pool that has been checked takes no further agents.
  - It creates one private run per agent, gives every agent the same brief and has each bring
    one finalist. Agents that brought none are left out. In the statistical regime the finalists
    are scored once on the last confirmation slice, in a run the command creates for itself and
    marks as never certifiable; with an exact score nothing is scored. Every pair of distinct
    candidates goes through the contract's own paired test.
  - The result's `verdict` is `apart` (separate attempts differ by more than noise, so selection
    among them has something to work with), `level` (the contract's test sees no difference
    between them, so selection has nothing to work with) or `unclear` (the slice cannot say:
    report the question as open, not as either). `measured: false` means no verdict: give the
    `reading`.
  - Report the `reading` in its own words, with the verdict and what the check cost. Say what
    it is not: it compares agents that shared one brief with each other, it is not a result,
    and it says nothing about what a swarm, or agents with different starting points, would
    find. `level` is not proof that the agents are equal, and it is not a forecast of what a
    larger run would show. Do not open the file the result names under `.host`: the numbers
    behind the verdict are statistics of a slice no gate has spent.
  - Save the workflow's result, with `subagent_tokens` from its completion notification, to
    `<the independent directory>/workflow_result.json`. The same directory can then be graded
    against later as the ladder's independent arm (step 2 of the ladder above, with
    `--independent-cost` set to that number). Tell the user that a pool on disk before the
    swarm runs could have been read by the swarm's agents, which the ladder cannot detect.
- **Steer it yourself (coordinator mode)**: instead of the scripted loop, act as the coordinator
  and launch `swarm-research:explorer` subagents one brief at a time on the same toolkit. Closer
  to how the best-documented small swarms were actually run, at the cost of your own attention
  and context. The playbook is `${CLAUDE_PLUGIN_ROOT}/references/coordinator-mode.md`.
- **Use one role on its own**: `swarm-research:skeptic` on a specific result message,
  `swarm-research:scout` for more background, and so on. In a run with seat keys such an agent
  needs the key of its own seat in its command prefix, and `--seat <its id>` on every board
  lookup. `key --seat <seat id>` returns the key (add `--stage <stage id>` for an exploring
  seat) and is a host command: see "Host commands after the workflow has returned". Give the
  agent its seat key only.
- **Audit a result that did not come from a swarm**: `/swarm-research:audit`.

## What the loop does (for explaining it; the workflow implements it)

1. **Preflight**: create or load the run; the contract and evaluator are frozen and hashed. In a
   run with seat keys the script derives each agent's key here, and stops if the seat secret it
   was given does not match the run.
2. **Scout** (first round): one scout measures the dev data. With the web on and three or more
   scouts, each web share gets deep research: a lead splits the share into angles, researchers
   read primary sources in full and follow the citation trail one hop both ways, a critic sends
   up to two researchers back for the gaps (`standard`, `deep`), and the lead posts a synthesis
   that cites every source. The shares, in order: the field's own record (what works and what
   fails), problems of the same structure in distant fields, then neighbouring fields and known
   limits (`deep`). `smoke` runs the data scout only.
3. **Direct**: a synthesist reads the whole board and posts leap conjectures: long-shot ideas
   that join fragments nobody had joined (a method transplanted from a distant field, two
   results from different groups, an inverted assumption, an explained anomaly), each with a
   mechanism, an honest low probability and a cheap first test. Then a director writes charters.
   Each group gets a different approach family, problem variant and share of the information,
   and one line each round is a long shot taken from the conjectures. Conjectures are
   hypotheses: they are judged by the evaluator and the gate like everything else. On a scored
   problem the director keeps a lead the gate has not released out of at least half of the
   charters, and each of those charters names it as something its group does without
   (`does_without`), so that a round is not lost to one unconfirmed idea. That is an instruction
   to the seats; nothing in the host enforces it.
4. **Explore**: every seat drafts blind (its key is issued for that stage, so the host, not the
   seat, says which stage it is in); with more than one stage, seats then exchange evidence
   inside their group and build (`wide` has one stage, so no exchange). Scores come only from the
   evaluator. The host checks what it can check mechanically in a message: that its references
   exist, that quotes are verbatim in the cited file, that a score is the ledger's and that a
   result cites its author's own evaluation. It cannot check that a quoted file came from the
   stated command or that a URL says what is quoted; a source-checking skeptic does that for up
   to six messages a round.
5. **Verify**: the host re-executes every result on the split the gate ranks on (the selection
   split) and, where the contract has placebo data, runs the placebo control on it; results on
   other open splits are re-executed on a sample (the most cited first, up to 12 per call) and
   the rest get integrity checks only. In the same step the host measures how alike the
   candidates were that the seats put forward (`swarm diversity`: the first drafts and the end
   of the round), for the next round's director and for the report.
   Skeptics, each in its own seat and with a different lens, then try to break the finalists
   (every group's best, or the best `attack` of them). A refutation has to cite an evaluation
   the skeptic itself requested, or a quoted output file.
6. **Consolidate**: verified evidence becomes the shared context of the next round. Facts with
   addresses, no arguments. Every seat and reviewer also reports what it could not check and the
   assumption it leans on most; these are pooled, and a gap that several name independently is
   written into the digest as a finding of its own, with the check that would close it.
7. **Gate**: the host picks the best finalist that it re-executed itself, that no standing
   refutation contests and that a reviewer marked verified, on exact selection scores no agent
   sees, and tests it against the incumbent on a fresh slice of data never used before, paired,
   with a threshold in standard errors. A candidate gets one confirmation attempt
   and a round is decided once. Otherwise the round is flat. In the statistical regime, when a
   charter of the round named a lead, the host then records what became of it
   (`swarm lead save`), for the tally over runs.
8. **Redirect**: the director boosts, redirects or kills lines from the evidence and the credit,
   opens the next long shot, and may ask for research on up to two questions, which scouts
   answer from primary sources before the seats start.
9. **Certify**: the host names the champion; method card, clean-room replication and red team
   follow; then `certify` opens the vault once, unless the champion has no replication the host
   can recompute (the replicator's own evaluation of its rebuild) or no reviewer verdict of
   `verified` or `refuted`, in which case it refuses before running anything. The host compares
   the rebuild's per-unit scores with the champion's (correlation 0.995 or more to pass).
   Opening the vault closes the run. (An exact-regime
   problem has no vault: `certify` runs the final exact check, does not refuse, and a missing
   replication or review makes the tier `supported`.)

## References (read when you need them)

- `${CLAUDE_PLUGIN_ROOT}/references/principles.md`: why the kit works this way, with sources
- `${CLAUDE_PLUGIN_ROOT}/references/contract.md`: the problem contract and the evaluator contract
- `${CLAUDE_PLUGIN_ROOT}/references/operating-guide.md`: scale, cost, permissions, identities, token accounting, resuming, closed and acceptance runs, headless runs, troubleshooting
- `${CLAUDE_PLUGIN_ROOT}/references/verification-finance.md`, `verification-predictive.md`, `verification-optimization.md`
- `${CLAUDE_PLUGIN_ROOT}/roles/`: the role cards every agent follows
