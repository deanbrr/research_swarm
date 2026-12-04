# Getting started with swarm-research

Everything needed to run the kit is in this folder. This page is the shortest path from here to
a first result, then to your own problems. Longer explanations are in
`swarm-research/README.md` and `swarm-research/references/operating-guide.md`.

## What is here

| path | what it is |
|---|---|
| `swarm-research/` | the plugin: three skills, two workflows, ten role agents, the Python host, six example problems, the reference documents and the tests |
| `.claude-plugin/marketplace.json` | lets Claude Code install the plugin from this folder |
| `README.md` | a short overview of the folder |
| `live_runs/` | records of the live test runs, with an index in `live_runs/README.md` |
| `swarm-research-one-pager.html` | the one-page visual explainer (open it in a browser) |

Below, `<folder>` stands for the place this folder is on your disk: a clone of
https://github.com/deanbrr/research_swarm, or a copy of it.

## 1. What you need

- **Claude Code** with the Workflow tool, on an account that can run twenty or more agent sessions
  in a row. A small run uses roughly 1.6 to 1.9 million tokens.
- **uv** (https://docs.astral.sh/uv/). The kit runs Python only through `uv`; no system Python is
  needed.
- Web search and fetch tools, if you want the research steps.

## 2. Install

    claude plugin marketplace add <folder>
    claude plugin install swarm-research@swarm-research-local

The plugin then reads from that folder, so an edit there takes effect without reinstalling. To
check:

    claude plugin list

It should show `swarm-research@swarm-research-local`, enabled.

To remove it: `claude plugin uninstall swarm-research@swarm-research-local` and
`claude plugin marketplace remove swarm-research-local`. For one session without installing:
`claude --plugin-dir <folder>/swarm-research`.

**Start a new Claude Code session after installing** (or type `/reload-plugins` in an open one).
Typing `/swarm-research:` should then offer `solve`, `frame`, `audit`, `swarm-loop` and
`swarm-ladder`. You use the first three; the last two are the workflows the solve skill launches.

Check that the host works (about a minute the first time, while `uv` prepares Python):

    uv run "<folder>/swarm-research/scripts/swarm.py" selftest

It must print `"ok": true`.

## 3. A first run

In a new Claude Code session, in any project folder:

    /swarm-research:solve <folder>/swarm-research/examples/finance-signal/problem smoke

It runs the self-test, reads the problem, tells you about permissions (below), then launches the
loop in the background. It asks you for the size only when you did not give one. `/workflows`
shows live progress. A `smoke` run is about twenty agent sessions and takes around an hour. When
it returns you get a run folder under `swarm_runs/` in that project, holding:

- `reports/REPORT.md`: what was found, what was checked and what was not;
- `reports/certificate.json`: the tier (`certified`, `supported`, `unconfirmed`, `refuted` or
  `no_improvement`);
- `context/digest-r<n>.md`: what the swarm had established after each round;
- `blackboard/` and `ledger/`: every message and every evaluation.

**Permissions.** The agents run `uv run ...` many times and write files in the run folder. If your
session asks before each command, the run stalls. Either run the session in a mode that does not
prompt for these, or add allow rules for the host command; the exact rules are in
`swarm-research/references/operating-guide.md` under "Permissions".

## 4. Your own problem

    /swarm-research:frame <a description, a data folder, or a repository>
    /swarm-research:solve <the problem folder it made> smoke
    /swarm-research:solve <the problem folder> wide

`frame` builds the problem folder with you: the frozen scoring program, a baseline to beat, and
your data split into a development set, a selection set, fresh confirmation slices and a sealed
vault. `smoke` checks that it all works. `wide` is the first real run.

| size | shape | rounds | agent sessions | use for |
|---|---|---|---|---|
| `smoke` | 2 groups of 2 | 1 | about 20 | checking a new problem end to end; no web research |
| `wide` | 6 independent lines | 1 | about 30 | the first real run, with deep research |
| `standard` | 3 groups of 2 | 3 | up to about 105 | several rounds with exchange |
| `deep` | 4 groups of 3 | 5 | up to about 390 | a problem that has earned it |

Things you can tell the solve skill in plain words; it turns them into settings:

| you say | setting | effect |
|---|---|---|
| a constraint: a period, a universe, what is out of bounds | `scope` | every agent is bound by it |
| what you believe the answer is, or an approach you favour | `focus` | goes to one group as its assigned direction, so it does not anchor the others; the report says plainly whether it held |
| "no web" | `web: false` | no web research; only the data is scouted |
| "just the research and the plan first" | `stop_after: "direct"` | runs the research, the long-shot hypotheses and the director's plan, then stops so that you can read them before paying for exploration |
| "quick research" | `research: "quick"` | one pass per research topic in place of the planned, multi-researcher reading |
| "no long shots" | `leaps: 0` | switches off the synthesis step |

## 5. An existing codebase

Run the frame skill inside the repository and say what should be improved. It wraps the part
that can be scored: the current implementation becomes the baseline, the repository's own
evaluation becomes the frozen scorer, and held-out data is kept out of everything the agents may
read. Then pass the repository to the run:

    /swarm-research:solve <problem folder> smoke codebase=<absolute path of the repository>

A scout maps the code first (what was built, what the current method does, what was tried and
abandoned, what is unfinished). The swarm reads the repository and never writes to it. What comes
back is a candidate with a certificate; putting it into the codebase is an ordinary change for
you to review. The kit improves something measurable. It does not build features or refactor.

## 6. A question no program can score

An investment thesis, a strategy call, the cause of a failure. Frame it as a `judgment` problem:
a folder with two files, which you can copy from `live_runs/trend-following-question-problem/`.
`PROBLEM.md` states the question, what a good answer lets you decide, what may be used, and the
constraints. Keep your own view out of it and give it as `focus`. The skill will tell you first
that nothing here can be certified; that is expected.

    /swarm-research:solve <that folder> smoke

Groups cast in different directions work apart; a fresh challenger tries to break each report;
the findings go on one ballot with their authors removed; judges who saw none of the work rank
them; the host counts the votes. You get `reports/FINDINGS.md` (the answer in three sentences,
ranked findings, disagreements, what could not be checked, the next three checks). It is a
ranking of findings to verify, not proof: every team and judge is the same model.

## 7. More than one window

One window is the normal way to run this. To put more agents on a run, open further Claude Code
windows on the same machine while the first is running:

    /swarm-research:solve <the run folder> wing 2
    /swarm-research:solve <the run folder> wing 3

Each wing (2 to 9) adds its own groups to every round, under its own director, on lines the lead's
groups do not cover. Everyone shares one blackboard and one ledger. The first window keeps the
gate and the vault and waits for the wings before it verifies. If you know how many wings will
join, tell the first window ("two more windows will join") so that it waits for them to arrive.

## 8. Continuing, certifying, checking

    /swarm-research:solve <run folder>                 it asks what you want: more rounds, certify, the report, the ladder
    /swarm-research:solve <run folder> one more round
    /swarm-research:solve <run folder> certify

A run you continue leaves its vault sealed unless you say certify: the vault opens once, and a
run takes no more rounds after it. "The ladder" runs independent agents at the same budget and
tells you whether the swarm beat them; it is the only way to know whether a swarm was needed.

Before paying for a larger size you can ask a cheaper question first (the pool check):

    /swarm-research:solve <the problem folder> pool check: is there anything for more agents to find?

That runs independent agents alone, with no swarm, and reports whether the problem's own release
test can tell their results apart: `apart`, `level` or `unclear`. Where it cannot, keeping the
best of several attempts has nothing to work with. It takes one look at the last of the
problem's confirmation slices; `swarm-research/references/operating-guide.md` says what that
means.

To check a result that did not come from a swarm (a backtest, a model comparison, a claimed
optimum), no swarm is launched:

    /swarm-research:audit <what to audit>

## 9. What it costs, as measured here

| what | agent sessions | tokens | time |
|---|---|---|---|
| one `smoke` round on the trading example | 19 to 21 | 1.8 to 1.9 million | about an hour |
| deep research, long shots and the plan for a `wide` run | 14 | 2.0 million | 54 minutes |
| a question with no scorer, three groups | 17 | 1.6 million | 33 minutes |
| a second window on a toy problem | 6 | 0.3 million | 3 minutes |

A spending limit that stops a run mid-way loses the work of the agents that were running. The run
folder keeps everything already posted; launching again on the same folder carries on.

## 10. If something does not work

- **The skill says the workflow is not registered.** Type `/reload-plugins`, or start a new
  session. The skill also falls back by itself to launching the script from the plugin folder.
- **The run stalls with nothing happening.** It is waiting for permission prompts; see
  "Permissions" above.
- **A command stops with "An Application Control policy has blocked this file (os error 4551)".**
  Windows only, and not a failed self-test (next item): Python never started. On the machine this
  was written on it was Smart App Control blocking the small unsigned launcher that `uv` puts
  into the environments it creates, and it came and went, sometimes within one morning. The long
  form starts Python another way and was not blocked there:
  `uv run --no-project --python 3.12 --with numpy --with scipy python -B "<folder>/swarm-research/scripts/swarm.py" selftest`
  (for another script, one `--with` for each dependency named at its top). A run's agents are
  given the short form: check the self-test before you start a run, and if the block begins
  while one is under way their commands stop with this message. Microsoft's page on Smart App
  Control says there is no way to exempt one app. You can try again later, or turn it off
  (Windows Security, App & browser control); without recent Windows updates it cannot be turned
  back on short of reinstalling, so read what that page says first. Blocks are listed in Event
  Viewer under Applications and Services Logs, Microsoft, Windows, CodeIntegrity, Operational
  (event 3077).
- **`selftest` does not print `"ok": true`.** Do not run a swarm: the statistics behind the gate
  are not trustworthy on this machine. Show the failures to Claude.
- **A command is refused with "seat key" or "host key".** That is the kit working: every agent
  holds a key for its own seat and only the host's key runs the gate and the vault. If you need a
  host command yourself after a run, the solve skill does it for you with the run's own token.
- **Tests.** From `swarm-research/`:
  `uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest tests examples -q -p no:cacheprovider`
  (1,823 tests; 8 to 25 minutes on the machine this was written on) and
  `uv run tests/check_workflows.py` (a free dry run of the workflow scripts).

## 11. What has been run live, and what has not

Run live with real agents on the current build: a two-round run on the trading example ending in
a certificate; a first round again under the different-starts rule; deep research, long-shot
hypotheses and the plan; two sessions on one run; a question with no scorer; and twelve
independent agents, with no swarm, on the co-investment example, in a test of whether charging
agents with another field of research helps (it was not shown to). The records are in
`live_runs/`.

Not yet run live: a `wide` run past its plan (the six lines, the gate and the certificate; only
its research and plan were run), the `standard` and `deep` sizes, a swarm on the
facility-location, demand-forecast, coinvest-screen, nonlinear-forecast or trade-check examples,
the ladder on the current build, the workflow of the pool check (its command was run on copies
of recorded runs and on the twelve agents above), research the director requests in later
rounds, and the scout that maps an existing codebase. These pass the tests and the dry run only.

Not shown at all: that a swarm beats the same budget spent on independent agents. The one
comparison made, on a toy problem with an earlier build, came out at the lowest level: the swarm
did not beat one independent agent. Its eight independent agents did differ from each other
(clearly on one held-out slice, not clearly on the vault), and the swarm's result stood with the
weakest of them.
