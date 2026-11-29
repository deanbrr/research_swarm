# swarm_research

This repository holds the **swarm-research** Claude Code plugin, its getting-started guide and
the records of its live test runs.

| | |
|---|---|
| `swarm-research/` | the plugin: skills, workflows, role agents, the Python host toolkit, examples, references, tests. Start with `swarm-research/README.md`. |
| `.claude-plugin/marketplace.json` | a marketplace manifest, so the plugin can be installed from a copy of this folder |
| `GETTING_STARTED.md` | **start here**: install, first run, your own problem, an existing codebase, a question with no scorer, more than one window, costs, troubleshooting |
| `live_runs/` | records of the live test runs, with an index |
| `swarm-research-one-pager.html` | the one-page visual explainer |

The plugin is organised around the findings of He et al., *Recursive Collective Intelligence:
Emergence on an Equal-Budget Ladder in Multi-Agent LLM Systems*
([arXiv:2611.32606](https://arxiv.org/abs/2611.32606)).

## Install

Clone the repository, then install from the clone. `<folder>` is where it is on your disk:

    git clone https://github.com/deanbrr/research_swarm.git
    claude plugin marketplace add <folder>
    claude plugin install swarm-research@swarm-research-local

or, for a single session: `claude --plugin-dir <folder>/swarm-research`.

Then, in a new Claude Code session:

    /swarm-research:solve <folder>/swarm-research/examples/finance-signal/problem smoke
    /swarm-research:frame <your problem>
    /swarm-research:audit <a result you want checked>

The three examples are indexed in `swarm-research/examples/README.md`. In each, the `problem`
folder is what a swarm is pointed at; the files beside it (what was planted, the answer key,
acceptance candidates and tests) are for the maintainer.

A `smoke` run (about twenty agent sessions) checks that a problem, its evaluator and the
permissions work end to end. The first real run after it is `wide`: deep research of the
literature and of distant fields, then six independent lines (one of them a long shot), no
exchange between seats, about thirty agent sessions, with the same verification, gate and
certificate as the larger `standard` and `deep` presets.

Run directories are created under `swarm_runs/` in whatever project you invoke the skill from.

## What a result means

A run ends in a certificate with a tier (`certified`, `supported`, `unconfirmed`, `refuted` or
`no_improvement`) and a list of what was not checked. The host checks what can be checked
mechanically: scores come from its ledger, quotes are verbatim in the cited file, and every
result on the split the gate ranks on is re-executed; other results are re-executed on a sample.
It cannot check that a quoted file came from the stated command or that a URL says what is
quoted; reviewers do that, on a sample. Held-out data is protected by procedure and an audit log
of what goes through the host, not by a sandbox: the log cannot see a process that reads the
files directly.

A certificate says the champion beats the baseline on untouched data. It does not say a swarm
was needed. The one equal-budget comparison run so far (a smoke run on a toy regression problem,
with an earlier build) placed the swarm at level 0: single independent agents did as well. The
live runs of the current build, and what each does and does not show, are listed in
`swarm-research/README.md`; their records are in `live_runs/`.

## Development

From `swarm-research/`:

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest tests -q
    uv run tests/check_workflows.py
