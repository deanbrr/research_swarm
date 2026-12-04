# Live runs

Run folders from the live tests of the kit, kept as records. Six are normal run directories;
`toy-ladder-independent-agents` holds eight small ones (one per agent),
`coinvest-three-arm-test` holds twelve under `pool/` with the notes, scripts and read-outs of a
controlled comparison, and
`trend-following-question-problem` is a problem folder, not a run. Commands that only read the
board work on a run folder. From this folder, for example:

    uv run ../swarm-research/scripts/swarm.py --run finance-research-and-plan bb stats

`state` and `report` work on them too (`report` writes `reports/REPORT.md` again in place):

    uv run ../swarm-research/scripts/swarm.py --run finance-two-rounds state

A run folder carries its own frozen evaluator, so it can be read wherever it sits. It does not
carry the data: these runs were made from problem folders in a temporary place, so they cannot
score anything new. They are records, not runs to continue.

Where to look first in each: `reports/` (the report, certificate or findings), `context/` (the
digests), `groups/<group>/charter-r<n>.md` (what each group was asked to do), `blackboard/msgs/`
(every message, one JSON file each), `ledger/` (every evaluation and gate the host ran).

| folder | what it is | start with |
|---|---|---|
| `finance-two-rounds` | The bundled trading example, two rounds, then certified. Round 1's best idea leaned on the planted trap and was stopped at the gate; round 2, after the director's redirect, was released. | `reports/REPORT.md`, `reports/certificate.json`, `context/digest-r2.md` |
| `finance-different-starts` | The same problem's first round again on a fresh run, with the different-starts rule: group A held the unconfirmed lead (`f01`, the feature behind the planted trap) and group B worked without it. Three distinct lines among the four first drafts; the gate released group B's finalist on its first fresh slice. Not certified: the vault is still sealed. | `reports/REPORT.md` (how different the lines were), `context/diversity-r1.json`, `groups/B/charter-r1.md` |
| `finance-research-and-plan` | The same problem on a fresh run with deep research switched on, stopped after the plan. 72 sourced notes, two long-shot hypotheses, six charters. No exploration was run. | `groups/C/charter-r1.md` (the long shot), `groups/D/charter-r1.md` (the band rule from distant fields), the `conjecture` messages |
| `trend-following-question` | A question no program can score: does a trend-following allocation improve a stock and bond portfolio? Three groups, three challengers, a ballot of fifteen, three judges. | `reports/FINDINGS.md`, `reports/REPORT.md`, `reports/panel.json` |
| `trend-following-question-problem` | The two files that framed that question (`contract.json`, `PROBLEM.md`): a template for your own unscored questions. | `PROBLEM.md` |
| `two-sessions-toy` | Two sessions on one run: a lead and a wing, on a toy regression problem. | `state/wings/`, `context/digest-r1.md` |
| `toy-first-run` | The first live run of an earlier build, on the toy regression problem, certified. | `reports/REPORT.md` |
| `toy-ladder-independent-agents` | Eight independent agents on the same toy problem, the comparison pool of the equal-budget ladder. The swarm did not beat one of them (level 0). The recorded `ladder.json` predates the check of whether the independent agents can be told apart from each other. Run on copies afterwards, the ladder found the eight `unclear` on the vault and the pool check found them `apart` on the last confirmation slice: `regrade/` in that folder holds both outputs. | `../toy-first-run/reports/ladder.json` |
| `coinvest-three-arm-test` | Twelve independent agents on the co-investment example, no swarm: four charged with a distant field and a reader's notes on it, four with an angle of the problem's own field and notes, four with nothing. On fresh worlds from the example's generator the three arms ended level (mean gains 0.0233, 0.0234 and 0.0236, against 0.0250 for the reference solution), all twelve were one line by the kit's measure, and the pool check called them `level`. The design was written down before the run. | its `README.md`, `PREREGISTRATION.md`, `analysis/readouts.txt` |

These runs were made by agents of one model on small or synthetic problems. They show that the
machinery works and what it does; they are not evidence that a swarm beats independent agents.

Each run folder has a `.host/` directory with the host's own records of that run. On the machine
that made the run it also holds the run's two key files, `token` and `seat_secret`; those are
not in the repository. They open nothing but that finished run. Do not copy a `.host/` folder
into a run you care about.

Two of these runs did web research: `finance-research-and-plan` and `trend-following-question`.
The papers, pages and data sets their agents downloaded are other people's work and are not in
the repository either. From those agents' working folders only their own notebooks and scripts
are kept, so the scripts that read a downloaded file will not run from a clone. The sources
themselves are cited in the messages on the blackboard. In `finance-different-starts` web
research was off, but the synthesist still ran three web searches; it downloaded nothing. In
`coinvest-three-arm-test` eight readers used the web before the twelve agents started; what
they downloaded was never in that folder, the eight note files they wrote are, and the twelve
agents were told to use no web tools (their transcripts show that none loaded or used one).
