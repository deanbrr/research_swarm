# Swarm command reference

Every command prints one JSON document. A failure is a JSON object with an
`error` key (exit status 2) that says what to fix; read it, fix it, retry.

Your prompt gives you a prefix, written `SW` below. It looks like

    uv run "<kit>/scripts/swarm.py" --run "<run_dir>"

Use it verbatim, with the quotes, from either Bash or PowerShell.

**Your seat key.** If the prefix you were given contains `--key <...>`, that is your seat key.
It proves which seat you are: the host refuses your seat id without it and refuses any other
seat id with it. Use the prefix exactly as given in every command, and never copy the key into a
message, a file or a summary.

## Your workspace

    SW seat --seat A.1

Returns your persistent working directory and the path of your `NOTEBOOK.md`.
Create all your files there. The notebook is how the next agent in your seat
(next stage, next round) knows what you tried: keep it current.

## Scoring a candidate (the only way to get a score)

    SW lint --candidate <path>
    SW eval --candidate <path> --split <dev split> --seat A.1 --round 2 --stage r2e1
    SW eval --candidate <path> --split <selection split> --seat A.1 --round 2 --stage r2e1

* The **dev** split returns the exact score, its standard error, all metrics
  and diagnostics, and a file with per-unit scores. Use it freely.
* The **selection** split returns a coarse (bucketed) score and one bit:
  `feedback.beats_incumbent_by_one_paired_se`. You get only a few selection
  looks per stage (the reply tells you how many remain), and the host also
  counts them per round whatever stage label you pass. Bring finalists only.
* On the dev split the reply also carries `champion_correlation`: how closely
  your candidate's per-unit scores track the current champion's, and
  `behaviour_twins`: earlier candidates that behave almost identically.
* `valid: false` means the candidate was rejected: read `error`,
  `policy_violations` and `stderr_tail`.
* `health.ok: false` means a health gate is violated. Such a candidate can
  never be released, however high its score.
* Candidates must be pure functions of the data the evaluator hands them: no
  file, network or interpreter access. `lint` tells you before you spend a run.
* The reply's `id` (e.g. `E000123`) is what you cite as evidence.

## The blackboard

In the **first stage of a round** (stage id `r<round>e1`) you draft without
your peers: the host leaves this round's messages by other exploring seats out
of your searches and refuses to show them to you. Scouts' evidence, the
director's charters, digests and everything from earlier rounds stay visible.
If you post something a peer has also found this round, the host stores yours
as an independent replication; that is a result, not a mistake.

Find out what is already known (free; returns compact headers):

    SW bb search --q "transaction cost sensitivity" --seat A.1
    SW bb search --q "..." --channel A --round 2 --not-mine --seat A.1
    SW bb search --q "..." --seat A.1 --kind dead_end,fact --status verified
    SW bb search --q "..." --seat A.1 --include-open          (also conjectures and questions)

Every lookup is made under your seat id (`--seat`); the host needs it to log what you were shown and,
in a blind stage, to know what to withhold. If your prefix carries `--stage`, do not add one yourself.

Read messages in full (logged; each seat has a reading budget per stage, so
choose from the headers; re-reads and your own messages are free):

    SW bb read --ids M000012,M000015 --seat A.1 --stage r2e2

Publish evidence. Write the message as a JSON file, then:

    SW bb post --file <message.json>
    SW bb kinds                      (the kinds and what must back each)

The host validates every message and rejects it, with reasons, if a
reference does not exist, the backing is missing, or it duplicates an
existing message. Nothing is written when a message is rejected.

### Message fields

| field | meaning |
|---|---|
| `kind` | `result`, `fact`, `dead_end`, `method`, `source`, `conjecture`, `question` (and `verdict`, `digest`, `charter` for the roles that own them) |
| `author` | your seat or role id, e.g. `A.1` |
| `round` | the current round number |
| `subtask` | the question this answers, phrased the way a later searcher would phrase it (max 300 chars) |
| `result` | the finding itself, with its numbers (max 2400 chars) |
| `rationale` | short; must name every reference id and say what it contributes |
| `refs` | ids this builds on: `M…` messages, `E…` evaluations, `file:<path>`, URLs |
| `evidence` | what backs the claim (see below) |
| `confidence` | probability the claim is true; required for `conjecture` |
| `tags` | optional keywords |

### What must back each kind

* `result`: `"evidence": {"eval_id": "E000123"}`, an evaluation **you** requested
  (to build on another seat's result, reference its message). The host copies
  the score from the ledger; you cannot state a score yourself.
* `fact`: `{"eval_id": ...}`, or `{"artifact": "<path to output file>", "command": "<how to regenerate it>",
  "quotes": ["<exact line of the artifact holding your number>"]}`, or a reference to the message it is
  derived from. When a fact rests on an output file you must quote it: one to eight exact passages
  (6-300 characters) of the artifact, each starting and ending on a whole word or number (a quote that
  drops a minus sign or an exponent is rejected). The artifact must be a text file inside this run's
  directory, normally in your seat directory. The host checks that every quote is verbatim; it does not
  re-run your command, a reviewer may. Save your script's output as text and copy the lines that carry
  the numbers.
* `dead_end`: `{"eval_id": ...}` or `{"artifact": ..., "quotes": [...]}` showing that it failed.
* `method`: `{"artifact": "<path to reusable code>"}`.
* `source`: `{"url": "https://…", "quote": "<verbatim passage, 30+ chars>"}`.
* `conjecture`, `question`: no evidence; excluded from default searches.
* `verdict` (reviewers): `refuted` needs `evidence.eval_id`, an evaluation of your own that shows the
  failure, or an output file with quotes. To withdraw a verdict you posted, post a new verdict on the
  same target with `"supersedes": ["<id of your earlier verdict>"]`; nothing else lifts it.
* Only the author of a message may supersede it (`"supersedes": ["M..."]`), and only with a `result`,
  `fact`, `dead_end`, `method` or `source`. A refuted message stays refuted.

### Examples

A result:

```json
{"kind": "result", "author": "A.1", "round": 2,
 "subtask": "Does volatility scaling improve the 12-1 momentum signal net of costs?",
 "result": "Vol-scaled 12-1 momentum, monthly rebalance, beats unscaled on the selection split; turnover unchanged.",
 "rationale": "Scored as E000123. Extends M000041 (unscaled baseline) by scaling positions to 10% target vol.",
 "refs": ["E000123", "M000041"], "evidence": {"eval_id": "E000123"}, "tags": ["momentum", "vol-scaling"]}
```

A dead end:

```json
{"kind": "dead_end", "author": "B.2", "round": 2,
 "subtask": "Does adding the 5-day reversal feature help the cross-sectional ranker?",
 "result": "No. Dev score falls from 0.41 to 0.33 and turnover triples; the gain before costs is consumed by costs.",
 "rationale": "E000130 is the run with the feature, E000118 the run without.",
 "refs": ["E000130", "E000118"], "evidence": {"eval_id": "E000130"}}
```

A fact backed by an artifact:

```json
{"kind": "fact", "author": "C.1", "round": 1,
 "subtask": "How autocorrelated are daily returns in the dev split?",
 "result": "Lag-1 autocorrelation of the equal-weight return is -0.06 (95% CI -0.10, -0.02); lags 2-10 are inside the band.",
 "rationale": "Computed by acf.py; output in acf.txt.",
 "evidence": {"artifact": "groups/C/seat-1/acf.txt", "command": "uv run groups/C/seat-1/acf.py",
              "quotes": ["lag 1: -0.0612  ci95 [-0.10, -0.02]"]}}
```

A conjecture:

```json
{"kind": "conjecture", "author": "A.2", "round": 2,
 "subtask": "Is the momentum signal concentrated in high-volatility regimes?",
 "result": "Untested: the dev equity curve looks flat in calm periods.",
 "rationale": "Visual impression only.", "confidence": 0.35}
```

## Provenance and state

    SW bb thread --id M000040 --seat A.1         everything upstream of a message
    SW bb find --cand <candidate id> --seat A.1  the messages that report a given candidate (or --eval E000123)
    SW ledger evals --seat A.1       your own recent evaluations (other seats' work reaches you through the blackboard)
    SW state                         run status (champion, slices left, counts)
