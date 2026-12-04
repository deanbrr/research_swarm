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

## Pace

Your conversation is cached for about five minutes. The clock starts when one of your responses
begins, and your next response must begin before it runs out: the thinking, the writing and the
commands of one response all come out of the same five minutes. Miss it and your whole context is
paid for again: in a recorded run this happened five times, at about 100,000 to 340,000 tokens
each. Nearly every step takes seconds and needs no care. Two kinds run long:

* **No command waits more than two minutes in the foreground.** Leave a command's time limit at
  its default of two minutes; never raise it, however quick you expect the command to be. A
  command still running at its limit is not lost: the shell tool moves it to the background,
  where it keeps running, and its reply names the file its output goes to and an id to stop it
  by. (If the reply says the command was stopped instead, start it again in the background.) A
  command you already know to be slow you start in the background yourself, with its output in a
  file in your seat directory. Never start a second copy of a command that is still running.
  While it runs, do other short work if you have any. If you have none, look in on it about
  every two minutes, even where the tool says it will notify you: a response every few minutes
  is what keeps your cache. A look-in that waits is a loop that tests for the result every few
  seconds and ends by itself inside two minutes; a bare `sleep 60` is refused. Do not look more
  often: every look re-reads your whole context, and a few dozen of them cost as much as the
  miss they avoid. Before you return, every job you started has finished or you have stopped it,
  and your summary names any you stopped: a job still running when you return is killed, and a
  selection look it took is spent.
* **Write as you read, and decide from what you wrote.** Three of the five were single responses
  of more than six minutes, nearly all of it thinking, each straight after a long read (a
  round's messages, a whole board, every input at once) and before anything had been written.
  When you have taken in one batch (a file, a dozen messages, one scout's sources), put what you
  take from it in your notebook before you open the next. Then settle your plan from those notes
  one part at a time, and write down what you decided before you begin the next part. What is
  written down also survives a dropped connection. A file that other agents read goes to its
  place complete, in one step: draft it in your seat directory first.

The host operator is the exception to all of this: it runs each command in the foreground,
exactly as its task gives it, and lets it finish.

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
  never be released, however high its score, and on the selection split its
  score is not shown. Find the cause on the dev split.
* Candidates must be pure functions of the data the evaluator hands them: no
  file, network or interpreter access. `lint` tells you before you spend a run.
* The reply's `id` (e.g. `E000123`) is what you cite as evidence.
* An evaluation is a command like any other under "Pace" above: leave its time
  limit at the default, and never start it again while it is still running.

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

`state` names the incumbent's scores in two places. `champion.dev_score` is its exact score on
the dev split, the number your own dev scores compare with (`champion.dev_eval` is the
evaluation that holds its per-unit scores; both are null while nobody has scored the incumbent
there). The scores under `selection_feedback` are on the split named there, as a seat is shown
them: coarse when `step` is above 0. "Public" in their names means what a seat is shown, not the
public data. In most problems that split is the selection split; in a problem that uses one
split for both, such as facility-location, they are dev scores again. Its `note` says which.
