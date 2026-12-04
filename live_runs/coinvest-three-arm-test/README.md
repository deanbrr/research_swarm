# Three-arm test on coinvest-screen: does charging agents with another field help?

Twelve independent agents on the `coinvest-screen` example, each alone in a run of its own, made
on 2026-12-04 with the kit at commit 0f0e845. No swarm was run. The question, the arms, the
read-outs and what would count were written down before any agent started: `PREREGISTRATION.md`.
It was not committed or hashed before the run, so that it came first rests on the record-keeper's
word. One sentence of it (read-out 4) was added while the research pass ran, before any building
agent started, and says so.

**Result: not shown.** Agents charged with a distant field ended with finalists no better, and no
more usefully different, than agents charged with an angle of the problem's own field or with
nothing.

## What was compared

| arm | agents | given beyond the plain brief |
|---|---|---|
| far field | 01, 04, 07, 10 | one field outside finance and economics, and a reader's notes on it |
| home field | 02, 05, 08, 11 | one angle inside finance and economics, and a reader's notes on it |
| no assignment | 03, 06, 09, 12 | nothing |

Two planning agents that saw the problem folder and nothing else chose the four fields and the
four angles. One reader per share then wrote a note file from the web (`notes/`), all to one
protocol and one form. The twelve building agents got the brief the ladder workflow gives an
independent agent, about 12 dev-split experiments each, and were told to use no web tools; their
transcripts show that none loaded or used one. Every agent ran at the same effort. Their brief
differs from the ladder workflow's in two places `PREREGISTRATION.md` does not list: its
isolation sentence adds "and open nothing else on this machine", and only the agents given notes
were asked to name the headings of the notes their finalist uses.

The agents worked from a copy of the kit's `scripts/` and `roles/` and a copy of the example's
`problem/` folder, so the answer key, the generator and the test candidates were not in the
folder they worked from. Every tool call and every script the agents wrote was searched
afterwards for those files, the sealed data, other agents' runs and web tools: nothing
(`analysis/pool_audit.json`). A script that walked folders without naming them would not show in
such a search.

## What came out

Gain is the improvement in score over the incumbent, averaged over 96 freshly generated worlds
(the package's own generator, seeds 9000 to 9095). "Long history" is the read-out that was
planned: the three confirmation slices, with about 1,000 to 2,500 past outcomes known. "Short
history" was added after the main result was seen: the dev split of the same fresh worlds, with
17 to about 370 outcomes known.

| arm | charged with | long history | share of `good.py` | short history |
|---|---|---|---|---|
| far | clinical-trial statistics: borrowing historical evidence | 0.0239 | 96% | 0.0209 |
| far | livestock breeding: genetic evaluation | 0.0243 | 97% | 0.0231 |
| far | weather and climate forecast verification | 0.0235 | 94% | 0.0209 |
| far | health-record informatics: informative missingness | 0.0215 | 86% | 0.0205 |
| home | deal terms and sponsor record in buyouts | 0.0220 | 88% | 0.0229 |
| home | co-investment selection, sponsor stakes and conduct | 0.0243 | 97% | 0.0256 |
| home | credit-risk practice for few, slow outcomes | 0.0242 | 97% | 0.0241 |
| home | published predictors versus the historical average | 0.0230 | 92% | 0.0225 |
| none | | 0.0238 | 95% | 0.0229 |
| none | | 0.0242 | 97% | 0.0250 |
| none | | 0.0242 | 97% | 0.0247 |
| none | | 0.0223 | 89% | 0.0229 |
| | `good.py`, the package's reference solution | 0.0250 | 100% | 0.0239 |
| | everything that can be known at the decision | 0.0308 | | 0.0356 |

| | far | home | none |
|---|---|---|---|
| mean of four, long history | 0.0233 | 0.0234 | 0.0236 |
| best of four, picked on the world's selection split | 0.0238 | 0.0236 | 0.0239 |
| equal-weight blend of four | 0.0242 | 0.0243 | 0.0242 |
| mean of four, short history | 0.0213 | 0.0238 | 0.0239 |
| how alike within the arm (the kit's measure on the dev split; 0.8 and above is one line) | 0.89 | 0.95 | 0.96 |

- Long history: no arm is separated from another (exact permutation test over the agents,
  p 0.63 to 0.97), and no merged outcome differs between arms by more than 0.0002. The bar
  written down beforehand was 0.002, or all four of one arm above all four of another.
- Short history: the far-field arm is behind by 0.0025 and three of its four finalists are the
  three weakest of the twelve (exact p 0.09). This look was not planned, so it is a pointer and
  no more. It points against the idea.
- All twelve finalists are one line by the kit's measure. The kit's pool check, run once on the
  twelve, said `level` (`pool/pool.json`); on the fresh worlds it would have said `apart` in 7%
  of them, although the true gap between the best and the weakest finalist is 0.0028. The
  check's printed reading says the agents "were all given one brief"; these twelve were given
  three, which is a use the check was not written for.

## What else it showed

- All four far-field agents built on their notes and dropped the parts that failed their own
  checks. The breeding agent modelled the size of the outcome (the multiple) in place of the
  yes/no loss and dropped the sponsor effect, the "sire" of its field, because 570 outcomes
  could not show it. Their notebooks are in `pool/agent-*/groups/I/seat-*/NOTEBOOK.md`.
- The same ideas turned up without the charge. All twelve ended with one kind of model: the
  problem's research notes as starting beliefs, corrected by outcomes every quarter. The agents
  with no assignment weighed the notes by sample and design unprompted, and one of them
  modelled the multiple.
- What separated finalists was ordinary judgement. Three agents, one in each arm, dropped the
  note on a deal's share of its fund because the public table did not confirm it; the note is
  true, and dropping it cost about 0.002. Pooling leverage across sectors and damping cost less.
- No finalist used differences between sponsors, which are worth another 0.0055 (the gap
  between the two bounds computed by `analysis/score_pool.py`).

## Limits

Four agents per arm, one synthetic problem whose planted structure is conventional, one draw
of fields, one reader per field, agents of one model. The best finalists were about 0.001 below
what can be known without sponsor effects (0.0243 against 0.0253), so this problem could not
have shown another field changing the form of the solution. The home-field notes carry findings
from real markets, some of which do not hold in this synthetic world. Several sources in the
notes were read through public text-extraction services, as machine-converted text or as
abstracts only (the readers say which in `analysis/research_pass_result.json`), so some figures
in the notes may carry extraction errors.

## Cost

From the agents' transcripts (`analysis/*_tokens.json`): the research pass (10 agents, 51
minutes) wrote 1.41 million output tokens and 6.15 million tokens into the prompt cache, and
read 54.8 million from it; the twelve builders (44 minutes) wrote 1.90 million output tokens and
2.88 million into the cache, and read 99.6 million from it. Uncached input was under 2,000
tokens. The workflow tool itself reported 3.70 and 3.17 million for the two passes; it does not
say what it counts.

## What is here

| path | what it is |
|---|---|
| `PREREGISTRATION.md` | the design and the rules, written before the run |
| `notes/` | the eight note files; `far-1` to `far-4` went to agents 01, 04, 07, 10 and `home-1` to `home-4` to agents 02, 05, 08, 11 |
| `pool/agent-01` to `agent-12` | the twelve runs; each agent's notebook, scripts and candidates are under `groups/I/` |
| `pool/pool.json`, `pool/.pool/` | the pool check's verdict and the run it scored the finalists in |
| `workflows/` | the two scripts that launched the research pass and the builders; each takes the experiment folder as `args.experiment` (as launched, the folder was written into the script) |
| `analysis/readouts.txt` | every table, printed |
| `analysis/readouts.json`, `dev_readout.json`, `pool_check.json` | the numbers behind them |
| `analysis/score_pool.py`, `dev_readout.py`, `print_readouts.py` | the scoring |
| `analysis/research_pass_result.json`, `pool_result.json` | what the planners, readers and builders returned |
| `analysis/*_audit.json`, `*_tokens.json` | what each agent touched and used, from its transcript |

To print the tables again, and to score again (run from this folder; the second command takes
about twenty minutes on 16 processes and writes the fresh worlds to `analysis/worlds/`):

    uv run --no-project --python 3.12 python -B analysis/print_readouts.py
    uv run --no-project --python 3.12 --with numpy --with scipy python -B analysis/score_pool.py --worlds 96 --jobs 16
    uv run --no-project --python 3.12 --with numpy --with scipy python -B analysis/dev_readout.py --worlds 96 --jobs 16

Not here: the agents' transcripts (so `audit_transcripts.py` and `token_use.py` cannot be run
again; what they printed is kept), anything the readers downloaded, the scores of the fresh
worlds, the copies of the kit and of the problem folder the agents worked from (the same as
`swarm-research/scripts`, `swarm-research/roles` and `swarm-research/examples/coinvest-screen/problem` at that
commit), and each run's key file.

No path of the machine that made the run is in this folder. Each absolute path was replaced by
a placeholder: `<record>` for this folder, `<problem>` for the copy of the example's `problem/`
folder the agents worked from, `<kit>` for the copy of the kit, `<local app data>` for that
machine's local application-data folder. The hashes that cover the rewritten files were
recomputed with the kit's own functions (each run's contract pin under `.host/`, its contract's
own hash in `contract.json` and `run.json`, and the evidence hash of one message, whose eight
quoted lines were checked to be in its file still), so the kit reads these runs as it did before.
Candidate snapshots and the runs' evaluators held no machine path and are unchanged. Agent
scripts that name a folder by a placeholder do not run as they are.

Two things about the kit came out of this run and were changed afterwards. `state` named no dev
score for the incumbent, and eight of the twelve agents first wrote its coarse selection score
down as one; it now gives `champion.dev_score`. And the independent agents' brief let them read
"the kit", which for a shipped example includes its answer key; the role cards and the
workflows' briefs now say what of the kit and of the problem's folder may be read.
