# The problem contract

A contract fixes, as data, what "solved" means before the swarm starts. `swarm init` validates it,
copies the evaluator it names into the run and hashes both. From then on the host refuses to
score anything if the evaluator's bytes change, and every command that reads the frozen contract
refuses to run if that file was edited. An agent that works through the kit cannot move the
goalposts; a process that rewrites the host's own files can (see "What the host does not check").

A problem is a folder:

```
my-problem/
  contract.json        this file
  PROBLEM.md           what the swarm is asked to do (no hints)
  CANDIDATE.md         the candidate interface: exact signatures, what is allowed
  evaluator/           the scoring program (frozen into every run)
  baseline/            the naive incumbent every challenger must beat
  data/public/         what agents may read directly (the dev split)
  data/sealed/         everything else (reached only through the evaluator)
```

Paths in the contract are relative to the contract's folder.

## Fields

```json
{
  "name": "finance-signal",
  "domain": "finance",
  "regime": "statistical",
  "problem_statement": "PROBLEM.md",

  "objective": {"metric": "net annualised Sharpe", "aggregate": "sharpe", "periods_per_year": 252,
                "description": "after costs, dollar neutral"},

  "candidate": {"kind": "python_file", "entry": "strategy.py", "interface_doc": "CANDIDATE.md",
                "max_bytes": 2000000,
                "policy": {"lint": true, "allowed_imports": ["numpy", "scipy", "math"]}},

  "evaluator": {"dir": "evaluator", "timeout_s": 900, "deterministic": true,
                "command": ["{python}", "{evaluator_dir}/evaluate.py", "--candidate", "{candidate}",
                            "--split", "{split}", "--out", "{out}",
                            "--public", "{public_dir}", "--sealed", "{sealed_dir}"]},

  "data": {"public_dir": "data/public", "sealed_dir": "data/sealed", "manifest": "data/manifest.json"},

  "splits": {"dev": "train", "selection": "selection",
             "confirm": ["confirm_1", "confirm_2", "confirm_3"],
             "vault": "vault", "aux": [], "placebo": ["placebo"]},

  "placebo": {"reference": "baseline/flat.py", "z": 2.326},

  "gate": {"aggregate": "sharpe", "se": "ewc", "z": 1.645, "min_effect": 0.0, "max_challengers": 1,
           "alpha_schedule": "fixed", "reuse": "fresh", "require_wilcoxon": false,
           "min_shared_units": 1.0},

  "selection_feedback": {"mechanism": "bucket", "step_se": 1.0, "budget_per_stage": 2,
                         "max_stages_per_round": 4},

  "health": [{"metric": "turnover", "op": "<=", "value": 0.5, "why": "above this the cost model is not credible"},
             {"metric": "active_fraction", "op": ">=", "value": 0.8, "why": "a strategy may not win by not trading"}],

  "baseline": {"path": "baseline/strategy.py"},
  "verification": {"profile": "finance", "options": {}},
  "defaults": {"groups": 3, "seats": 2, "rounds": 3}
}
```

| field | meaning |
|---|---|
| `domain` | `finance`, `optimization`, `predictive` or `general`. Chooses the skeptics' lenses and the certificate's domain statistics. |
| `regime` | `statistical`, `exact` or `judgment` (see below). |
| `objective.aggregate` | How the headline score is computed from per-unit scores: `mean`, `sum`, `median`, `sharpe` (annualised with `periods_per_year`), `neg_rmse` (units are negative squared errors), or `exact` (trust the evaluator's score; exact regime). The host recomputes the score itself and uses its own value. |
| `candidate.kind` | `python_file`, `python_dir`, or `json_solution` (data only, never executed). Python candidates are linted. |
| `candidate.policy` | `lint` (default true), `allowed_imports` (default: a numerical stack), `extra_banned_names`, `extra_banned_attrs`, `allow_attrs`. |
| `evaluator.command` | Argv template. Placeholders: `{candidate}`, `{split}`, `{out}`, `{evaluator_dir}`, `{public_dir}`, `{sealed_dir}`, `{run_dir}`, `{workdir}`, `{contract_dir}`, `{python}` (the interpreter running the kit; it has numpy and scipy). Use `uv run {evaluator_dir}/evaluate.py ...` with a PEP 723 header if the evaluator needs other packages. |
| `evaluator.deterministic` | Default true. `init` then scores the baseline twice on the dev split and refuses to create the run if the two scores differ; the error says how to declare the evaluator non-deterministic. An identical candidate on the same split is answered from the ledger, and a re-execution must return the identical score. With `false` nothing is answered from the ledger, and a re-execution counts as reproduced when it lands within three standard errors of the recorded score. |
| `splits` | Split name by role; in the statistical regime a name may play only one role. `confirm` is a list of fresh slices: each gate that tests a challenger spends one, whether it releases or not (a round in which no challenger qualifies spends none). `aux` are extra open scored splits with no gate. `placebo` are control splits. |
| `placebo.reference` | The candidate nobody can legitimately beat on placebo data (default: the baseline). `z`: how significant a placebo gain must be to refute a candidate (default 2.326, one-sided 1%). |
| `gate.se` | How the standard error of the paired difference is computed. `ewc` (default): equal-weighted cosine long-run variance with a Student-t reference, for time-ordered units. The host estimates the lag-1 autocorrelation of the series it tests, uses fewer cosine terms than the rule of thumb floor(0.4 n^(2/3)) when that is high, and corrects the variance for the shortfall that remains. It does not refuse a slice that is too short for its persistence: the standard error then becomes so large that only an overwhelming gain passes. `iid`: independent units, t(n-1). `cluster`: units in independent groups (the evaluator returns `unit_clusters`), t(G-1); it needs at least eight clusters (with fewer no test is run and nothing is released) and is not available with the `sharpe` aggregate (such a contract is rejected). `init` stops if the evaluator returns no `unit_clusters` for the baseline. `bootstrap`: paired block bootstrap, with the block length sized from the same autocorrelation estimate; when even the longest block it allows (a quarter of the slice) would lose more than half the variance, no test is run and nothing is released. `hac`: textbook Newey-West with a normal reference, kept for comparison only: it releases too often on autocorrelated data. For the `median` and `neg_rmse` aggregates the gate uses the bootstrap whatever `se` says. Under every method a slice of fewer than 8 units releases nothing. The measured release rates under no true gain, and the two cases `ewc` does not handle well, are in "How often the gate releases by chance". |
| `gate.ewc_dof`, `gate.block` | Optional. A fixed number of cosine terms for `ewc`, or a fixed block length for `bootstrap`. A fixed value is used as given: no allowance for persistence, no correction, no refusal. Set `ewc_dof` when you know that the dependence between units has a short, fixed reach which a lag-1 autocorrelation overstates, above all for overlapping units (7-day forecasts from daily origins). The demand-forecast example sets `"ewc_dof": 6`. |
| `gate.z` | Release threshold, stated in standard errors (1.645 = one-sided 5%). The decision is taken on the p-value from the statistic's own reference distribution, so on a short slice the same 5% requires a somewhat larger multiple. |
| `gate.min_effect` | The smallest gain that is released (default 0): the challenger's gain on the slice must be larger than this as well as significant. Set it when a candidate can be a little ahead on most slices and far behind on a few, as with scores that turn on rare events: the test alone releases such a candidate often (the third case under "How often the gate releases by chance"). The placebo control does not use it. |
| `gate.alpha_schedule` | `fixed`: every gate tests at `z`. `spending`: the r-th gate tests at alpha x 6/(pi^2 r^2), so that all releases of a run together are valid at alpha. |
| `gate.reuse` | `fresh` (default): one new slice per gate; a spent slice's statistics are published. `alpha_spending`: a single confirmation slice, reused; it requires `gate.max_gates`. Each gate tests at alpha divided by `gate.max_gates` (Bonferroni), and a gate beyond that many is refused (`no_slice`). Because the slice will be tested again, the gate's reply, the public gate record and the blackboard announcement carry the decision, the rule and the threshold, and no statistics; those stay with the host until certification. `state` reports the planned gates that remain as `splits.confirm_left`. Use only when data cannot support several slices. |
| `gate.max_gates` | The number of gates planned on a reused slice. Required with `reuse: alpha_spending`: a contract that leaves it out is rejected. The contract is frozen at `init`, so the loop's `rounds` argument does not change it: set it to the number of gates you will actually run. |
| `gate.min_shared_units` | The share of units that two candidates must have in common to be compared, between 0.5 and 1.0. Default 1.0: challenger and incumbent must be scored on exactly the same units, so a candidate cannot improve its comparison by returning no score for its worst units. The host applies it when it scores a candidate on a split where the baseline has been scored (`init` scores the baseline on the dev and selection splits): a candidate scored on other units than the baseline there gets the hard health violation `units_scored` and is never a finalist. A challenger that cannot be paired with the incumbent on the confirmation slice is recorded as `invalid`: the slice is spent and the candidate has had its attempt. Lower the share only for an evaluator that legitimately drops units. |
| `gate.require_wilcoxon` | Also require a one-sided Wilcoxon signed-rank test to agree, so a few units cannot carry the mean. Sensible when units are instances. |
| `gate.max_challengers` | Challengers per gate (default 1). With more, Holm's correction is applied on the shared slice. |
| `selection_feedback` | What the swarm learns from the selection split. `bucket`: the score rounded to a grid of `step_se` standard errors of the incumbent, plus one bit (does it beat the incumbent by one paired standard error?). The grid starts at the baseline's standard error and is re-anchored on each released champion, so it stays about as fine as the differences that still matter. That standard error of a single score follows `gate.se` for a `mean` or `sum` aggregate: cluster-robust under `cluster` (with at least eight clusters, the number the gate needs to run a test; independent units below that), Newey-West under `ewc` and `hac`, independent units otherwise. For `median` it is that of the mean times sqrt(pi/2) (the ratio for normal units), for `neg_rmse` the delta method on the mean squared error, and for `sharpe` the Lo-Mertens formula, which takes periods as independent whatever `gate.se` says. `min_step` (default 0) is a floor on the step. When the baseline's selection score has no standard error (fewer than 8 units, or no spread) and `min_step` is 0, `init` stops: a step of 0 would show seats exact scores. The vault's 95% interval for the champion's score is built from the same standard error, with the multiple read from Student-t on G-1 degrees of freedom when it came from G clusters, and 1.96 otherwise. `ladder`: a new value only when the run's best is beaten by more than a step. `raw`: exact (exact regime). `budget_per_stage` (default 2; 0 switches the budget off): the distinct candidates a seat may bring to the selection split per stage. Stage labels come from the caller, so a second bound is counted on the host's clock: at most `budget_per_stage` x `max_stages_per_round` (default 4) distinct candidates per seat between two round closes, whatever labels are used (a round is closed by its gate decision or by `round save`). A look is reserved under a lock before the evaluator runs, so looks launched together cannot exceed either bound. The exact selection scores stay with the host, which uses them to rank finalists and choose the challenger; seats see only the coarse value and a finalist's rank. |
| `health` | Limits on evaluator metrics: `{metric, op, value, why}`. `metric`, `op` (`<=`, `>=`, `<`, `>`, `==`, `!=`) and `value` are required, and `value` must be a number for the four ordering operators. `"hard": false` makes a rule a warning; `"required": false` allows the metric to be absent. A candidate that violates a hard limit is never released, and a hard violation on the vault makes the certificate `unconfirmed`. A missing required metric, or a metric that is not a number where the rule needs one, is a violation. |
| `baseline.path` | The naive incumbent. `init` scores it on the dev split and on the selection split and fails if it is invalid on either. |
| `verification.profile` | `finance`, `predictive`, `optimization`; defaults to `domain`. `options.horizon`: the forecast horizon of the certificate's Diebold-Mariano test, counted in scored units and not in calendar time. The test allows for autocorrelation of the per-unit differences up to lag `horizon` - 1, so the value is the number of consecutive units whose targets overlap: 1 (the default) when no target belongs to two units, as for four-week forecasts scored from origins four weeks apart, and 7 for seven-day forecasts scored from every daily origin (the demand-forecast example). `options.sense` (`min` or `max` for optimization). |
| `defaults` | `groups`, `seats`, `rounds`. Informational: `state` shows them, and neither the host nor the loop acts on them (the loop takes its scale from its own presets and arguments). |
| `blackboard` | `read_budget_per_stage` (default 12): full reads of other seats' messages per seat per stage; coordination roles are not capped. `decay` (default 0.9): per-round decay of the citation weight that ranks search results. |

## Regimes

**statistical** - quality is estimated on finite data. Requires `splits.selection`, at least one
`confirm` slice and a `vault`. Selection feedback is rationed, releases are decided on fresh
slices by a paired test, and the vault is opened once at the end.

**exact** - a program checks a candidate completely. `dev` and `selection` may name the same
split; there are no confirmation slices and no vault. A challenger is released when the
independent checker accepts it and its objective is strictly better. Set `objective.aggregate`
to `exact` and `selection_feedback.mechanism` to `raw`.

**judgment** - no evaluator. Only `name` and `problem_statement` are needed. The swarm organises
and attacks evidence; nothing is gated or certified.

## The evaluator's output

One JSON object written to `{out}`:

```json
{"valid": true, "error": null,
 "score": 0.84,
 "unit_ids": ["2019-01-02", "2019-01-03"],
 "unit_scores": [0.0012, -0.0021],
 "unit_clusters": ["2019-01", "2019-01"],
 "metrics": {"turnover": 0.31, "active_fraction": 0.97, "max_drawdown": 0.11},
 "diagnostics": {"by_year": {"2019": 0.9}}}
```

- `score` is **higher is better**. Negate losses.
- `unit_scores` are the per-unit contributions the paired gate tests on. Required in the
  statistical regime. `unit_ids` let the host pair a challenger with the incumbent; they must be
  unique, and the same for every candidate on a given split. The baseline's first evaluation on
  a split defines that split's units; a candidate scored on other units gets the hard health
  violation `units_scored` (see `gate.min_shared_units`). An evaluator should still mark a
  candidate that skips units invalid, or score the skipped units as the worst outcome.
- `metrics` feed the health rules. `diagnostics` are shown only on open splits.
- On failure write `{"valid": false, "error": "<short reason>"}`.
- The host makes an evaluation invalid, with a stated reason, when `unit_ids` repeat, when the
  score or a unit score is not a finite JSON number, or when the objective is undefined for the
  unit scores (a Sharpe ratio of a constant series). The call is recorded in the ledger either way.

What the caller is told depends on the split's role:

| role | score | metrics | diagnostics | per-unit scores | who may call |
|---|---|---|---|---|---|
| dev, aux | exact, with standard error | all | yes | yes (file) | any seat, with its key; unlimited |
| selection | coarse; none when a hard health rule fails | health pass/fail and the rule that failed | no | no | any seat, with its key; within the look budget |
| confirm | none | health pass/fail and the rule that failed | no | no | the gate (and the pool check, for the last slice, in a run of its own: "Designing the slices") |
| vault | none until certification | no | no | no | certification, once |
| placebo | none | no | no | no | `verify` and `certify` |

A selection score is not shown for a candidate that violates a hard health rule: such a candidate
cannot be released, and a candidate that answers a few chosen units and declines the rest would have
a score that reads the outcomes of those units. How long an evaluation took (`runtime_s`) is in
the reply and the public record for dev and aux splits only; the host keeps it for the others (the
ledger's time stamps still show it to about a second; see "What the host does not check").

`swarm eval` only ever scores for exploration: on a confirmation slice, the vault or a placebo
split it is refused, and the refusal is logged. One command scores a candidate on any split and
returns the exact score: `swarm probe`, a host command for testing an evaluator while a problem
is being framed. Once it has scored a held-out split, the run can never be certified (see below).

Raw held-out scores and per-unit series are kept under `<run>/.host/`, which agents must not read.
That separation is procedural, not cryptographic. The audit log (`swarm ledger sealed`) records
what goes through the host: every host command, granted or refused, with how it was
authenticated (a refused one is recorded with the seat whose key came with it when the run has
seen that seat, and with `?` otherwise); every request to evaluate a
held-out split; every rejected attempt to cite a file under `.host/` as evidence; every issue of
the host token. The certificate reports it. The log has no entry for a seat command refused for
a wrong seat key, and it cannot see a process that opens the files directly. For work that needs real isolation, run the
evaluator as a service on another machine or account.

## What the host checks on its own

- **The frozen contract.** `init` copies the contract and the evaluator into the run and records
  their hashes. Every later command that reads the contract re-checks it against the host's
  record and refuses to run if it was edited (a split relabelled, a threshold loosened, a health
  rule dropped). That is every command that scores, posts, searches, gates, verifies, certifies
  or reports; `key`, `token`, `seat`, `credit`, `round list`, `stats` and `selftest` do not read
  the contract and still answer. Every evaluation first re-hashes the frozen evaluator and is
  refused if it changed.
- **A run has a directory of its own.** `init` needs a new or empty directory, never the problem
  directory. An `init` that fails (an invalid baseline, a broken evaluator) removes what it
  created, so it can be repeated in the same place.
- **A deterministic evaluator.** Unless the contract says `"deterministic": false`, `init` scores
  the baseline twice on the dev split and refuses an evaluator that returns two different scores.
- **Candidates.** A path is copied into a content-addressed store before it is scored, so the
  thing evaluated is the thing recorded. A candidate may not be, contain or sit inside the run's
  `.host` directory, its ledger, the frozen evaluator or the sealed data directory, and
  `candidate.max_bytes` (default 2,000,000) applies to every submission. A candidate id is exactly
  12 hexadecimal characters; anything else is read as an evaluation id (`E...`), a result message
  id (`M...`) or a path.
- **Identities.** `init` creates a run with seat keys unless it is given `--no-seat-keys`. The run
  holds one secret, `<run>/.host/seat_secret`. A seat's key is HMAC-SHA256(secret, seat id), cut
  to 24 hexadecimal characters, so knowing one key gives no way to compute another. The host key
  is the key of the seat id `host`. `init` prints `host_key` and `seat_secret` once, does not
  print the host token, and no command prints them again; `state` shows `seat_key_fingerprint`, a
  check value that reveals no key. A key is passed as `--key`, before or after the subcommand.

  A key can be bound to one stage: HMAC-SHA256(secret, "<seat id>@<stage id>"). Such a stage key
  is accepted only together with the stage it was issued for, passed as `--stage` (a global
  option like `--key`). A stage-free key is accepted with any `--stage`, and the stage is then
  the caller's own statement. The blind first stage and the per-stage count of selection looks
  rest on the stage, so exploring seats are given stage keys (`key --seat A.1,A.2 --stage r1e1`)
  and the other roles stage-free ones (`key --seat director,replicator`).

  The role of an id is its first dot-separated part, matched exactly: `skeptic.leakage.M000012`
  is a `skeptic`, `host.verify` is the host, and `directorX` is not the director. The CLI, the
  blackboard, the gate and the certificate all read roles this way.

  In a run with seat keys:

  | needs | commands |
  |---|---|
  | the host key (or the host token, as `--token`) | `verify`, `diversity`, `gate` (including `--preview`), `lead save`, `vault`, `certify`, `ladder`, `probe`, `key`, `token`, `round save` |
  | the key of the seat the command names with `--seat` | `eval`, `seat`, `bb read`, `bb search`, `bb thread`, `bb find` (every board lookup is made as somebody, and the blind-stage rule applies to all four; the host key may run `search`, `thread` and `find` without `--seat`), `ledger evals` (a seat lists its own evaluations; the host key lists all), `bb dump` (role ids only, such as `director`, `consolidator`, `skeptic.*`, `replicator`, `scribe`; exploring seats are refused; the host key needs no `--seat`) |
  | the key of the message's `author` | `bb post` |
  | no key | `state`, `lint`, `credit`, `report`, `stats`, `bb kinds`, `bb stats`, `ledger summary`, `ledger gates`, `ledger sealed`, `round list` |

  A seat therefore cannot spend another seat's selection looks, sign a verdict in a reviewer's
  name or run a host command; a seat that holds only stage keys cannot read ahead of its blind
  stage or relabel its selection looks; and the host key cannot be used to act as a seat. The
  holder of the host key mints the keys and gives each agent only its own. `token`
  still returns the host token to the holder of the host key; nothing in a keyed run needs it, and
  the certificate marks its issue (`warn`). In a run made with `--no-seat-keys` seat ids are taken
  on trust, host commands need the host token, and `token` hands it to whoever asks: such runs
  are for work by hand. Like the sealing of held-out data, keys stop mix-ups and impersonation
  through the kit, not a process that reads `.host/`.
- **Selection looks.** The two bounds of `selection_feedback` are counted by the host per seat,
  on recorded evaluations and reservations, not on what a seat reports.
- **The gate.** Its rules are fixed in code and the same for every caller:
  - *The challenger is chosen by rule.* It is the best finalist, on the exact selection scores
    the host holds, that meets every condition. The host re-executed its selection-split result:
    a standing host verdict with the lens `mechanical` and the verdict `verified` is on that
    message (`verify` posts it; a reviewer's `verified` does not replace it). The result's
    status is `verified`, so no refutation stands against it. It is healthy and beats the
    incumbent. It has not had a confirmation attempt. With `--require-review`, at least one
    reviewer (a verdict author other than the host) marked it `verified`. Only standing verdicts
    count: a verdict that its author, or the host, withdrew with a later verdict on the same
    target that names it in `supersedes` is ignored here and in the certificate. `gate
    --challenger X` does not force a candidate: it restricts the rule to X, which still has to
    qualify. `gate --preview` shows who qualifies and why the others are passed over, and spends
    nothing.
  - *One confirmation attempt per candidate.* A challenger that was tested and not released is
    never offered again, and neither is a behaviour twin of it (per-unit selection scores that
    correlate at 0.995 or more). `gate --auto` passes it over and says why.
  - *One decision per round.* `gate --auto --round r` always closes round r, also when no
    challenger qualified. Asked again for the same round, it returns the recorded decision with
    `already_decided: true` and runs nothing. `round save`, which closes a round that ran no
    gate, cannot overwrite an existing round.
  - *A run is closed by its vault.* Once the vault has been opened, any later gate is refused.
  - *The host's own records decide.* The host keeps its own copy of every gate record and its own
    champion pointer under `.host/`. `context/champion.json` is a copy for agents; editing it
    changes nothing.
- **`probe`.** `swarm probe --candidate X --split S` (host) scores a candidate on any split,
  held-out ones included, and returns the exact score under `host_view`. A probe that scored a
  held-out split (selection, confirm, vault or placebo) marks the run as an acceptance run
  (`acceptance_run` in `state`), and `certify` refuses such a run from then on. A probe of an
  open split (dev, aux), or one that is refused before anything is scored, leaves the run as it
  was. Probe on a scratch run, then create a fresh run for the search.
- **`certify`: what it requires and refuses.** It is refused on a probed run. If the champion is
  still the baseline it reports `no_improvement` and leaves the vault sealed. For a released
  champion it runs the decisive checks first, and leaves the vault sealed if one fails:
  - the evaluator and the data are unchanged; no held-out evaluation was granted to a non-host
    seat, and the vault was not evaluated outside certification and the ladder;
  - the champion follows from the host's records: it is the candidate the host's gate records
    release, the public gate records match the host's copies, and every statistical release
    passes again when recomputed from the stored per-unit series;
  - the champion's snapshot is unmodified, passes the lint, returns its recorded score when run
    again, carries no decisive host refutation, and shows no significant gain on a placebo split.

  Before it re-runs the champion, the placebo control or the vault, it checks the review
  precondition. The vault is opened only for a champion whose result messages carry both:
  - a backed replication: a standing verdict with the lens `replication`, posted by the
    `replicator` seat, whose `evidence.eval_id` is an evaluation the replicator itself requested,
    valid, on an open split (dev or aux), of a candidate that is not the champion's own snapshot;
  - a review: at least one standing reviewer verdict (author `skeptic...`) of `verified` or
    `refuted`. An `inconclusive` verdict is not a review.

  Without them it stops with an error that names what is missing, and nothing has been run.
  `--allow-unreviewed` opens the vault anyway, and the tier is then `supported` at best. Run again
  for the same champion, `certify` reuses the stored vault result and takes no second look.
  The host recomputes the replication: it compares the rebuilt candidate's per-unit scores on
  that split with the champion's (scoring the champion there if it never was). A `verified`
  replication passes the certificate's check only at a correlation of 0.995 or more, and
  `champion_record.replication_checks` in the certificate holds the comparison. The host cannot
  check that the rebuild was made without seeing the champion's code; the check's scope says so.
  The exact regime has no vault, so there `certify` does not stop: it runs the final exact check,
  and a missing replication or review makes the tier `supported`. Such a run is never closed.
- **The tiers.** `refuted`: a decisive check failed (in optimization also a checked bound on the
  wrong side of the checked objective). `unconfirmed`: the champion does not beat the baseline on
  the vault by the contract's test, or violates a hard health limit there. `supported`: it does,
  but a secondary check is missing or adverse (the replication, the adversarial review,
  "mechanical verification: not run" when no standing host verdict is on the champion's result,
  a reproducibility check or a placebo control that could not be run, a vault that had been
  opened before).
  `certified`: otherwise. One standing reviewer refutation of the champion makes the adversarial
  review fail; verdicts are not tallied. A verdict its author withdrew is listed in the
  certificate (`standing: false`) and not counted.
- **The lint is a guard, not a sandbox.** Python candidates may import only the allow-listed
  numerical modules; file, network and interpreter access, attribute access by name, private
  attributes of library objects, star imports, IO submodules and the `to_*` writers are refused
  with a message that says what to use instead. It is a deny-list over source text: it removes
  accidents and shortcuts. Code that is written to defeat it needs process isolation, which the
  kit does not provide.

## What the host does not check

- **That evidence is what it claims to be.** The host checks what can be checked mechanically:
  references exist, a quote is verbatim in the cited file, a score comes from the ledger, a result
  cites an evaluation its own author requested. It cannot check that a quoted file was produced by
  the command a message states, or that a URL says what a `source` message quotes. Reviewers
  re-run commands and open URLs, on a sample (the `source-check` lens).
- **That a review took place, or that a rebuild was made blind.** `gate --require-review` and
  `certify` require verdicts to be on record. A reviewer's `refuted` verdict must carry its
  demonstration: an evaluation the reviewer itself requested (not the one the target rests on),
  or a quoted output file. A replication counts only with the replicator's own evaluation of a
  rebuilt candidate, which the host compares with the champion. A reviewer's `verified` verdict
  needs no evidence, so the host cannot tell an attack that failed from a sentence that reports
  one, and it cannot tell whether the replicator saw the champion's code. The certificate lists
  every verdict with its author and text (`champion_record.verdicts`); read them.
- **Every scored claim.** `verify --round r` re-executes every result on the split the gate ranks
  on (the selection split; in the exact regime that is also the dev split), best first, and picks
  up evidence of earlier rounds that has no host verdict yet. Results on other open splits are
  sampled: the most cited first, up to 12 per call. The rest get integrity checks only (the
  snapshot is intact, the lint passes, a cited file is unchanged). `integrity_only` in the reply
  counts every message that got no host verdict: those results, and every fact, dead end, method
  or source that rests on a file or a URL and not on an evaluation, which the host never
  re-executes.
- **A candidate written to signal.** The evaluator's fixed failure sentences, the coarse grid and
  the look budget keep a candidate that does its job from passing held-out data to the swarm by
  accident. They do not stop a candidate written to do it. Such a candidate can still make its own
  coarse score worse by an amount it computes from the held-out data, choose which fixed sentence
  or which health rule it ends with, and choose how long it runs: the kit puts run times in replies
  and records for open splits only, but the seat that asked can time its own command, every seat
  can read the time stamps of the ledger (a look is stamped when it is reserved and when it is
  recorded), and the kit does not pad evaluations to a fixed length. The z of the placebo
  control, which the host's verdict reports, is one more such number. Such a candidate can also
  tell a placebo split from a real one by what it is handed, and keep a leak quiet there: the
  control catches leaks that are not hidden from it, and `verify` refutes a result whose
  candidate will not run on the placebo split at all. What a seat learns this way comes from the
  splits it is reused on, the selection split and the placebo split, and with `gate.reuse`
  `alpha_spending` also the one confirmation slice that every planned gate tests (the split of
  alpha pays for the number of looks, not for what a challenger passes on to the next one). With
  fresh slices it cannot reach a decision of the run: a release needs a fresh confirmation slice,
  which the gate that reads it spends, and the certificate needs the vault, which is opened once,
  after the search. For hostile code, run the evaluator as a service on another machine or
  account, with a fixed time per evaluation.
- **What does not go through it.** The audit log has no record of a process that reads `.host/`
  or the sealed data directly, or that rewrites the host's files. A stage passed with a
  stage-free key is the caller's own statement; only a stage key binds it. In a run without seat
  keys nothing is bound: seat ids and stage ids are taken on trust, and a search made without
  `--seat` is neither logged nor filtered.

## Designing the slices

- Split time-ordered data in time order, with a gap between adjacent slices at least as long as
  the label horizon (purge and embargo).
- One confirmation slice is spent per release **attempt**, successful or not, and a candidate
  gets one attempt. Plan as many slices as gates you intend to run.
- A slice of n units detects a paired gain of about `(z + 0.84) x sd(d) / sqrt(n)` four times in
  five, where `sd(d)` is the standard deviation of the per-unit difference between challenger and
  incumbent. Autocorrelated differences cost a factor of roughly `(1 + phi) / (1 - phi)` in
  units: with lag-1 autocorrelation phi, n units are worth about `n (1 - phi) / (1 + phi)`
  independent ones (250 units at 0.8 are worth 28). Aim for at least 25 such effective units in
  a slice; the next section says what was measured below that.
  `swarm stats units_needed` and `swarm stats min_detectable_effect` do the arithmetic; every gate
  decision also reports the gain it could have detected (`mde80`).
- Keep the vault at least as large as a confirmation slice, and never look at it.
- The pool check (`ladder --pool-only`, described in the operating guide) scores the finalists
  of independent agents once on the **last** confirmation slice. It does so in a run it creates
  for itself, which can never be certified, and what it prints and writes beside the pool is a
  verdict and counts: the scores stay under that run's `.host`. No run's slice is marked as
  spent by it, but the data is the same: a swarm run that reaches its last release attempt on
  that problem is then tested on a slice that the decision to run it was partly based on. Give
  the contract one slice more than the gates you plan if you mean to use the check. It refuses
  a contract with one slice for every gate to test on (a single slice, or `gate.reuse:
  alpha_spending`).
- A placebo split is the same kind of data with the link between inputs and outcomes destroyed
  (for example, outcomes permuted in time). Check that an honest strong candidate shows no gain on
  it before relying on it. Two rules from the examples:
  - Build it from the period it mirrors and the data before it, never from a confirmation slice
    or the vault. Every selection result is run on it, so whatever it holds reaches candidates
    before those slices are opened, undated or not.
  - When the placebo reference states one level for every unit of the period, estimated from
    history (a loss rate, the share of each class), a permutation keeps the level of the period,
    and the reference's error in it is the same on every unit, which the paired test's standard
    error does not see: copies of the reference moved by a hair are flagged too often. Draw the
    placebo outcomes at the reference's own forecast instead, unit by unit, so that no forecast
    can beat it in expectation. In `examples/coinvest-screen` the reference with 0.001 added or
    taken away was flagged in 4.5% and 5.3% of 1,000 simulated worlds with outcomes permuted over
    the period, 0.9% and 2.8% with outcomes permuted within each year, and 0.4% and 0.7% with
    drawn ones, at a 1% threshold. A reference that follows each series (the median of its own
    history) does not have this problem when each series is permuted on its own: near-copies of
    the references of `examples/demand-forecast` and `examples/nonlinear-forecast` were flagged in
    at most 0.1% and 1.05% of the simulated placebo splits.

## How often the gate releases by chance

What was measured: the paired test alone, on one slice, at the default threshold (`z` 1.645, a
one-sided 5% test), when the per-unit differences between challenger and incumbent are an AR(1)
series with no true gain. Each cell is the share of simulated slices on which the test would
have released: 10,000 slices a cell for `ewc` (Monte Carlo error about 0.002), 4,000 for
`bootstrap`. "Effective units" is `n (1 - phi) / (1 + phi)`.

| lag-1 autocorrelation | units | effective units | `ewc`, mean | `ewc`, Sharpe | `bootstrap`, mean |
|---|---|---|---|---|---|
| 0 | 60 | 60 | 0.053 | 0.053 | 0.047 |
| 0.5 | 250 | 83 | 0.048 | 0.049 | 0.050 |
| 0.8 | 250 | 28 | 0.046 | 0.049 | 0.053 |
| 0.8 | 1000 | 111 | 0.050 | 0.050 | 0.054 |
| 0.9 | 1000 | 53 | 0.046 | 0.049 | 0.051 |
| 0.9 | 250 | 13 | 0.051 | 0.060 | 0.057 |
| 0.8 | 60 | 7 | 0.044 | 0.064 | 0.062, with 35% of the slices refused |
| 0.9 | 60 | 3 | 0.044 | 0.074 | 0.055, with 74% of the slices refused |

- With at least 25 effective units no `ewc` cell is above 0.053. The worst cell overall is 0.074
  (Sharpe aggregate, autocorrelation 0.9, 60 units, about 3 effective units). The largest
  `bootstrap` cell is 0.062.
- The allowance for persistence costs nothing where there is none: at autocorrelation 0 the
  power of `ewc` on 250 units against a gain of 0.2 standard deviations of the difference was
  0.914 without it and 0.913 with it.
- On the same null `iid` released 17% of the time at autocorrelation 0.5 and 29% at 0.8, and
  `hac` 8% and 16% (250 units, 4,000 slices a cell). That is why `iid` is for independent units
  only and `hac` is not for gating.
- A scaled copy of the incumbent under a `sharpe` aggregate, a series identical to the
  incumbent's, and a constant series under a `sharpe` aggregate are not released under any
  `gate.se`.

What these figures are not: a simulation of the whole procedure (several candidates, the best on
the selection split sent to a fresh slice), and a guarantee outside AR(1)-shaped dependence. Three
cases are known not to be handled well, the first two because the host reads persistence from the
lag-1 autocorrelation only:

- **Persistence hidden under noise.** A slowly moving component under white noise has a small
  lag-1 autocorrelation and a long memory. For an AR(1) with coefficient 0.9 plus white noise of
  equal variance, `ewc` released 0.097 of the time on 250 units and 0.069 on 1000. Nothing in
  the kit detects this; if your per-unit differences can look like that, use longer slices or
  coarser units.
- **Overlapping units.** Sums or averages over h periods taken at every period (7-day forecasts
  from daily origins) have a lag-1 autocorrelation near (h-1)/h and no memory beyond h-1 units.
  The host treats them as strongly persistent and is too cautious: for h = 7 on 71 units the
  release rate under no gain was 0.034, and the power against a gain of 4 true standard errors
  0.53, where the rule-of-thumb number of cosine terms gave 0.063 and 0.98. A contract for such
  data can fix `gate.ewc_dof`; the value is then used as given. The demand-forecast example does
  (`"ewc_dof": 6`, the rule-of-thumb value floor(0.4 n^(2/3)) for its slices of about 70
  origins), so the rate measured for that design is the 0.063, not 0.05.
- **A small gain on most slices and a large loss on a few.** A candidate that stops allowing for
  something rare (a probability pushed to nothing for an outcome that occurs on few units) is a
  little ahead on every unit of a slice in which the rare thing does not happen, with next to no
  variation, and far behind on a slice in which it does. The test passes it on the first kind of
  slice. Measured in the two examples that score probabilities: a copy of a sound candidate that
  is worse on average was released on 0.35 to 0.50 of fresh confirmation slices
  (`examples/trade-check` and `examples/coinvest-screen`; each README has a section "The minimum
  gain"). `gate.require_wilcoxon` did not change that: every difference has the same sign.
  `gate.min_effect` does. With a floor of 0.001 and of 0.002 of the score in those contracts, the
  most successful of the copies that were built to clear a floor was released on 0.031 and 0.053
  of the slices. Challengers that were really better lost little: in `examples/trade-check` one
  whose gain was near the floor was released on 27 of 100 slices with it and on 30 without. Point
  forecasts scored by absolute error did not show the weakness: in `examples/nonlinear-forecast`
  no copy of the kind was released on more than 0.028 of 180 slices, and that contract has no
  floor. Nothing sets the floor for you: size it on your own score, from the largest gain that a
  slice without the rare event can give a candidate that bets on its absence.

## Checking a contract

```
uv run "<kit>/scripts/swarm.py" init --contract my-problem/contract.json --run scratch_run
uv run "<kit>/scripts/swarm.py" --run scratch_run state
uv run "<kit>/scripts/swarm.py" --run scratch_run --key <host key> key --seat test.1
uv run "<kit>/scripts/swarm.py" --run scratch_run --key <seat key> eval --candidate my_candidate.py --split train --seat test.1
uv run "<kit>/scripts/swarm.py" --run scratch_run --key <host key> probe --candidate my_candidate.py --split confirm_1
```

`init` fails with a list of problems if the contract is inconsistent (a section of the wrong
type, text where a number belongs, a missing split, a bad health rule), and with a stated reason
if the baseline is invalid, the evaluator is not deterministic, a clustered gate gets no cluster
labels, or the selection grid would have a step of 0 (allowed only with `"mechanism": "raw"`). It prints `host_key`: the third
line uses it to mint the key of a test seat, the fourth scores a candidate as that seat on the
dev split. The last line is the acceptance test of a held-out split: `probe` returns the exact
score, and the run it touched can never be certified, so do this on a scratch run and start the
search in a new one.
