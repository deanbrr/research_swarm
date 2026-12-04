# Three-arm test on coinvest-screen: does charging agents with another field help?

Written 2026-12-04, before any agent of the test was started. Kit at commit 0f0e845.

## Question

At the same effort per agent, do agents that are each charged with one distant field of research
(and given a reader's notes on that field) end with better candidates, or with candidates that
differ more from each other, than agents charged with one angle of the problem's own field, or
agents charged with nothing?

## Arms

Twelve agents, each alone in a run of its own (`init-many`), four per arm, interleaved:

| arm | agents | what the agent is given beyond the plain brief |
|---|---|---|
| F, far field | 01, 04, 07, 10 | one distant field (outside finance and economics) and the notes a researcher wrote on it |
| H, home field | 02, 05, 08, 11 | one angle of the problem's own field (finance and economics) and the notes a researcher wrote on it |
| N, no assignment | 03, 06, 09, 12 | nothing |

The plain brief is the one the kit's ladder workflow gives an independent agent, word for word,
with three additions that every arm gets: the command form that works on this machine, a ban on
web tools, and a request to say what the finalist rests on. Effort: about 12 dev-split
experiments, then one finalist to the selection split. No per-agent model or effort setting.

Fields and angles are chosen by two planning agents that read the problem folder only. I have read
the answer key, so I choose neither. One researcher per field or angle, the same protocol and the
same note format for both arms, generic search queries only.

## Isolation

The agents work from a copy of the kit's `scripts/` and `roles/` and a copy of the `problem/`
folder. The answer key, the generator, the maintainer's tools and the test candidates are not in
the experiment folder. After the run I search every agent's transcript for a read of the answer
key, the generator, the test candidates or the sealed data, and report what I find.

## Read-outs

1. **True gain.** For each finalist: the mean, over the three confirmation slices of at least 30
   freshly generated worlds (seeds 9000 onward, the package's own generator and evaluator), of its
   score minus the incumbent's. Shown beside `good.py` and the oracle scored the same way. An agent
   with no finalist counts as 0. A finalist that fails on a fresh world is reported as failing.
2. **Arms.** All twelve gains are shown. A claim that one arm beat another is made only when all
   four of its gains are above all four of the other's (exact two-sided permutation p = 2/70 =
   0.029). Anything less is "not shown at this size".
3. **What merging would give**, per arm, on the same fresh slices: the finalist with the best
   score on the world's selection split (best of four), and the equal-weight average of the four
   finalists' probabilities (blend). Differences between arms here are descriptive: one pool per
   arm, no test.
4. **Apartness.** The kit's alikeness measure on the dev split, within and between arms; the
   correlation of the finalists' predicted log-odds on the fresh slices, within and between arms
   (added before any building agent started: the kit's measure may saturate on a squared-error
   score); the ladder's spread verdict (`pool_spread`) on the last confirmation slice of each fresh
   world, per arm, as a share of worlds; and the shipped pool check (`ladder --pool-only`) once on
   the pool of twelve.
5. **What reached the candidate.** Each finalist's log-odds regressed on the planted terms and on
   the empty fields, on fresh worlds: the effect it carries for each, against the planted value.
   And each agent's own statement of which notes its finalist rests on, checked against its code.

## What would count

"Shown better", my bar for proposing a change to the kit: read-out 2 separates F from N, or F's
best-of-four and F's blend both exceed those of N and of H by more than 0.002 (the contract's
minimum effect). Anything else is "not shown".

## Known limits, before the run

Four agents per arm on one synthetic problem can show only a large effect. One draw of fields, one
researcher per field. The research pass is extra cost for arms F and H that arm N does not pay; it
is reported. The agents are one model. The synthetic world's "literature" is invented, so real
home-field findings may not hold in it, while methods transfer; this favours whichever arm's notes
are about methods.
