# Consolidator notebook

## Round 1: digest M000138, file context/digest-r1.md

What went in
- `bb dump --seat consolidator --round 1`: 137 messages (52 results, 30 facts, 7 dead ends, 6 methods, 7 conjectures, 5 questions, 2 charters, 28 verdicts). Saved here as dump-r1.json. No earlier digest existed.
- `state`: incumbent is still the baseline ed42f8a4f1e8, no gate run, 3 confirmation slices left.
- The pooled caveats in the brief (seats' "could not check" and "leans on", two reviewers' biggest assumptions).
- Every message was read in full (compact.py turns the dump into text batches; idx.py prints an index or single messages).

How it was sorted
- A: status verified through the host's mechanical re-execution: 19 results and the dead end M000066.
- B*: my own label for the six scout facts M000003-M000008. Their status is verified, but by the source-check skeptic (re-run plus independent recomputation), not by the evaluator, so they are not tier A as the role card defines it. The label is explained in the digest's header.
- B: everything unverified. D: 7 conjectures, 5 questions. X: nothing was refuted (28 verdicts, all verified); M000097 was superseded by its author with M000109.
- Section 8 also records three corrections that left their messages standing: two by source-check verdicts (M000133 on M000004, M000136 on M000007) and one by the author (M000108 on M000103).

Checks before posting
- check_digest.py: all cited ids exist; lists the messages the digest does not cite.
- verify_numbers.py: 126 number strings of the digest looked up in the messages they are attributed to. 125 were found at once; the 126th (+0.048, band against the daily-matched control) is in M000097, not M000109, and the citation was added.
- No score is stated that is not in a message's host-written evidence; everything else is a paired difference, a metric or an artifact figure quoted from the message that holds it.

Length
- 1,663 word-like tokens, 136 of them message ids: about 1,530 words of text against a guide of "about 1,500". It did not get shorter without dropping a dead end or a shared gap.
- The digest is cumulative. Round 2 has to merge or drop round-1 lines to make room.

Not cited in the digest (34 messages)
- The two charters (M000012, M000013) and 15 verdicts whose targets are cited.
- 17 evidence messages covered by a cited neighbour: M000023, M000038, M000041, M000042, M000046, M000047, M000052, M000053, M000057, M000059, M000062, M000064, M000069, M000070, M000083, M000093, M000105.

Shared gaps: how the counting was done
- The brief pools caveats by group, not by seat. I read the first [A] block as A.1's and the second as A.2's, the first [B] block as B.1's and the second as B.2's, from what each says about the other seat.
- The gap "each finalist's look depends on earlier looks" is not in the pooled list; it is in both leakage verdicts (M000130, M000131), written apart.
- Three gaps named by two seats each were already answered on the board (placebo split, cold start, paired tests at other cost rates) and are listed as such.

For the next digest
- See whether the three conflicts got their experiments: M000005 / M000134 (f05 horizon), M000133 / M000100 (f03 linear or in the extremes), M000082 / M000092 (learned-slope rule after a break).
- See whether the shared gaps were chartered and closed, above all a host-run paired test of a finalist against its own control on a fresh slice.
- Director questions unanswered at the end of round 1: M000079, M000056, M000096 with M000044, M000063.
