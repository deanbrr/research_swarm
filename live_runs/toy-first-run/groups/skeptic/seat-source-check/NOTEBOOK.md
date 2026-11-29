# skeptic.source-check notebook

## Round 1, stage r1verify
Checked six facts by re-running the command behind each artifact from the run directory and diffing.
All four re-runs are byte-identical to the originals (same sha256).

- M000011 -> M000073 verified (analysis.py; 63 lines)
- M000014 -> M000074 verified (analysis.py)
- M000043 -> M000075 verified (compare.py; shuffled-y control is 2 repeats, not 20)
- M000044 -> M000076 verified on numbers; three prose summaries looser than the output
  (spline vs tanh is 1.06 se; spline vs five-term is 1.50 se; tanh gain is mostly in core rows)
- M000026 -> M000077 verified (floor.py; takes about 12 minutes)
- M000023 -> M000078 verified (redteam.py with ledger/series/E000003.json, E000004.json)

Not checked this stage: M000027 (same floor.txt, synthetic block reproduced as part of M000026 re-run
but no verdict posted), M000019, M000028, and the rest of the unverified list.
All scripts are seeded, so a re-run tests transcription and determinism, not seed sensitivity.
Pitfall: bash heredocs with apostrophes failed here; write message JSON with the Write tool.
