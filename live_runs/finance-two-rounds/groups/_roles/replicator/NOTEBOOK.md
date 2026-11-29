# Replicator notebook

## Round 2, stage replicate: champion e52cd0ec8099 (target M000113)
- Built replica.py from reports/method_card.md only (no candidate code, no blackboard reads).
- Lint clean. Dev eval E000168 (candidate a7e797292bd4): score 2.137351232294682, se 0.40647745773582084;
  champion_correlation 1.0, max_abs_unit_difference 0.0. Stated score 2.137351232294682. Every metric identical.
- Decisions the card left open (none changed the result; none were varied):
  1. Tie order in ranks: card says "numpy default sort", not stable; I used argsort(argsort(v)) with defaults.
  2. Detector state: card allows module-level cache or recompute from scratch; I used an incrementally
     extended module-level cache with the clear-and-rebuild rule (recompute from scratch is too slow).
  3. Order of burst returns in the mean (summation order): I used ascending day order.
  4. Round number for the eval was not given in the brief; used 2 (champion since round 2).
- No sensitivity tests run: the rebuild matched exactly on the first evaluation.
- Verdict: verified.

## Second pass of stage replicate (same champion, revised method card citing E000169)
- Found replica.py, verdict.json and this notebook already in the seat directory from an earlier pass.
  Did NOT rewrite the replica from zero: re-read the revised card section by section against replica.py
  (C0-C3, parameters, edge cases) and found no difference, so the file was kept unchanged.
- Lint clean. Dev eval E000170 = cached from E000168 (same candidate a7e797292bd4): score 2.137351232294682,
  champion_correlation 1.0, max_abs_unit_difference 0.0.
- Posted verdict M000160 (verified) on M000113, evidence E000168. Whether the earlier pass had already
  posted a verdict is unknown to me (I did not read the blackboard); the host accepted this one without warnings.
