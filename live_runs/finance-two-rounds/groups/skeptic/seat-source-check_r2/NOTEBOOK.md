# skeptic.source-check.r2 notebook (round 2, stage r2verify)

Chosen by citation count from the 22 unverified round-2 facts/dead ends: M000091, M000087 (5 cites each), M000096, M000105, M000106, M000112 (3 each).

Re-runs (stdout to this directory, PYTHONDONTWRITEBYTECODE=1, nothing written in other seats' directories):
- rerun_paired_r2.txt  = groups/B/seat-1/paired_r2.txt  (byte-identical, 11 s)  -> M000091, M000106
- rerun_sel_table.txt  = groups/B/seat-1/sel_table.txt  (byte-identical, 1 s)   -> M000105, M000106
- rerun_analysis.txt   = groups/B/seat-2/r2/analysis.txt (byte-identical, 5 s)  -> M000087
- rerun_sim.txt        = groups/A/seat-1/sim.txt        (byte-identical, < 5 min) -> M000096
- rerun_sim_r2.txt     = groups/A/seat-2/sim_r2.txt     (byte-identical, < 5 min) -> M000112

Only discrepancy found: M000096 says every rule loses money net under no signal; sim.txt line "NOSIG seed 0 H160" is +0.083 bp/day (Sharpe +0.037). 19 of 20 cells negative.

Not checked: the other 16 unverified items (M000129, 128, 127, 124, 123, 119, 118, 117, 116, 115, 111, 107, 101, 098, 097, 090).
Verdict message files are in msgs/.
