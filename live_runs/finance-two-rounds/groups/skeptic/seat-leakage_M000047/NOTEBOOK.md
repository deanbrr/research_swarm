# skeptic.leakage.M000047 (round 1, r1verify)
- Target M000047, candidate 6ce9ffb93e42 (a_w250_burst.py). Lens: leakage.
- invariance.py / invariance.txt: future-perturbation invariance at cuts 300/700/1100/1400 -> outputs up to cut unchanged (0); cold-start equals incremental; past-perturbation control does change later outputs.
- E000094: input-copy variant, dev 4.45276, identical to original.
- Verdict: verified (no leak found). Dev-selection gap is an overfit/snooping matter, not this lens.
