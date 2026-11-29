# scout.1 notebook

## Round 1, stage r1scout: data reconnaissance of the public dev file (no web)

Scripts (all take `<train.npz> <outdir>`; run with `uv run`):
- `recon.py`  -> 01_structure.txt, 02_feature_distributions.txt, 03_returns.txt, 04_timing_and_leakage.txt
- `recon2.py` -> 05_f05_scale_regime.txt, 06_f09_and_conditioning.txt, 07_assets_and_traps.txt
- `recon3.py` -> 08_f05_bursts_f08_tail.txt
- `mkmsgs.py` builds msg1..8.json with quotes cut verbatim from the artifacts.

Posted (all `fact`): M000002 structure/integrity; M000003 feature scale, persistence, turnover, redundancy;
M000004 returns; M000005 feature-label ICs and decay; M000006 f05 burst days; M000007 f09 level, conditioning scan,
f03/f06, past returns; M000008 snooping traps and nulls; M000009 look-ahead / alignment / normalisation checks.

Not posted separately: 05_f05_scale_regime.txt (superseded by the cleaner split in 08); the f08 tail section of 08
(62 cells with |f08| > 5, decaying over following days, no label relation: 11.2 bp, se 27.5 bp).

Looked for and not found: missing values, data errors, volatility clustering, return regimes, sector blocks,
cross-asset lead-lag, periodicity, predictors of burst days, features built from past returns, look-ahead traces,
asset-specific feature relations, any label relation in f00 f02 f04 f07 f08 f09 f10 f11.

No evaluator call was made; nothing here is a score.
