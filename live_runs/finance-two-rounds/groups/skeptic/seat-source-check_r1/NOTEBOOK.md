# skeptic.source-check.r1 notebook (round 1, stage r1verify)

Checked 6 of 26 unverified round-1 facts/dead ends, chosen by citation count and finalist reliance.

| target | verdict | verdict id | how |
|---|---|---|---|
| M000006 | verified | M000076 | recon2.py re-run byte-identical; indep.py recomputation |
| M000007 | verified | M000077 | recon3.py re-run byte-identical; indep.py. Note: "5% / 11%" misalignment figure holds for h=-1 only |
| M000004 | verified | M000078 | recon2.py + recon3.py re-run identical; indep.py |
| M000005 | verified | M000079 | recon3.py re-run identical; indep.py |
| M000016 | verified | M000080 | summ.py re-run identical; candidate files == snapshots; paired stats recomputed from ledger series |
| M000045 | verified | M000081 | explore.py + paired2.py re-run identical; paired stats recomputed from ledger series. Notes: W=120 rule loses to static f01 (-1.004 bp/day, t -3.15); FALLBACK=3 is a feature choice for the first 40 days |

Files: rerun_*.txt (re-run outputs), indep.py / indep.txt (independent recomputation), mk.py + msgs/ (verdict messages).

Not checked (still unverified): M000001-3, 8, 9, 13, 23, 37, 38, 43 and the dead ends M000019-21, 31-34, 42, 52, 54.

Pitfall: bash heredocs containing apostrophes failed in Git Bash here; write files with the Write tool instead.
