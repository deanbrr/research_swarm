from post import quote, write
A = "groups/I/seat-7/"
PY = "uv run --no-project --python 3.12 --with numpy --with scipy python -B "
write("m9_dead_sponsor", {
 "kind": "dead_end", "author": "I.7", "round": 1,
 "subtask": "Does a sponsor effect learned from each sponsor's own resolved deals (shrunk sponsor intercept on top of the note cues) improve the loss forecast?",
 "result": "Not shown. On dev the sponsor effect (one empirical-Bayes step, prior sd 0.3 on the log-odds) changes the paired score by +0.000217 per deal against the same model without it (E000009), t over years +0.709: sponsors have too few resolved deals in years 5-14 for dev to tell. In leave-three-years-out replay (about 456 known outcomes) it adds +0.001501. Permutation null, sponsor labels shuffled over deals, 100 draws: taken as one pre-specified family the null increment has mean -0.000229, sd 0.000880, 95th percentile +0.001359, and the real increment exceeds 95 of 100 draws (p=0.059); taken as the best of 20 screened families it exceeds 75 of 100. With two families tried (sector, sponsor) the Sidak level 0.0253 is not met. The continuous outcome gives no support: between-sponsor F of the log-multiple residual 1.108, above 1473 of 2000 permutations. Left out of the finalist. An earlier joint-MAP version with sponsor dummies was too slow for the time limit on a 48-call timeline and its null run was stopped unfinished.",
 "rationale": "E000010 is the dev run with the sponsor effect, E000009 (M000007) the run without; null in null_sponsor_eb.txt, F test in explore7.txt (replay diagnostics on train.npz, not scores). Same method as the sector dead end M000006.",
 "refs": ["E000010", "E000009", "M000007", "M000006", "file:" + A + "null_sponsor_eb.txt", "file:" + A + "explore7.txt", "file:" + A + "pairs_s3.txt"],
 "evidence": {"artifact": A + "null_sponsor_eb.txt", "command": PY + A + "null_sponsor_eb.py " + A + "cand_eb.py 100",
   "quotes": [quote("null_sponsor_eb.txt", "leave-three-years-out gain without sponsor effect"), quote("null_sponsor_eb.txt", "null K=1 (one permuted"), quote("null_sponsor_eb.txt", "null K=20 (best of 20")]},
 "tags": ["sponsor", "screening", "permutation-null"]})
write("m10_fact_multiple", {
 "kind": "fact", "author": "I.7", "round": 1,
 "subtask": "Is there a persistent sponsor or sector component in the realised multiple once decision year and the note cues are taken out?",
 "result": "570 resolved public deals, residual of log(multiple) on decision-year effects and the 12 note-coded cues. Between-sponsor F (82 sponsors with at least 2 resolved deals, 556 deals) 1.108; label-permutation null mean 1.004, 95th percentile 1.316; F exceeds 1473 of 2000 permutations. Between-sector F (8 sectors) 2.840; null 95th percentile 1.985; exceeds 1981 of 2000. For the loss flag itself: sponsor F 1.183 (1707 of 2000), sector F 1.949 (1882 of 2000). Sponsor mean residuals in even against odd decision years (27 sponsors with at least 3 deals in each half) correlate +0.039 for log multiple and +0.205 for loss. In-sample description, one look per family; sector was one of about 20 families screened (M000006).",
 "rationale": "explore7.py on train.npz; output in explore7.txt. Used with M000006 and the sponsor null to leave both effects out.",
 "refs": ["M000006", "file:" + A + "explore7.txt"],
 "evidence": {"artifact": A + "explore7.txt", "command": PY + A + "explore7.py",
   "quotes": [quote("explore7.txt", "log multiple  by sponsor"), quote("explore7.txt", "log multiple  by sector"), quote("explore7.txt", "loss (0/1)    by sponsor"), quote("explore7.txt", "sponsors with >=3 resolved deals")]},
 "tags": ["sponsor", "sector", "multiple"]})
