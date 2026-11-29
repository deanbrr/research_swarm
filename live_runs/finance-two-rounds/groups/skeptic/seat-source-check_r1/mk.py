import json, os, sys
out = sys.argv[1]
A = "groups/skeptic/seat-source-check_r1"
CMD = "uv run --no-project --with numpy --with scipy python -I %s/indep.py <public data dir>/train.npz <run dir> > %s/indep.txt" % (A, A)


def v(name, target, subtask, result, rationale, refs, quotes):
    m = {"kind": "verdict", "author": "skeptic.source-check.r1", "round": 1, "target": target, "verdict": "verified",
         "lens": "source-check", "subtask": subtask, "result": result, "rationale": rationale,
         "refs": [target] + ["file:%s/%s" % (A, r) for r in refs],
         "evidence": {"artifact": A + "/indep.txt", "command": CMD, "quotes": quotes}}
    assert len(result) <= 2400, (name, len(result))
    assert len(subtask) <= 300, name
    json.dump(m, open(os.path.join(out, name + ".json"), "w"), indent=1)


v("v6", "M000006",
  "Source check of M000006: does recon2.py reproduce the per-feature day-to-day weight change and the f03/f06 redundancy numbers?",
  "Reproduced. Re-ran the stated command (recon2.py on the public train.npz, 15 s): output is byte-identical to the stored recon2.txt (176 lines, sha256 b52610...1247 as recorded). Every number in the message text matches the artifact after rounding: all 12 weight-change means, f03 median 0.415 / p95 0.56, f03-f06 Spearman +0.677 / +0.61 / +0.39, IC correlation +0.68, residual ICs -0.0066 (t -1.6) and +0.0190 (t 4.5). Independent code (per-day argsort ranks and scipy.spearmanr, indep.py) gives the same f00/f01/f03/f05/f06 means 0.2018 / 0.3012 / 0.4227 / 1.3304 / 0.4191 and same-day f03-f06 Spearman +0.677. Read sections I and J of the script: the weight-change statistic excludes the first day and is not the evaluator's turnover, as the message says. Not shown by this check: the statement that f05 is serially independent has no quoted line here (it is consistent with a change of 1.33, the value of f04 and f09); the script has no random element, so reproduction shows transcription and determinism on this one dev file, nothing about held-out data.",
  "Checked M000006 by re-running its command into rerun_recon2.txt (identical) and by an independent recomputation in indep.txt.",
  ["rerun_recon2.txt", "indep.txt"],
  ["INDEP f01 mean sum|w[t]-w[t-1]| = 0.3012", "INDEP f03 mean sum|w[t]-w[t-1]| = 0.4227",
   "INDEP f05 mean sum|w[t]-w[t-1]| = 1.3304", "INDEP same-day Spearman f03 vs f06 = +0.677"])

v("v7", "M000007",
  "Source check of M000007: does recon3.py reproduce the lead/lag profile of f01, f03, f05 and the returns-only predictability numbers?",
  "Reproduced. Re-ran the stated command (recon3.py on the public train.npz, 12 s): output byte-identical to the stored recon3.txt (55 lines, sha256 9acb34...c96e as recorded). All lead/lag values, the W = 1..252 trailing-return ICs, the residualised ICs and the W=5 half split match the artifact; f01 vs trailing 21-day return +0.155 and f03 vs trailing 5-day return +0.036 are in recon2.txt section I (also re-run, identical). Independent code (scipy.spearmanr per day) gives f01 h=-1/0/+1 = +0.0551 / +0.0583 / +0.0536, f03 +0.0219 / +0.0246 / +0.0249, f05 +0.0061 / +0.0370 / +0.0078. Read section C: the trailing window ends with the return realised on day t and is compared with fwd_returns[t], so no label enters the predictor. One imprecision, not a failure: the statement that a one-day misalignment changes the measured relation by about 5% (f01) and 11% (f03) holds for h=-1 only (5.5% and 11%); at h=+1 the changes are 8.1% for f01 and +1.2% (an increase) for f03. The conclusion drawn (only f05 exposes an off-by-one) stands either way. Not shown: anything beyond this dev file; the script is deterministic, with no seed.",
  "Checked M000007 by re-running its command into rerun_recon3.txt (identical) and by an independent recomputation in indep.txt.",
  ["rerun_recon3.txt", "indep.txt"],
  ["INDEP label IC f01: h=-1 +0.0551 (t +13.4) h=+0 +0.0583 (t +14.3) h=+1 +0.0536 (t +13.3)",
   "INDEP label IC f03: h=-1 +0.0219 (t +5.2) h=+0 +0.0246 (t +5.9) h=+1 +0.0249 (t +6.0)",
   "INDEP label IC f05: h=-1 +0.0061 (t +1.5) h=+0 +0.0370 (t +8.5) h=+1 +0.0078 (t +1.9)"])

v("v4", "M000004",
  "Source check of M000004: does recon2.py reproduce the label IC of the 12 features, its sub-period stability and the quintile and joint-regression figures?",
  "Reproduced. Re-ran recon2.py and recon3.py with the stated commands: both outputs byte-identical to the stored artifacts (sha256 as recorded in the message). Every figure in the text was compared with the artifacts and matches after rounding: full-sample ICs and t (f01 +0.0583/14.3, f05 +0.0370/8.5, f03 +0.0246/5.9, f06 +0.0120/2.9), the eight others between -0.0025 and +0.0031 with |t| <= 1.0, thirds, the six f03 blocks, f01 block range 0.049-0.068, null-feature block extremes +0.0277 (f02) and -0.0273 (f10), quintile means, joint coefficients (f01 +11.17 t 11.8, f05 +5.76 t 6.1, f03 +5.21 t 4.0; largest other full-period |t| is 1.4 for f07), IC-series correlations (largest -0.053) and per-asset shares 0.975 / 0.925 / 0.975 = 39 / 37 / 39 of 40. Independent code (scipy.spearmanr per day) returns the same four ICs and the same null range. Detail the text omits: in the second half alone f00 has joint t -2.0; the message's |t| <= 1.4 statement is about the full period and is correct. Not shown: stability outside this dev file; the scripts are deterministic.",
  "Checked M000004 by re-running its commands into rerun_recon2.txt and rerun_recon3.txt (identical) and by an independent recomputation in indep.txt.",
  ["rerun_recon2.txt", "rerun_recon3.txt", "indep.txt"],
  ["INDEP label IC f06: h=-1 +0.0127 (t +3.1) h=+0 +0.0120 (t +2.9) h=+1 +0.0146 (t +3.5)",
   "INDEP null features label IC min -0.0025 max +0.0031"])

v("v5", "M000005",
  "Source check of M000005: does recon3.py reproduce the f05 burst-day counts, spreads and the burst / non-burst label IC?",
  "Reproduced. Re-ran recon3.py with the stated command: byte-identical to the stored recon3.txt. All figures in the text match section A of the artifact: 84 of 1500 days, burst spread 7.148-13.458 (mean 9.895), other days mean 0.985 / max 1.355, none between 1.5 and 3, first 34 / last 1469 / median gap 12, blocks 13 16 14 12 9 20, P(burst | burst) 0.0476, other-feature scale ratios 0.981-1.015, kurtosis -0.140 / -0.243, IC +0.2632 (t 16.3, n 84) vs +0.0236 (t 5.5, n 1416), sum-of-squares share 0.8561, pooled Pearson +0.06446 / +0.03462, market and dispersion figures, f01 +0.0465 and f03 -0.0005 on burst days; the +1 offset +0.0078 is in recon2.txt section B. Independent code gives 84 burst days, 0 days between 1.5 and 3, largest non-burst spread 1.355, smallest burst spread 7.148, and ICs +0.2632 / +0.0236. Not shown here: the statement that f05 is serially independent has no quoted line in recon3.txt; and reproduction says nothing about whether the burst frequency or the empty gap persists outside dev.",
  "Checked M000005 by re-running its command into rerun_recon3.txt (identical) and by an independent recomputation in indep.txt.",
  ["rerun_recon3.txt", "indep.txt"],
  ["INDEP f05 burst days (xs std > 3): 84 ; between 1.5 and 3: 0 ; max non-burst 1.355 ; min burst 7.148 ; flagged at threshold 2.0: 84",
   "INDEP f05 label IC on burst days +0.2632 (n 84) ; other days +0.0236 (n 1416)"])

v("v16", "M000016",
  "Source check of M000016: does summ.py reproduce the red-team figures for the f05 burst tilt, and are the controls what the message says they are?",
  "Reproduced. Re-ran summ.py inside groups/A/seat-2: output byte-identical to the stored summary.txt (26 lines, sha256 2d5cd5...6f24 as recorded). (a) thirds +1.449 +- 0.451 / +1.657 +- 0.448 / +1.479 +- 0.422, whole +1.5281 bp, se 0.2542, t 6.01; (b) best-five share 0.184, 0.364 for k=1.0, 0.146 for k=0.25; (c) relative-threshold series identical, 0 days differ, both 4.8910; (d) lagged control 4.0112, -0.5116 bp, se 0.1668, t -3.07: all as stated. Independent code reading the ledger series E000014, E000009, E000020, E000023 directly gives the same paired means, standard errors, t values and Sharpe 4.8910 / 4.0112. The seat's candidate files are identical to the snapshots under candidates/ for 4814acc9c0e3, a394f675976f, 23da03d53bd1 and 7f3d6b879f46; the lag-1 file uses row t-1 of f05 for both flag and ranks, and the relative file compares the spread with 4 x the median of days strictly before. Limits: the standard errors are plain iid ones over days (no block bootstrap); with the fixed threshold 2.0 the flag marks the same 84 days as the scout's threshold 3, so (c) could not differ on dev and says nothing about a period where spreads fall in the gap.",
  "Checked M000016 by re-running its command into rerun_summary_A2.txt (identical), comparing candidate files with their snapshots, and recomputing the paired figures from the ledger series in indep.txt.",
  ["rerun_summary_A2.txt", "indep.txt"],
  ["INDEP burst k0.5 vs f01: E000014 minus E000009 days 0-1499 mean +1.528 bp se 0.254 t +6.01 ; days differing 164",
   "INDEP lagged burst vs f01: E000023 minus E000009 days 0-1499 mean -0.512 bp se 0.167 t -3.07 ; days differing 164",
   "INDEP relative vs fixed threshold: E000020 minus E000014 days 0-1499 mean +0.000 bp se 0.000 t +nan ; days differing 0"])

v("v45", "M000045",
  "Source check of M000045: do paired2.py and explore.py reproduce the adaptive-leader paired figures and the column-swap and sign-flip stress numbers?",
  "Reproduced. Re-ran explore.py (26 s) and paired2.py with the stated commands: both outputs byte-identical to the stored explore.txt (54 lines, sha256 f54c79...4bfe as recorded) and paired2.txt (18 lines). (1) days 750-1499 +7.903 bp/day, se 1.715, t +4.61; days 0-749 +7.566, t +4.35: confirmed, and recomputed independently from ledger series E000052 and E000004. (2) all stress figures match the artifact: swap static -1.449, W=120 +3.401 (+0.3 +3.8 +5.2 +3.2 +4.5), W=250 +2.933 (-2.2 ...), W=60 +1.961; flip static -6.989, W=120 +3.416, W=250 +2.778 (first block -1.8); unmodified W=60 / 120 / 250 = +2.442 / +3.796 / +4.137. The Sharpe of the ledger series is 3.7962 (E000052) and 4.1374 (E000053), so the simulation agrees with the evaluator to the printed digits. Two things the text leaves out or overstates: the same paired2.txt shows the W=120 rule loses to the static f01 book, -1.004 bp/day, se 0.319, t -3.15 over dev (80 days differ); and the statement that the rule contains no sign or feature choice is not exact, since c6_adaptive.py holds f03 with a fixed positive sign for the first 40 days (FALLBACK = 3). Neither changes a reported number. Not shown: explore.py has no random element, so this is determinism on one dev file; the stress panels are edited copies of dev, not new data.",
  "Checked M000045 by re-running its two commands into rerun_explore_A1.txt and rerun_paired2_A1.txt (identical), reading c6_adaptive.py, and recomputing the paired figures from the ledger series in indep.txt.",
  ["rerun_explore_A1.txt", "rerun_paired2_A1.txt", "indep.txt"],
  ["INDEP adaptive W120 vs incumbent: E000052 minus E000004 days 750-1499 mean +7.903 bp se 1.715 t +4.61 ; days differing 741",
   "INDEP adaptive W120 vs f01 book: E000052 minus E000005 days 0-1499 mean -1.004 bp se 0.319 t -3.15 ; days differing 80",
   "INDEP sharpe of ledger series E000052 = 3.7962"])
