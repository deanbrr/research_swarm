import json
D = "groups/A/seat-2/"
def q(path, starts):
    L = [l.strip() for l in open(path).read().splitlines()]
    out = []
    for s in starts:
        m = [l for l in L if l.startswith(s)]
        assert len(m) >= 1, s
        out.append(m[0][:295].rsplit(" ", 1)[0] if len(m[0]) > 295 else m[0])
    return out
M = {}
M["p1"] = dict(kind="fact", author="A.2", round=2,
 subtask="What does a pure f05 rank book earn on f05 burst days only, by third of dev, and what does entering and leaving it cost?",
 result="Dev, own computation (f1.py), burst = today's f05 cross-sectional std > 4x median of the previous 250 days' spreads (84 of 1500 days; 29/26/29 per third; 10th burst on day 123). Gross return of the f05 rank book (gross 1) on burst days: 54.20 bp per burst day, se 3.57, t 15.18, 95.2% of burst days positive; by third 54.49 (se 6.36, n 29), 59.99 (se 6.26, n 26), 48.70 (se 5.96, n 29). On the 1416 other days: 4.113 bp/day (t 4.51), against an own-turnover cost near 13 bp (M000006). Round trip of a stand-alone one-day book: turnover 2.0 = 20 bp. Measured against the f03 partial-adjustment (a=0.25) path on 76 isolated bursts, extra round-trip cost / extra gross / extra net per burst: k=0.25: 3.85 / 16.99 / 13.13 bp; k=0.5: 12.45 / 41.10 / 28.65 bp; k=1.0: 23.72 / 58.23 / 34.51 bp. A sign learned as the sign of the mean return over all past bursts is positive at every one of the 74 bursts that have at least 10 predecessors (smallest trailing mean 50.17 bp). These are descriptive dev statistics, not evaluator scores.",
 rationale="Computed by f1.py, output f1.txt. M000005 is the scout's burst fact (84 days, IC +0.263) which this converts into bp per burst and cost; M000013 is the detector used; M000006 gives the f05 book's own turnover of 1.33.",
 refs=["M000005", "M000013", "M000006"],
 evidence=dict(artifact=D + "f1.txt", command="uv run --with numpy python f1.py (run inside groups/A/seat-2)",
  quotes=q("f1.txt", ["pure f05 rank book GROSS return on burst days", "third days 0-499", "third days 500-999", "third days 1000-1499", "pure f05 rank book GROSS return on non-burst days", "tilt k=0.50 over the f03 slow base path", "sign learned from trailing mean"])),
 tags=["f05", "burst", "cost"])
M["p2"] = dict(kind="result", author="A.2", round=2,
 subtask="Does a self-calibrating f05 burst-day tilt (detector and sign learned from past history, no fit) add net Sharpe to the slow f03 book (partial adjustment a=0.25) on dev?",
 result="Yes on dev, walk-forward (no fit, no dev-chosen feature in the base; detector constants 4x/250 days carried from round 1). Candidate r2_R1_k050.py: f03 rank book with partial adjustment a=0.25; on a day whose f05 spread exceeds 4x the trailing-250-day median, mix 0.5 of the f05 rank book signed by the mean return of that book over all past bursts (no tilt before 10 past bursts), next day back on the base path. Pre-fixed grid, all 4 evaluated (net / gross Sharpe, turnover, thirds): base E000108 1.5891 / 2.3075, 0.157, 1.460/2.101/1.197; k=0.25 E000109 1.8579 / 2.6563, 0.175, 1.616/2.465/1.490; k=0.5 E000110 2.1374 / 3.0944, 0.217, 1.713/2.861/1.837; k=1.0 E000111 2.2051 / 3.3712, 0.270, 1.548/3.036/1.995. Active fraction and gross exposure 1.0 in all. Incumbent: 0.2671, turnover 0.423, thirds 0.240/1.129/-0.561 (M000017). Paired tilt minus base, daily net: k=0.25 +0.603 bp (t 6.22), k=0.5 +1.274 bp (t 5.59; thirds 0.656/1.734/1.430), k=1.0 +1.418 bp (t 4.06; first third 0.159 +- 0.400). Sharpe added over the base: 0.269 / 0.548 / 0.616. Turnover by third for k=0.5 (own replica that matches the evaluator series to 1e-17): 0.204/0.220/0.225. At 2x cost k=0.5 scores 1.1646. The tilt adds under 1.0 Sharpe at every size.",
 rationale="E000110 is the declared middle grid point; E000108, E000109, E000111 the base and the other two sizes; paired figures from summ_r2.py (summary_r2.txt). M000027 is B.1's f03 a=0.25 book, which E000108 reproduces (1.5891); M000016 is the round-1 tilt on the daily f01 book (+1.528 bp) that this re-tests on a slow base with a learned sign; M000017 the incumbent.",
 refs=["E000110", "E000108", "E000109", "E000111", "M000027", "M000016", "M000017"], evidence=dict(eval_id="E000110"), tags=["f05", "burst", "partial-adjustment", "walk-forward"])
M["p3"] = dict(kind="result", author="A.2", round=2,
 subtask="Does the self-calibrating f05 burst tilt also gain on the R2 (z(f01)+z(f03)) partial-adjustment a=0.25 base?",
 result="Yes on dev, by a similar amount as on the f03 base. Net / gross Sharpe, turnover, thirds: R2 base E000112 4.9519 / 5.5753, 0.137, 5.080/5.154/4.648; k=0.25 E000114 5.2090 / 5.9155, 0.157, 5.190/5.531/4.946; k=0.5 E000116 5.4147 / 6.2675, 0.197, 5.231/5.834/5.223; k=1.0 E000117 5.3778 / 6.4248, 0.250, 5.086/5.845/5.231. Active fraction and gross exposure 1.0. Paired tilt minus base, daily net: k=0.25 +0.593 bp (t 6.01), k=0.5 +1.182 bp (se 0.223, t 5.30; thirds 0.576/1.593/1.377), k=1.0 +1.112 bp (t 3.41; first third 0.031 +- 0.380). Sharpe added: 0.257 / 0.463 / 0.426 (block-bootstrap se 0.046 / 0.093 / 0.130). The R2 base is not free of dev-chosen relations (f01 was picked on dev), so this is a second reference, not a finalist under group A's charter. 4 variants evaluated.",
 rationale="E000116 is the middle grid point on the R2 base; E000112 reproduces M000039's dev score 4.9519 for the base; E000114 and E000117 are the other sizes. Paired figures from summ_r2.py. Companion of the f03-base grid (E000110).",
 refs=["E000116", "E000112", "E000114", "E000117", "M000039", "E000110"], evidence=dict(eval_id="E000116"), tags=["f05", "burst", "R2", "partial-adjustment"])
M["p4"] = dict(kind="result", author="A.2", round=2,
 subtask="Lag control: does the burst tilt on the slow f03 base keep its gain when it uses yesterday's f05 row and flag?",
 result="No, it loses, as it should. r2_R1_k050_lag1.py (tilt applied the day after a flagged day, with that day's f05 ranks; sign learning unchanged): dev net Sharpe 1.2792 against 1.5891 for the base (E000108) and 2.1374 for the same-day tilt (E000110); same turnover as the same-day tilt (0.2166). Paired lag-control minus base: -0.678 bp/day, se 0.165, t -4.12, negative in each third (-0.572 / -0.964 / -0.498). The gain of E000110 therefore comes from the same-day f05 row on burst days and lasts one day; the lagged version only pays the round-trip cost.",
 rationale="E000118 is the control; E000110 the candidate; E000108 the base. Replicates on a slow base the round-1 control in M000016 (t -3.07 on the daily f01 book).",
 refs=["E000118", "E000110", "E000108", "M000016"], evidence=dict(eval_id="E000118"), tags=["f05", "burst", "lag-control", "red-team"])
M["p5"] = dict(kind="fact", author="A.2", round=2,
 subtask="Slice power of the f05 burst tilt: how much Sharpe does it add over its base in 355-day dev windows, and what remains without its five best days?",
 result="From the evaluator's daily series (E000110 minus E000108, f03 base, k=0.5). Windows of 355 days starting at 80 / 435 / 790 / 1145: paired gain 0.723 +- 0.339, 1.913 +- 0.567, 1.166 +- 0.477, 1.579 +- 0.511 bp/day, all four above one SE; Sharpe added 0.273 / 0.790 / 0.547 / 0.707 (block-bootstrap se 0.108 / 0.178 / 0.168 / 0.275). Days on which the book differs from the base per window: 30 / 38 / 32 / 44 (burst day plus exit day). On the R2 base (E000116 minus E000112): Sharpe added 0.165 / 0.661 / 0.489 / 0.640. For k=1.0 on f03 only 3 of 4 windows exceed one SE (first window 0.236 +- 0.544). Dropping the five best paired days (608, 671, 859, 919, 1353; 20.0% of the total gain) leaves +1.019 bp/day, t 5.14, Sharpe added 0.435 (was 0.548). The tilt adds under 1.0 Sharpe in every window on both bases, so the tilt alone cannot pass a gate that needs about 1.4 paired Sharpe (M000083); any pass would have to come from the base.",
 rationale="Computed by summ_r2.py from the series files of E000110, E000108, E000116, E000112, E000111; output summary_r2.txt. M000083 supplies the gate arithmetic (paired SE 0.859 on a 355-day slice).",
 refs=["E000110", "E000108", "E000116", "E000112", "E000111", "M000083"],
 evidence=dict(artifact=D + "summary_r2.txt", command="uv run --with numpy python summ_r2.py (run inside groups/A/seat-2)",
  quotes=["WINDOWS r2_R1_k050 minus r2_R1_base: windows with gain above one SE 4 of 4",
          "start 80: days differing 30, gain 0.723 +- 0.339 bp/day (t 2.13), Sharpe base 1.963 tilt 2.236 added 0.273 (se 0.108)",
          "start 435: days differing 38, gain 1.913 +- 0.567 bp/day (t 3.38), Sharpe base 1.784 tilt 2.574 added 0.790 (se 0.178)",
          "start 790: days differing 32, gain 1.166 +- 0.477 bp/day (t 2.44), Sharpe base 2.379 tilt 2.926 added 0.547 (se 0.168)",
          "start 1145: days differing 44, gain 1.579 +- 0.511 bp/day (t 3.09), Sharpe base 0.469 tilt 1.176 added 0.707 (se 0.275)",
          "with those five days set to the base return: gain 1.0194 bp/day (was 1.2735), se 0.1983, t 5.14 ; Sharpe added 0.4347 (was 0.5482)"]),
 tags=["f05", "burst", "red-team", "slice-power"])
M["p6"] = dict(kind="fact", author="A.2", round=2,
 subtask="Does the trailing-median f05 burst detector trade on false bursts when f05 is rescaled, and does the tilt reduce to the base when bursts disappear, lose their information or change sign?",
 result="Own simulation on modified dev data from day 750 (replica of the evaluator bookkeeping; NOT evaluator scores), candidate r2_R1_k050.py against r2_R1_base.py, days 750-1499. (1) f05 multiplied by 3 from day 750: 41 days flagged, the same 41 as on the original data, 0 false flags, daily series identical to the unmodified run (+1.369 bp/day over base). (2) Bursts removed (burst rows rescaled to the median spread): 0 flagged, book equals the base on every day, difference exactly 0. (3) Bursts kept but their f05 rows permuted across assets (no information): the tilt keeps trading them with the learned positive sign and loses 0.517 bp/day to the base (se 0.249, t -2.07), Sharpe 1.283 against 1.526: the cost of 41 uninformative round trips. (4) f05 sign flipped from day 750: the learned sign never turns in 750 days (41 wrong-side bursts against 43 earlier right-side ones in an all-history mean): -2.437 bp/day against the base (t -6.25), Sharpe 0.377 against 1.526. So the detector is scale-robust and silent without bursts, but the sign rule as built (mean over ALL past bursts) does not adapt within a 355-day slice; on a held-out split it starts with 84 or more dev bursts in memory and is in effect a fixed positive sign.",
 rationale="Computed by sim_r2.py with r2lib.py; output sim_r2.txt. M000045 is the round-1 stress test of adaptive rules that this repeats for the burst component; M000013 the detector.",
 refs=["M000045", "M000013"],
 evidence=dict(artifact=D + "sim_r2.txt", command="uv run --with numpy python sim_r2.py (run inside groups/A/seat-2)",
  quotes=["SIM f05 x3 from day 750 [r2_R1_k050.py]: days 750-1499: flagged 41 (original data 41), false flags 0",
          "SIM bursts removed from day 750 (burst rows rescaled to the median spread) [r2_R1_k050.py]: days 750-1499: flagged 0 (original data 41), false flags 0",
          "days where tilt book differs from base 0 ; tilt minus base 0.0000 bp/day",
          "tilt minus base -0.5167 bp/day se 0.2491 t -2.07 ; Sharpe base 1.5262 tilt 1.2827",
          "tilt minus base -2.4373 bp/day se 0.3900 t -6.25 ; Sharpe base 1.5262 tilt 0.3769",
          "first burst day traded with the learned negative sign: None ; bursts traded on the wrong side before that: 41"]),
 tags=["f05", "burst", "detector", "simulation", "red-team"])
for k, v in M.items():
    json.dump(v, open("msgs2/%s.json" % k, "w"), indent=1)
    print(k, len(v["result"]), len(v["subtask"]))
