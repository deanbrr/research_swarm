from post import quote, write
A = "groups/I/seat-7/"
PY = "uv run --no-project --python 3.12 --with numpy --with scipy python -B "
write("m4_slope_fact", {
 "kind": "fact", "author": "I.7", "round": 1,
 "subtask": "Forecast-verification check: is the reliability slope b of (loss - running rate) on a cue-based departure d above 1/2 out of sample, and does damping departures by an out-of-sample slope behave as the Brier decomposition says?",
 "result": "Forecasts made from history only (walk-forward years 5-14, n=374), slope b of (loss - r) on d with decision years as clusters: all 11 notes at face value b=+0.530 (se 0.150); five large-sample notes at face value b=+0.830 (0.219); notes as priors updated on history b=+0.750 (0.178); the same with a damping factor from leave-one-year-out forecasts inside the known history b=+0.898 (0.242). Leave-three-years-out forecasts (n=570, about 456 known outcomes): +0.479 (0.107), +0.770 (0.144), +0.781 (0.147), +0.927 (0.184). The evaluator agrees with the algebra gain=(2b-1)*mean(d^2): at b about 1/2 the paired gain is +0.003428 with t over years +0.201 (E000007); damping left the paired gain about unchanged (+0.018330 undamped E000006, +0.019018 damped E000004; difference +0.000688 per deal) and raised t over the ten yearly sums from +1.339 to +1.690. The damping factor the candidate learned ran from 0.66 to 1.00 walk-forward and 0.73 to 0.85 with about 456 outcomes; 12 coefficients on 456 outcomes give b=V/(V+k*UNC/m)=0.78 for V=0.02.",
 "rationale": "Slopes from slope_check.py (replay of the candidates on train.npz under the evaluator's protocol; it prints slopes and departure sizes, no scores). Paired gains and t from pairs.py on the evaluator's per-deal series of E000004, E000006, E000007 against the incumbent's E000001.",
 "refs": ["E000004", "E000006", "E000007", "E000001", "file:" + A + "slope_check.txt", "file:" + A + "pairs1.txt"],
 "evidence": {"artifact": A + "slope_check.txt", "command": PY + A + "slope_check.py",
   "quotes": [quote("slope_check.txt", "all 11 notes at face value, a=1 (E000007)"), quote("slope_check.txt", "notes as priors + data, a=1 (E000006)"),
              quote("slope_check.txt", "notes as priors + data, LOYO damping (E000004)")]},
 "tags": ["reliability-slope", "damping", "brier-decomposition"]})
write("m5_null_pipeline", {
 "kind": "fact", "author": "I.7", "round": 1,
 "subtask": "No-skill null for the whole pipeline: with outcomes shuffled inside each decision year, how much walk-forward gain over the running loss rate does the notes-as-priors candidate produce by itself?",
 "result": "300 draws, loss/multiple/add_ons permuted among the resolved deals of the same decision year, candidate re-run walk-forward on years 5-14 each time (prior update, leave-one-year-out damping and centring all repeated inside the null): null gain per deal mean -0.003255, sd 0.003007, 95th percentile +0.000857, 99th +0.002857, max +0.004495; null t over years mean -1.089, 95th percentile +0.353, max +1.903. On the real outcomes the same replay gives +0.019968 and t +2.385 (identical to the evaluator: E000009 minus E000001), above 300 of 300 null draws on both. Not inside the null: two settings I chose offline (small-sample notes halved, damping times 0.9).",
 "rationale": "Computed by null_pipeline.py on train.npz under the evaluator's protocol; a null distribution cannot be had from the evaluator, so these are replay diagnostics, the real-data line matches E000009 against E000001.",
 "refs": ["E000009", "E000001", "file:" + A + "null_pipeline.txt"],
 "evidence": {"artifact": A + "null_pipeline.txt", "command": PY + A + "null_pipeline.py " + A + "cand_base.py 300 ss_discount=0.5 a_scale=0.9",
   "quotes": [quote("null_pipeline.txt", "null (outcomes shuffled"), quote("null_pipeline.txt", "real gain exceeds"), quote("null_pipeline.txt", "real t_year exceeds"), quote("null_pipeline.txt", "null: t_year")]},
 "tags": ["no-skill-null", "permutation", "screening"]})
write("m6_dead_sector", {
 "kind": "dead_end", "author": "I.7", "round": 1,
 "subtask": "Do sector effects (eight shrunk sector intercepts) add to the note-cue loss model, once the screen that suggested them is repeated under a null?",
 "result": "Not shown. Sector effects came out of my own screen of about 20 non-note fields (sector 3: z=-2.83). In leave-three-years-out replay they add +0.003010 per deal. Null with the screen repeated: 150 draws, each the best of 20 random 8-level factors by in-sample chi-square, given the same shrunk intercepts: increment mean +0.001465, sd 0.001382, 95th percentile +0.003626, max +0.007268. The real increment exceeds 134 of 150 draws; the real factor's chi-square (14.352 on 7 df) is below the median of the screened random factors (14.834). A screened random factor 'adds' +0.0015 on average, so cross-validating after screening overstates by about half the apparent gain. Sector effects left out of the candidate.",
 "rationale": "null_sector.py on train.npz; replay diagnostics of an increment, not candidate scores. M000001 holds the screen (sector 3 z=-2.83).",
 "refs": ["M000001", "file:" + A + "null_sector.txt"],
 "evidence": {"artifact": A + "null_sector.txt", "command": PY + A + "null_sector.py " + A + "cand_base.py 150",
   "quotes": [quote("null_sector.txt", "block-CV gain without sector effects"), quote("null_sector.txt", "null (best of 20"), quote("null_sector.txt", "null: chi-square"), quote("null_sector.txt", "real increment exceeds"), quote("null_sector.txt", "in-sample chi-square")]},
 "tags": ["screening", "sector", "artificial-skill"]})
write("m7_result_b", {
 "kind": "result", "author": "I.7", "round": 1,
 "subtask": "Notes-as-priors loss model with the two small-sample notes (N02, N12) entered at half their claimed log-odds and departures damped to 0.9 of the leave-one-year-out reliability slope: dev result",
 "result": "Candidate b_map_loyo_r1.py = v5_map_loyo.py (M000002) with two changes fixed before this run: prior means of N02 and N12 halved (64 and 48 deals; screened results), and the issued amplitude set to 0.9 of the estimated slope. Paired against the incumbent's E000001 from the evaluator's per-deal series: mean gain per deal +0.019968, yearly sums positive in 9 of 10 years, t over years +2.385 (v5: +0.019018, 7 of 10, +1.690). Evaluator calibration line: intercept -0.006, slope 0.935 (v5: -0.165, 0.726).",
 "rationale": "Scored as E000009. E000004 (M000002) is the version before the two changes; E000001 the incumbent reference; pairs_b.txt the paired yearly sums.",
 "refs": ["E000009", "E000004", "M000002", "E000001", "file:" + A + "pairs_b.txt", "file:" + A + "cands/b_map_loyo_r1.py"],
 "evidence": {"eval_id": "E000009"}, "tags": ["notes-as-priors", "reliability-slope", "walk-forward"]})
write("m8_within_year", {
 "kind": "fact", "author": "I.7", "round": 1,
 "subtask": "Is the dev gain of the note-cue model made inside decision years, or by tracking each year's base rate (pooled-climatology check)?",
 "result": "Inside decision years. Walk-forward years 5-14, candidate of E000009: against each year's own loss rate with the departures re-centred inside the year the replayed gain is +0.020780 per deal, against the pooled running rate +0.019968. The share of the variance of d that lies between years is 0.026 (chance level for 10 years of about 37 deals), and the correlation of the yearly mean departure with the year's loss anomaly is -0.104. Yearly loss rate minus running rate ranges from -0.141 to +0.263; the candidate does not forecast any of it.",
 "rationale": "explore6.py on train.npz (replay under the evaluator's protocol; the pooled figure equals E000009 minus E000001).",
 "refs": ["E000009", "E000001", "file:" + A + "explore6.txt"],
 "evidence": {"artifact": A + "explore6.txt", "command": PY + A + "explore6.py",
   "quotes": [quote("explore6.txt", "each year's own loss rate"), quote("explore6.txt", "share of the variance of d"), quote("explore6.txt", "corr(yearly mean d")]},
 "tags": ["base-rate", "within-year", "resolution"]})
