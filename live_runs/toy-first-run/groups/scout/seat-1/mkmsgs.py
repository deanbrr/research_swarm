# Builds the blackboard message files for scout.1 (round 1) in ./msgs
import json, os
H = os.path.dirname(os.path.abspath(__file__))
T = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
S = "groups/scout/seat-1/"
def cmd(k): return f"uv run {S}recon{k}.py {T} > {S}recon{k}.txt"
def art(k): return f"{S}recon{k}.txt"
M = []
def fact(subtask, result, rationale, files, k, quotes, tags):
    M.append({"kind": "fact", "author": "scout.1", "round": 1, "subtask": subtask, "result": result,
              "rationale": rationale, "refs": ["file:" + art(f) for f in files],
              "evidence": {"artifact": art(k), "command": cmd(k), "quotes": quotes}, "tags": tags})

fact("What is the structure, coverage and missingness of the public dev data (train.json)? Any duplicates, nulls or type errors?",
     "train.json is a JSON list of 500 objects, every one with exactly the keys id, a, b, c, y. ids are unique and run train-0000..train-0499 in file order. a, b, c, y are all floats, stored to 6 decimals; zero null or non-finite cells in any column; zero duplicate input triples and zero duplicate rows; every column has 500 distinct values (continuous, no ties, no sentinel codes). No row has y exactly equal to an input.",
     "Measured by recon.py; output in recon.txt (STRUCTURE and LEAKAGE CHECKS sections).",
     [""], "",
     ["rows: 500  keysets: {('a', 'b', 'c', 'id', 'y'): 500}",
      "unique ids: 500  ids in file order equal train-0000..: True",
      "non-finite or null cells: a=0 b=0 c=0 y=0",
      "duplicate input triples: 0  duplicate full rows: 0"],
     ["data", "structure", "missingness", "duplicates"])

fact("What are the marginal distributions and tails of a, b, c and y in the dev data, and are the inputs correlated with each other?",
     "Inputs look like independent standard-normal-like draws: a mean -0.03 sd 1.05, b mean 0.10 sd 0.92, c mean 0.04 sd 1.03; skew within 0.15 of zero and excess kurtosis between -0.25 and -0.03 for all three; ranges about -3.3..3.1; at most one point beyond 3 sd per input. Pairwise input correlations are -0.012 (a,b), +0.011 (a,c), -0.009 (b,c), all inside the +/-0.088 band for zero at n=500. y: mean 0.181, sd 2.73, variance 7.41, skew 0.02, excess kurtosis +1.18 (heavier tails than normal), range -9.90..8.22, 3 points beyond 3 sd and none beyond 4 sd. Raw correlations with y: a +0.806, b -0.269, c -0.007.",
     "Measured by recon.py; output in recon.txt (DISTRIBUTIONS and DEPENDENCE BETWEEN COLUMNS sections).",
     [""], "",
     ["y: mean=0.1807 sd=2.7255 skew=0.016 exkurt=1.182 min=-9.904",
      "train mean of y = 0.180709; variance of y on train (ddof=0) = 7.413663",
      "pearson(a,b) = -0.0122", "pearson(a,y) = +0.8057", "pearson(b,y) = -0.2694", "pearson(c,y) = -0.0067",
      "a: mean=-0.0289 sd=1.0463 skew=0.002 exkurt=-0.134",
      "b: mean=0.1006 sd=0.9176 skew=0.085 exkurt=-0.030"],
     ["data", "distributions", "tails", "correlation"])

fact("Is there dependence on row order (time), drift or a regime change in the dev data, or does the row id carry information about y?",
     "None detected. Correlation with row index is +0.017 (a), +0.028 (b), -0.041 (c), +0.012 (y); band for zero at n=500 is +/-0.088. Lag-1 autocorrelation in file order is -0.008 (a), +0.057 (b), -0.057 (c), -0.020 (y); of lags 1,2,3,5,10 only a lag 2 (+0.101) and c lag 2 (-0.104) leave the band, 2 of 20 tests. Means and sds by fifths of the file show no step; the largest block mean of y is +0.634 in the third fifth against an sd of about 2.7. After removing the fitted a,b structure the residual has correlation -0.025 with row index, lag-1 autocorrelation -0.074, and block sds 0.90..1.12. corr(id number, y) = +0.012. This agrees with the statement in PROBLEM.md that rows are independent draws from one fixed process.",
     "Raw-column order checks from recon.py (recon.txt); residual order check from recon2.py (recon2.txt).",
     ["", "2"], "",
     ["y: corr with row index=+0.0117  acf lags1,2,3,5,10=-0.0196,+0.0304,+0.0794,+0.0365,+0.0041",
      "y fifths by file order: means=-0.032,+0.127,+0.634,+0.087,+0.086  sds=2.608,2.781,2.799,2.789,2.650",
      "corr(id number, y)=+0.0117  corr(id number, linear resid)=+0.0083",
      "approx 95% band for a zero correlation at n=500: +/-0.0877"],
     ["data", "time-dependence", "regime", "leakage", "id"])

fact("Which inputs drive y in the dev data, and with what functional form (linear terms, squares, interactions)?",
     "OLS on all 500 rows (in-sample fit diagnostics, not evaluator scores). Linear in a,b,c: R2 0.717, residual sd 1.45, coefficients a +2.09 (t +33.6), b -0.77 (t -10.9), c -0.05 (t -0.8). The linear residual correlates +0.64 with a*b and +0.29 with a^2, and its spread is larger in the outer quintiles of a and of b (sd about 1.8 vs 1.1). Full quadratic in a,b,c (10 parameters): R2 0.861, residual sd 1.025; only four non-constant terms have |t| > 1: a +2.04 (t +46.1), b -0.77 (t -14.9), a^2 +0.30 (t +9.6), a*b +0.91 (t +20.5); b^2, c^2, a*c, b*c and c all have |t| < 1. Five-parameter model 1, a, b, a^2, a*b: residual sd 1.022, R2 0.861, const +0.006 (se 0.057), a +2.044 (se 0.044), b -0.780 (se 0.050), a^2 +0.298 (se 0.031), a*b +0.900 (se 0.044). Dropping a*b raises residual sd to 1.39; dropping a^2 raises it to 1.11. Coefficients are stable across halves of the file (first 250 vs last 250, even vs odd rows): a 2.01..2.08, b -0.71..-0.85, a^2 0.22..0.36, a*b 0.88..0.96.",
     "Quadratic and linear fits from recon.py (recon.txt); reduced and ablated models from recon2.py (recon2.txt); split-half fits in recon3.txt.",
     ["", "2", "3"], "2",
     ["[reduced a,b,a^2,a*b] resid_sd=1.0216 R2=0.8606 n_params=5  const=+0.0058(se 0.0569)  a=+2.0443(se 0.0438)  b=-0.7797(se 0.0499)  a^2=+0.2978(se 0.0306)  a*b=+0.8999(se 0.0437)",
      "[no a*b: a,b,a^2] resid_sd=1.3905 R2=0.7413",
      "[no a^2: a,b,a*b] resid_sd=1.1138 R2=0.8340"],
     ["signal", "interaction", "quadratic", "functional-form"])

fact("Does input c carry any signal about y in the dev data, linearly, nonlinearly or through interactions?",
     "No signal from c was detected in 500 rows. Pearson(c,y) = -0.007, Spearman +0.004. In the linear fit c has coefficient -0.048 (t -0.8); removing c changes residual sd from 1.4545 to 1.4539. Adding c, c^2, a*c, b*c and a*b*c to the model 1,a,b,a^2,a*b leaves residual sd at 1.024 (vs 1.022 without them) and every c term has |coef| < 0.045 with se 0.03..0.05. The residual of the a,b model has correlation +0.031 with c, -0.022 with c^2, -0.006 with c^3, +0.016 with a*c, -0.031 with b*c, +0.044 with a*b*c (band +/-0.088), and its mean by quintile of c stays within +/-0.05. Residual spread does not depend on |c| (corr -0.055). A leave-one-out 15-nearest-neighbour smoother of that residual on c alone has R2 -0.086, i.e. worse than a constant.",
     "Raw correlations and linear fits from recon.py (recon.txt); c-term augmentation, residual correlations and kNN check from recon2.py (recon2.txt).",
     ["", "2"], "2",
     ["c=+0.0395(se 0.0461)  c^2=-0.0170(se 0.0337)  a*c=+0.0138(se 0.0425)  b*c=-0.0415(se 0.0478)  a*b*c=+0.0335(se 0.0403)",
      "reduced resid by quintile of c: means=-0.043,+0.003,-0.000,+0.048,-0.007  sds=1.103,1.021,1.015,1.065,0.888",
      "leave-one-out 15-NN R2 of reduced resid on (c): -0.0864"],
     ["signal", "noise-feature", "c"])

fact("After fitting y ~ 1 + a + b + a^2 + a*b on the dev data, what does the residual look like: size, tails, outliers, heteroscedasticity, leftover structure?",
     "Residual sd is 1.022 (R2 0.861), so about 14% of the variance of y is unexplained by this form. The residual is close to normal: skew -0.11 (se 0.11), excess kurtosis +0.20 (se 0.22), range -3.11..+3.15, 2 points beyond 3 sd (1.35 expected under a normal), none beyond 4 sd; no gross outliers or data errors (largest five |residuals| are 2.88..3.15). The heavy tails of raw y (excess kurtosis +1.18) and the unequal spread of the linear residual are absent here: residual sd by quintile is 0.96..1.10 over a, 0.96..1.15 over b, 0.89..1.10 over c, and corr(|resid|,|a|) = -0.018, corr(|resid|,|b|) = +0.039. A leave-one-out 15-nearest-neighbour smoother of the residual on (a,b) has R2 -0.023; with the residual permuted the same statistic has mean -0.070, 95th percentile -0.032 and maximum -0.003 over 200 draws, so the observed value sits above the 95th percentile but inside the permutation range: weak evidence of a small leftover (a,b) effect. On (a,b,c) the same smoother gives R2 -0.096.",
     "All numbers from recon2.py; output in recon2.txt (RESIDUAL OF REDUCED MODEL and NEAREST-NEIGHBOUR sections).",
     ["2"], "2",
     ["reduced resid: sd=1.0216 skew=-0.108 exkurt=+0.198 min=-3.110",
      "n|z|>3=2 n|z|>4=0",
      "reduced resid by quintile of a: means=-0.037,+0.229,-0.001,-0.216,+0.025  sds=1.030,0.961,1.104,0.989,0.967",
      "leave-one-out 15-NN R2 of reduced resid on (a,b): -0.0227",
      "same statistic on (a,b) with resid permuted, 200 draws (seed 0): mean=-0.0696 p95=-0.0323 max=-0.0034"],
     ["residual", "noise-floor", "outliers", "heteroscedasticity"])

fact("Is there curvature in a beyond a^2 in the dev data (a cubic or saturating term), and can 500 rows identify its form?",
     "There is a small, statistically visible extra term in a whose form is not identified. Adding a^3 to 1,a,b,a^2,a*b gives a^3 = +0.077 (t +4.1), moves the a coefficient from 2.04 to 1.80, and lowers residual sd only from 1.0216 to 1.0058. The sign and size repeat on disjoint halves: even rows a^3 +0.078 (t +2.4), odd rows +0.081 (t +3.4). Restricted to |a| <= 2 (472 rows) the a^3 coefficient doubles to +0.157 (t +3.3) with a at 1.66, i.e. the cubic coefficient is not stable across the range of a. Replacing a^3 by sin(a) or tanh(a) fits equally well or marginally better: sin(a) -0.73 (t -4.2, residual sd 1.0045), tanh(a) -1.18 (t -4.5, residual sd 1.0024). These three alternatives are indistinguishable inside the data (residual sd within 0.004 of each other) but extrapolate differently for |a| > 3, where train.json has only one row. Other cubic terms are null: b^3 +0.009 (se 0.026), a^2*b -0.020 (se 0.030), a*b^2 +0.023 (se 0.035). |a| in place of a^2 fits slightly worse (residual sd 1.029 vs 1.022).",
     "Split-half and alternative-form fits from recon3.py (recon3.txt); cubic-term block and |a| alternative in recon2.txt.",
     ["3", "2"], "3",
     ["[reduced + a^3] n=500 resid_sd=1.0058  const=-0.0061(t=-0.1)  a=+1.8032(t=+24.7)  b=-0.7793(t=-15.9)  a^2=+0.3089(t=+10.2)  a*b=+0.9121(t=+21.1)  a^3=+0.0768(t=+4.1)",
      "[reduced + a^3, even rows] n=250 resid_sd=0.9770",
      "[reduced + a^3, |a|<=2 only] n=472 resid_sd=1.0053",
      "sin(a)=-0.7320(t=-4.2)", "tanh(a)=-1.1756(t=-4.5)"],
     ["signal", "cubic", "functional-form", "identifiability"])

fact("What leakage routes and extrapolation or health-gate exposure does the dev data present to a careless candidate?",
     "Leakage surface found in the public data is small. (1) The file carries an id field (train-0000..train-0499) next to y; CANDIDATE.md passes only a, b, c to predict, and corr(id number, y) = +0.012, so id is neither available nor informative. (2) No input equals or duplicates y, and there are no repeated input triples, so a lookup table keyed on inputs can only memorise the 500 training rows. (3) Rows show no order dependence, so there is no temporal leak route. (4) Input support is thin in the tails: 28 rows with |a| > 2, 16 with |b| > 2, 9 with |a| > 2 and |b| > 1, 16 with |a| > 1.5 and |b| > 1.5; one row has |a| > 3 and one has |b| > 3. The a*b and a^2 terms are therefore applied hardest in corners that hold few rows. (5) Health gate: the fitted model 1,a,b,a^2,a*b evaluated far outside the data gives +24.2 at (a,b)=(4,4), -20.9 at (-4,4), +50.7 at (6,6), -38.6 at (-6,6), far inside the |prediction| > 1000 limit; y itself spans -9.90..8.22. Not measurable from public data: whether held-out rows share the input distribution of train.json.",
     "Support counts and far-point fitted values from recon2.py (recon2.txt, SUPPORT section); id and duplicate checks in recon.txt.",
     ["2", ""], "2",
     ["rows with |a|>2: 28  |b|>2: 16  |c|>2: 30  |a|>2 and |b|>1: 9  |a|>1.5 and |b|>1.5: 16",
      "(-4,-4)->+14.1; (4,4)->+24.2; (-4,4)->-20.9; (4,-4)->+1.7; (6,6)->+50.7; (-6,6)->-38.6"],
     ["leakage", "extrapolation", "health-gate", "support"])

os.makedirs(os.path.join(H, "msgs"), exist_ok=True)
for i, m in enumerate(M, 1):
    for q in m["evidence"]["quotes"]:
        txt = open(os.path.join(H, os.path.basename(m["evidence"]["artifact"])), encoding="utf-8").read()
        assert q in txt, (i, q)
    assert len(m["result"]) <= 2400 and len(m["subtask"]) <= 300, i
    json.dump(m, open(os.path.join(H, "msgs", f"m{i}.json"), "w", encoding="utf-8"), indent=1)
print("wrote", len(M))
