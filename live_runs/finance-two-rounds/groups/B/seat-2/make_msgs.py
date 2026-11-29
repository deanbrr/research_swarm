"""Writes the blackboard messages of B.2, stage r1e1, as JSON files into msgs/."""
import json, pathlib, sys

out = pathlib.Path(sys.argv[1]) / "msgs"
out.mkdir(exist_ok=True)
A = "groups/B/seat-2/analysis.txt"
CMD = ("uv run --no-project --with numpy python -I groups/B/seat-2/analyze.py groups/B/seat-2 "
       "<public data dir>/train.npz > groups/B/seat-2/analysis.txt")
FA = "file:groups/B/seat-2/analysis.txt"
FT = "file:groups/B/seat-2/turnover_thirds.txt"

M = {}
M["m1"] = dict(
    kind="result", author="B.2", round=1,
    subtask="What does reference score R2 (equal-weight within-day z-scores of f01 and f03) earn on dev in the incumbent's rank-linear construction, next to R1 (f03 alone)?",
    result=("Rank-linear, gross 1, no smoothing, dev split. R2 (E000012): net Sharpe 3.9195, gross Sharpe 5.6292, "
            "turnover 0.3729, annual vol 0.0551, break-even cost 32.97 bp, net Sharpe by third 4.088/4.286/3.407, "
            "active_fraction 1.0. R1 = incumbent construction on f03 (E000007): net 0.2671, gross 2.2414, turnover "
            "0.4231, annual vol 0.0540, break-even 11.35 bp, thirds 0.240/1.129/-0.561. Correlation of daily net "
            "returns with the equal-weight market (derived from the series files, not a score): R1 -0.0131, R2 "
            "-0.0356. These two evaluations are the paired references for all B.2 construction variants."),
    rationale="E000012 is R2 rank-linear, E000007 is R1 rank-linear (same behaviour as the incumbent). M000004 is the scout evidence on f01 and f03 behind the two reference scores. Market correlations are lines of analysis.txt.",
    refs=["E000012", "E000007", "M000004", FA], evidence={"eval_id": "E000012"},
    tags=["reference", "construction", "R2", "rank-linear"])
M["m2"] = dict(
    kind="result", author="B.2", round=1,
    subtask="Does replacing rank-linear weights by within-day z-score weights clipped at 2 raise dev net Sharpe for a fixed forecast (f03, or z(f01)+z(f03)) without smoothing?",
    result=("Weights = clip(within-day z-score of the score, -2, 2), gross 1. Dev, paired against rank-linear on the "
            "same score. R2: net 4.1149 vs 3.9195 (E000024 vs E000012), gross Sharpe 5.7776 vs 5.6292, turnover "
            "0.3868 vs 0.3729, annual vol 0.0588 vs 0.0551, break-even 34.81 vs 32.97 bp; Sharpe difference +0.1955, "
            "paired SE 0.0820 (t +2.38); difference by third +0.087/+0.400/+0.115. R1: net 0.4534 vs 0.2671 (E000015 "
            "vs E000007), gross 2.3992 vs 2.2414, turnover 0.4441 vs 0.4231; difference +0.1864, paired SE 0.0807 "
            "(t +2.31); by third +0.159/+0.351/+0.062. Gross exposure 1.0 and active_fraction 1.0 in all four; gross "
            "Sharpe rises as well, so it is not a cost effect. Turnover per third (local replay, whose whole-period "
            "figure equals the evaluator's): R1 0.4467/0.4468/0.4387, R2 0.3863/0.3912/0.3830; largest single weight "
            "0.086 against 0.049 for rank-linear. Caveats: 5 construction variants were evaluated on each reference "
            "(clip 2, clip 3, top/bottom 8, inverse vol, beta removal); their paired gains span -0.010..+0.213 on R1 "
            "and -0.391..+0.199 on R2; clip 2 and clip 3 are near twins; the two references share f03, so the two "
            "t-values are not independent; the smallest third-level gains (+0.062, +0.087) were not tested "
            "individually. The paired SE is a delta-method figure computed from the evaluator's daily series, not an "
            "evaluator output. The selection outcome is reported separately."),
    rationale="E000024/E000015 are the clipped-z books; E000012/E000007 the rank-linear references. Paired statistics are lines of analysis.txt (analyze.py); turnover by third and weight concentration from turnover_thirds.txt. M000004 (f03 effect concentrated in the top quintile) motivated the shape test.",
    refs=["E000024", "E000015", "E000012", "E000007", "M000004", FA, FT, "file:groups/B/seat-2/template.py"],
    evidence={"eval_id": "E000024"}, tags=["weight-shape", "clipped-z", "construction", "paired-test"])
M["m3"] = dict(
    kind="dead_end", author="B.2", round=1,
    subtask="Does an equal-weighted top-8 / bottom-8 book beat rank-linear weights for the same forecast on dev?",
    result=("No. On R1 (f03) the top/bottom-8 book has turnover 0.5265, above the 0.5 hard limit (E000022, health.ok "
            "false), with net 0.4275 vs 0.2671 and paired difference +0.1604, SE 0.2123 (t +0.76). On R2 "
            "(z(f01)+z(f03)) it loses: net 3.5291 vs 3.9195 (E000026 vs E000012), gross Sharpe 5.0862 vs 5.6292, "
            "turnover 0.4641 vs 0.3729, annual vol 0.0754 vs 0.0551; paired difference -0.3905, SE 0.2086 (t -1.87), "
            "negative in every third (-0.127/-0.375/-0.633). Turnover by third on R1 (local replay): "
            "0.5308/0.5302/0.5185."),
    rationale="E000022 (R1) and E000026 (R2) are the top/bottom-8 books; E000007 and E000012 the rank-linear references. Paired figures quoted from analysis.txt; turnover by third from turnover_thirds.txt.",
    refs=["E000022", "E000026", "E000007", "E000012", FA, FT],
    evidence={"artifact": A, "command": CMD, "quotes": [
        "r1_tb8_v0_b0_l0 E000022 net=0.4275 gross=2.2411 to=0.5265",
        "r2_tb8_v0_b0_l0 E000026 net=3.5291 gross=5.0862 to=0.4641",
        "d=-0.3905 se=0.2086 t=-1.87"]},
    tags=["weight-shape", "top-bottom", "turnover-limit"])
M["m4"] = dict(
    kind="dead_end", author="B.2", round=1,
    subtask="Does dividing the weights by trailing per-asset volatility (inverse-vol risk weighting) raise dev net Sharpe for a fixed forecast?",
    result=("No measurable gain. Rank-linear weights divided by the standard deviation of the last 500 rows of "
            "returns_hist (no adjustment before 60 rows), re-demeaned, gross 1. R1: net 0.2567 vs 0.2671 (E000028 vs "
            "E000007), paired difference -0.0104, SE 0.0571 (t -0.18). R2: net 3.9432 vs 3.9195 (E000030 vs E000012), "
            "difference +0.0237, SE 0.0591 (t +0.40). Gross Sharpe rises slightly (2.3044 vs 2.2414; 5.7193 vs "
            "5.6292) and annual vol falls (0.0521 vs 0.0540; 0.0533 vs 0.0551); turnover unchanged (0.4232, 0.3749). "
            "Alignment check: dropping the most recent row of returns_hist from the estimate gives R2 net 3.9438 "
            "(E000040) against 3.9432, so there is no dependence on the last row. One window (500) was tried."),
    rationale="E000028/E000030 are the inverse-vol books, E000040 the lagged-window check, E000007/E000012 the references. M000002 reported the 1.84 vol ratio and its persistence that motivated the test. Paired figures quoted from analysis.txt.",
    refs=["E000028", "E000030", "E000040", "E000007", "E000012", "M000002", FA],
    evidence={"artifact": A, "command": CMD, "quotes": [
        "r1_rank_v1_b0_l0 E000028 net=0.2567 gross=2.3044 to=0.4232",
        "d=-0.0104 se=0.0571 t=-0.18",
        "r2_rank_v1_b0_l0 E000030 net=3.9432 gross=5.7193 to=0.3749",
        "d=+0.0237 se=0.0591 t=+0.40"]},
    tags=["risk-weighting", "inverse-volatility", "construction"])
M["m5"] = dict(
    kind="dead_end", author="B.2", round=1,
    subtask="Does removing the book's beta to the equal-weight market (trailing betas from returns_hist) raise dev net Sharpe for a fixed forecast, and how correlated with the market is the book before and after?",
    result=("Fails the both-references test. Betas from the last 500 rows of returns_hist to the equal-weight market "
            "(none before 60 rows); rank-linear weights projected orthogonal to the demeaned beta vector, gross 1. "
            "R2: net 4.0623 vs 3.9195 (E000034 vs E000012), paired difference +0.1429, SE 0.0694 (t +2.06), by third "
            "+0.143/+0.036/+0.249. R1: net 0.3529 vs 0.2671 (E000032 vs E000007), difference +0.0858, SE 0.0720 "
            "(t +1.19), by third +0.200/-0.063/+0.134. Turnover 0.3797 vs 0.3729 (R2), 0.4305 vs 0.4231 (R1). The "
            "unadjusted books were already nearly uncorrelated with the market: correlation of daily net returns "
            "with the dev equal-weight market is -0.0131 (R1) and -0.0356 (R2) before, -0.0077 and -0.0391 after, so "
            "the adjustment did not reduce a measurable market exposure. Alignment check: dropping the last row of "
            "returns_hist gives R2 net 4.0621 (E000039) and R1 0.3495 (E000042), within 0.004 of the unlagged runs. "
            "Not combined with other components because it did not clear two paired SE on R1."),
    rationale="E000032/E000034 are the beta-removed books, E000039/E000042 the lagged-window checks, E000007/E000012 the references. M000002 reported the single common factor and beta persistence. Paired figures and market correlations quoted from analysis.txt (derived from the evaluator's series files).",
    refs=["E000032", "E000034", "E000039", "E000042", "E000007", "E000012", "M000002", FA],
    evidence={"artifact": A, "command": CMD, "quotes": [
        "r1_rank_v0_b1_l0 E000032 net=0.3529 gross=2.3471 to=0.4305",
        "d=+0.0858 se=0.0720 t=+1.19 | d_thirds=[0.2, -0.063, 0.134] | corr_mkt=-0.0077",
        "r2_rank_v0_b1_l0 E000034 net=4.0623 gross=5.8116 to=0.3797",
        "d=+0.1429 se=0.0694 t=+2.06 | d_thirds=[0.143, 0.036, 0.249] | corr_mkt=-0.0391"]},
    tags=["beta-neutral", "common-factor", "construction"])
M["m6"] = dict(
    kind="dead_end", author="B.2", round=1,
    subtask="Is a looser clip (within-day z-score clipped at 3) better than a clip at 2 as a weight shape for a fixed forecast on dev?",
    result=("Not distinguishable from the clip at 2, and it fails the each-third test on R2. R2: net 4.1183 (E000025) "
            "vs 4.1149 for clip 2 and 3.9195 rank-linear; paired difference to rank-linear +0.1989, SE 0.1009 "
            "(t +1.97), by third -0.044/+0.442/+0.212. R1: net 0.4800 (E000019) vs 0.4534 for clip 2 and 0.2671 "
            "rank-linear; difference +0.2129, SE 0.0970 (t +2.20), by third +0.137/+0.463/+0.059. Turnover is higher "
            "than with clip 2 (R1 0.4514 vs 0.4441, R2 0.3925 vs 0.3868) and the largest single weight reaches 0.116 "
            "(local replay) against 0.086 for clip 2."),
    rationale="E000025/E000019 are the clip-3 books; E000024/E000015 clip 2; E000012/E000007 rank-linear. Paired figures quoted from analysis.txt, weight concentration from turnover_thirds.txt.",
    refs=["E000025", "E000019", "E000024", "E000015", "E000012", "E000007", FA, FT],
    evidence={"artifact": A, "command": CMD, "quotes": [
        "r2_z3_v0_b0_l0 E000025 net=4.1183 gross=5.7705 to=0.3925",
        "d=+0.1989 se=0.1009 t=+1.97 | d_thirds=[-0.044, 0.442, 0.212]",
        "r1_z3_v0_b0_l0 E000019 net=0.4800 gross=2.4319 to=0.4514"]},
    tags=["weight-shape", "clipped-z", "construction"])
M["m7"] = dict(
    kind="result", author="B.2", round=1,
    subtask="Does the clipped-z (clip 2) book on R2 = z(f01)+z(f03), no smoothing, beat the incumbent on the selection split?",
    result=("No. One selection look (E000046): coarse score 0.0 (bucket step 0.8418; the incumbent's coarse score is "
            "-0.8418), beats_incumbent_by_one_paired_se = false, health ok. The same file scores net 4.1149 on dev "
            "(E000024). This look cannot separate the weight shape from the forecast: the fall from dev to selection "
            "is many times the +0.1955 dev gain attributed to the shape, so the reply mostly describes R2 on the "
            "selection days. The rank-linear R2 book was not taken to selection, so no paired shape comparison "
            "exists there. No second look was taken and nothing was tuned on this reply."),
    rationale="E000046 is the selection evaluation of the candidate scored on dev as E000024 (file groups/B/seat-2/cands/r2_z2_v0_b0_l0.py).",
    refs=["E000046", "E000024", "file:groups/B/seat-2/cands/r2_z2_v0_b0_l0.py"],
    evidence={"eval_id": "E000046"}, tags=["selection", "clipped-z", "R2", "generalisation"])

for k, v in M.items():
    (out / (k + ".json")).write_text(json.dumps(v, indent=1))
print("wrote", len(M))
