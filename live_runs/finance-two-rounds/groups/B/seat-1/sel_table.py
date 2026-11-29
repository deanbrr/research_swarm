"""2x2 of coarse selection scores. Three cells from this seat's evaluator replies; f01 daily is copied from M000025 (group A, E000045)."""
import json
STEP = 0.8417732500909205
def cell(p):
    j = json.load(open(p)); return j["id"], j["cand_id"], j["public_score"], j["feedback"]["beats_incumbent_by_one_paired_se"], j["health"]["ok"]
c = {"f01_a025": cell("evals_r2/sel_pa_F01_a0p25.json"), "R2_daily": cell("evals_r2/sel_pa_R2_a1p0.json"), "R2_a025": cell("evals_selection_pa_R2_a0p25.json"),
     "f01_daily": ("E000045", "1504cd413fee", -0.8417732501, False, True)}
INC = -0.8417732501
b = {}
for k in ("f01_daily", "f01_a025", "R2_daily", "R2_a025"):
    e, cid, s, bt, h = c[k]; b[k] = int(round(s / STEP))
    print("selection cell %s: eval=%s cand=%s coarse=%.10f bucket=%d buckets_above_incumbent=%d beats_incumbent_by_one_paired_se=%s health_ok=%s" % (k, e, cid, s, b[k], b[k] - int(round(INC / STEP)), bt, h))
print("trade-rate step in buckets: f01 %d ; R2 %d" % (b["f01_a025"] - b["f01_daily"], b["R2_a025"] - b["R2_daily"]))
print("forecast step in buckets (R2 minus f01): daily %d ; a=0.25 %d" % (b["R2_daily"] - b["f01_daily"], b["R2_a025"] - b["f01_a025"]))
print("both a=0.25 cells strictly above both daily cells: %s" % (min(b["f01_a025"], b["R2_a025"]) > max(b["f01_daily"], b["R2_daily"])))
print("both R2 cells strictly above both f01 cells: %s" % (min(b["R2_daily"], b["R2_a025"]) > max(b["f01_daily"], b["f01_a025"])))
print("both trade-rate steps >= 2 buckets: %s ; both forecast steps >= 2 buckets: %s" % (
    b["f01_a025"] - b["f01_daily"] >= 2 and b["R2_a025"] - b["R2_daily"] >= 2, b["R2_daily"] - b["f01_daily"] >= 2 and b["R2_a025"] - b["f01_a025"] >= 2))
