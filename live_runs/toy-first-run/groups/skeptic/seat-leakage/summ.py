"""Partition the evaluator's per-unit dev scores (ledger series files) into fitted vs never-fitted rows."""
import json, sys, math
R, W = sys.argv[1], sys.argv[2]
def ser(e):
    d = json.load(open(R + "/ledger/series/%s.json" % e)); return dict(zip(d["unit_ids"], d["unit_scores"]))
def ms(v):
    n = len(v); m = sum(v) / n; sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)); return m, sd / math.sqrt(n), n
P = json.load(open(W + "/partition.json")); F = json.load(open(W + "/folds.json"))
s = ser("E000043")
a = ms([s[i] for i in P["support"]]); b = ms([s[i] for i in P["held"]])
print("ORIGINAL 86b78d962e04 (E000043): per-unit score mean on its 400 support rows %.4f (se %.4f, n %d)" % a)
print("ORIGINAL 86b78d962e04 (E000043): per-unit score mean on the 100 rows it never fitted %.4f (se %.4f, n %d)" % b)
print("ORIGINAL gap never-fitted minus support %.4f, unpaired se %.4f, z %.2f" % (b[0] - a[0], math.hypot(a[1], b[1]), (b[0] - a[0]) / math.hypot(a[1], b[1])))
evs = ["E000049", "E000050", "E000051", "E000052", "E000053"]
oof = {}; ins = []
for k, e in enumerate(evs):
    sk = ser(e); f = set(F["fold%d" % k])
    o = ms([sk[i] for i in f]); n_ = ms([sk[i] for i in sk if i not in f])
    print("fold%d %s: left-out rows %.4f (se %.4f, n %d); fitted rows %.4f (n %d)" % (k, e, o[0], o[1], o[2], n_[0], n_[2]))
    for i in f: oof[i] = sk[i]
    ins.append(n_[0])
o = ms(list(oof.values()))
print("POOLED out-of-fold per-unit score over all %d dev rows: %.4f (se %.4f)" % (o[2], o[0], o[1]))
print("mean in-fit score across the five refits: %.4f; optimism (in-fit minus out-of-fold) %.4f" % (sum(ins) / 5, sum(ins) / 5 - o[0]))
d = [oof[i] - s[i] for i in P["support"]]; m = ms(d)
print("on the 400 support rows, out-of-fold refit score minus original in-fit score: %.4f (paired se %.4f)" % (m[0], m[1]))
d = [oof[i] - s[i] for i in P["held"]]; m = ms(d)
print("on the 100 never-fitted rows, out-of-fold refit score minus original score: %.4f (paired se %.4f)" % (m[0], m[1]))
for e in ["E000054", "E000055"]:
    sk = ser(e); a = ms([sk[i] for i in P["support"]]); b = ms([sk[i] for i in P["held"]])
    print("PLACEBO shuffled-y refit %s: support rows %.4f (se %.4f); never-fitted rows %.4f (se %.4f)" % (e, a[0], a[1], b[0], b[1]))
