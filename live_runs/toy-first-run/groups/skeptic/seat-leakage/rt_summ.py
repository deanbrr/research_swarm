"""Held-out-fold means of the evaluator's per-unit dev scores for the red-team fold variants (series files written by SW eval)."""
import json, math
S = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/ledger/series/"
def load(e):
    d = json.load(open(S + e + ".json")); assert d["unit_ids"] == [f"train-{i:04d}" for i in range(500)]
    return [float(x) for x in d["unit_scores"]]
folds = json.load(open("rt_folds.json"))
ids = {t: [json.load(open(f"rt_eval_{t}{k}.json"))["id"] for k in range(5)] for t in ("nest", "tanh", "five")}
full = load("E000006")
mean = lambda z: sum(z) / len(z)
se = lambda z: math.sqrt(sum((x - mean(z)) ** 2 for x in z) / (len(z) - 1) / len(z))
oof = {}
for t in ids:
    v = [None] * 500
    for k, e in enumerate(ids[t]):
        s = load(e)
        for i in folds[k]: v[i] = s[i]
        print(f"[fold] {t} fold {k} {e}: mean unit score on its 100 held-out rows = {mean([s[i] for i in folds[k]]):+.4f}; on its 400 fitting rows = {mean([s[i] for i in range(500) if i not in set(folds[k])]):+.4f}")
    oof[t] = v
    print(f"[oof] {t}: mean of out-of-fold unit scores over all 500 rows = {mean(v):+.4f} (se {se(v):.4f}) evals {','.join(ids[t])}")
print(f"[oof] full-fit champion E000006 in-sample mean unit score = {mean(full):+.4f} (se {se(full):.4f})")
for x, yv, lab in (("nest", "full", "nested-selection out-of-fold minus champion in-sample"), ("tanh", "full", "fixed-tanh out-of-fold minus champion in-sample"),
                   ("nest", "tanh", "nested-selection minus fixed-tanh, both out-of-fold"), ("nest", "five", "nested-selection minus five-term, both out-of-fold"),
                   ("tanh", "five", "fixed-tanh minus five-term, both out-of-fold")):
    p = oof[x]; q = full if yv == "full" else oof[yv]; d = [u - w for u, w in zip(p, q)]
    print(f"[paired] {lab}: mean = {mean(d):+.4f} (se over rows {se(d):.4f}, z {mean(d)/se(d):+.2f})")
