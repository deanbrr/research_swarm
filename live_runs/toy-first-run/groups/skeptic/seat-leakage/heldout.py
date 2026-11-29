"""Held-out-half means of the evaluator's per-unit dev scores (from ledger/series files written by SW eval)."""
import json, math
S = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/ledger/series/"
def load(e):
    d = json.load(open(S + e + ".json"))
    if isinstance(d, dict):
        for k in ("unit_scores", "scores", "series", "units"):
            if k in d: d = d[k]; break
    return [float(x["score"]) if isinstance(x, dict) else float(x) for x in d]
full = load("E000006")
masks = {"E000044": ("fit rows 0-249", lambda i: i >= 250), "E000045": ("fit rows 250-499", lambda i: i < 250),
         "E000046": ("fit even rows", lambda i: i % 2 == 1), "E000047": ("fit odd rows", lambda i: i % 2 == 0)}
tot = []
for e, (name, m) in masks.items():
    v = load(e); ix = [i for i in range(len(v)) if m(i)]
    ho = [v[i] for i in ix]; fu = [full[i] for i in ix]; d = [p - q for p, q in zip(ho, fu)]
    mean = lambda z: sum(z) / len(z)
    se = math.sqrt(sum((x - mean(d)) ** 2 for x in d) / (len(d) - 1) / len(d))
    seh = math.sqrt(sum((x - mean(ho)) ** 2 for x in ho) / (len(ho) - 1) / len(ho))
    tot.append(mean(ho))
    print(f"[heldout] {e} {name}: mean unit score on the {len(ix)} rows NOT fitted = {mean(ho):+.4f} (se {seh:.4f}); full-fit candidate E000006 on the same rows = {mean(fu):+.4f}; paired difference = {mean(d):+.4f} (se {se:.4f})")
print(f"[heldout] mean of the four held-out-half means = {sum(tot)/4:+.4f}; full-fit in-sample dev score E000006 = {sum(full)/len(full):+.4f}")
