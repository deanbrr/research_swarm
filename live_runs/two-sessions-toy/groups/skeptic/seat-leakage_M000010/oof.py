import json, sys, math
L = sys.argv[1]
def load(e):
    s = json.load(open(f"{L}/{e}.json"))
    return dict(zip(s["unit_ids"], s["unit_scores"]))
full, h1, h2 = load("E000013"), load("E000014"), load("E000015")
ids = sorted(full)
first, second = ids[:250], ids[250:]
def stats(d):
    n = len(d); m = sum(d)/n; sd = math.sqrt(sum((x-m)**2 for x in d)/(n-1)); return m, sd/math.sqrt(n)
def mean(s, u): return sum(s[i] for i in u)/len(u)
print(f"units {len(ids)} first {first[0]}..{first[-1]} second {second[0]}..{second[-1]}")
print(f"full-fit E000013 mean unit score: rows 0-249 {mean(full,first):.4f}  rows 250-499 {mean(full,second):.4f}")
print(f"half1-fit E000014 (fit on rows 0-249): in-fit rows 0-249 {mean(h1,first):.4f}  held-out rows 250-499 {mean(h1,second):.4f}")
print(f"half2-fit E000015 (fit on rows 250-499): held-out rows 0-249 {mean(h2,first):.4f}  in-fit rows 250-499 {mean(h2,second):.4f}")
oof = [h2[i] for i in first] + [h1[i] for i in second]
m, se = stats(oof); print(f"cross-fit held-out unit score over all 500 rows: mean {m:.4f} se {se:.4f}")
d = [full[i]-o for i, o in zip(first+second, oof)]
m, se = stats(d); print(f"in-sample minus cross-fit held-out (optimism), paired: mean {m:.4f} se {se:.4f}")
