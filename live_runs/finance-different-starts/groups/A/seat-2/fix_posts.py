import json

p = "post/s2_m05_lag.json"
d = json.load(open(p))
a = ("The lagged rule is still +4.76 above the incumbent's 0.2671 (E000014) on dev. A rule that used a return row it is "
     "not entitled to would lose most of its score under this shift; this one loses 5%, in line with the persistence of "
     "the two smoothed features.")
b = ("The lagged rule scores 5.0291 where the incumbent scores 0.2671 (E000014). A rule that used a return row it is "
     "not entitled to would lose most of its score under this shift; this one loses 0.28 of 5.31, in line with the "
     "persistence of the two smoothed features.")
assert d["result"].count(a) == 1
d["result"] = d["result"].replace(a, b)
json.dump(d, open(p, "w"), indent=2)

p = "post/s2_m03_memory125.json"
d = json.load(open(p))
a = ("Not tried with the evaluator: memories above 250, exponential forgetting, slopes floored at zero or shrunk by their "
     "standard error (private replica only: no gain for the last two under a dead signal, a large loss for a floor under "
     "a sign reversal).")
b = ("Not tried with the evaluator: memories above 250, exponential forgetting, slopes floored at zero or shrunk by their "
     "standard error, a break date other than day 750, a signal that reverses instead of stopping.")
assert d["result"].count(a) == 1
d["result"] = d["result"].replace(a, b)
json.dump(d, open(p, "w"), indent=2)
for p in ("post/s2_m03_memory125.json", "post/s2_m04_method_break.json", "post/s2_m05_lag.json"):
    d = json.load(open(p))
    print(p, len(d["subtask"]), len(d["result"]), len(d["rationale"]))
