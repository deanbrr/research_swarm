import sys, json, re
# usage: mk.py <name> key=value ...   -> writes cands/<name>/candidate.py from template.py
name = sys.argv[1]
cfg = {"mode": "avg", "loyo": False, "sector": False, "c1": 1.0, "prior_scale": 1.0, "prior_mean": "vetted"}
for kv in sys.argv[2:]:
    k, v = kv.split("=")
    cfg[k] = {"True": True, "False": False}.get(v, v)
    if k in ("c1", "prior_scale"): cfg[k] = float(v)
src = open("template.py").read()
line = "CFG = " + repr(cfg).replace("'", '"')
src2, nsub = re.subn(r"^CFG = .*$", line, src, count=1, flags=re.M)
assert nsub == 1
import os
os.makedirs("cands/" + name, exist_ok=True)
open("cands/" + name + "/candidate.py", "w").write(src2)
print("wrote", name, line)
