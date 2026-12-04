"""Write a candidate file from base_candidate.py with some CFG entries replaced.
usage: python make_cand.py <out name> [key=value ...]
The result is one self-contained file under cands/<out name>/candidate.py."""
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "base_candidate.py"), encoding="utf-8").read()
for kv in sys.argv[2:]:
    key, value = kv.split("=", 1)
    pat = re.compile(r'^(    "%s": )([^,]+)(,.*)$' % re.escape(key), re.M)
    if not pat.search(src):
        raise SystemExit(f"no CFG key {key}")
    src = pat.sub(lambda m: m.group(1) + value + m.group(3), src, count=1)
out_dir = os.path.join(here, "cands", sys.argv[1])
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "candidate.py")
open(path, "w", encoding="utf-8", newline="\n").write(src)
print(path)
