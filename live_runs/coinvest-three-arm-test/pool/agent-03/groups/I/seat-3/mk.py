"""Write a candidate variant from cand_base.py: python mk.py <out.py> key=value ...  (values are Python literals)."""
import ast
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
base_name = "cand_base.py"
args = sys.argv[2:]
if args and args[0].startswith("base="):
    base_name = args[0].split("=", 1)[1]
    args = args[1:]
src = open(os.path.join(here, base_name), encoding="utf-8").read()
head, rest = src.split("# CFG-BEGIN\n", 1)
block, tail = rest.split("# CFG-END\n", 1)
ns = {}
exec(block, ns)
cfg = ns["CFG"]
for a in args:
    k, v = a.split("=", 1)
    if k not in cfg:
        raise SystemExit("unknown key " + k)
    cfg[k] = ast.literal_eval(v)
new_block = "CFG = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in cfg.items()) + "}\n"
out = os.path.join(here, sys.argv[1])
open(out, "w", encoding="utf-8", newline="\n").write(head + "# CFG-BEGIN\n" + new_block + "# CFG-END\n" + tail)
print("wrote", out, cfg)
