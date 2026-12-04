"""Write a self-contained candidate file from a base file with CFG defaults replaced. usage: mkcand.py base out key=value ..."""
import sys, re, ast
base, out = sys.argv[1], sys.argv[2]
src = open(base, encoding="utf-8").read()
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    try:
        val = ast.literal_eval(v)
    except Exception:
        val = v
    pat = re.compile(r'^(\s*"%s":\s*)([^,]+)(,.*)$' % re.escape(k), re.M)
    assert pat.search(src), k
    src = pat.sub(lambda m: m.group(1) + repr(val).replace("'", '"') + m.group(3), src, count=1)
open(out, "w", encoding="utf-8", newline="\n").write(src)
