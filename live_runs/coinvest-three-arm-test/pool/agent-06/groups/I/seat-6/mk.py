"""Make a variant of a candidate file: mk.py <base.py> <out.py> key=value ... prior:<signal>=<mean>:<sd> ...
key must be a CFG entry written as `"key": <value>,` on one line; prior: rewrites one PRIOR tuple."""
import re, sys

base, out = sys.argv[1], sys.argv[2]
src = open(base, encoding="utf-8").read()
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    if k.startswith("prior:"):
        name = k[6:]
        mean, sd = v.split(":")
        pat = re.compile(r'\("%s",\s*[^,]+,\s*[^)]+\)' % re.escape(name))
        assert len(pat.findall(src)) == 1, (name, len(pat.findall(src)))
        src = pat.sub('("%s", %s, %s)' % (name, mean, sd), src)
    else:
        pat = re.compile(r'("%s":\s*)([^,\n]+)(,)' % re.escape(k))
        assert len(pat.findall(src)) == 1, (k, len(pat.findall(src)))
        src = pat.sub(lambda m_: m_.group(1) + v + m_.group(3), src)
open(out, "w", encoding="utf-8", newline="\n").write(src)
print("wrote", out, sys.argv[3:])
