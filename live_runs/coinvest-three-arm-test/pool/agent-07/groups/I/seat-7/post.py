"""Build a blackboard message JSON; quotes are taken verbatim from the artifact by line prefix."""
import json, sys
def lines_of(path):
    return [ln.rstrip("\n").rstrip() for ln in open(path, encoding="utf-8")]
def quote(path, prefix, maxlen=300):
    for ln in lines_of(path):
        if ln.startswith(prefix):
            q = ln.strip()
            assert 6 <= len(q) <= maxlen, (len(q), q)
            return q
    raise SystemExit("no line starts with %r in %s" % (prefix, path))
def write(name, msg):
    with open("msgs/%s.json" % name, "w", encoding="utf-8") as fh:
        json.dump(msg, fh, indent=1)
    print("wrote msgs/%s.json" % name)
