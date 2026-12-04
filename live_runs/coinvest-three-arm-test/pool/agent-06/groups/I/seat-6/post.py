"""Post one blackboard message. post.py <spec.json>
The spec is the message; inside evidence, "quote_lines": [[file, line-prefix], ...] is resolved to the exact
(stripped) lines of the artifact and replaced by "quotes"."""
import json, subprocess, sys, os

RUN = "<record>/pool/agent-06"
SEAT = RUN + "/groups/I/seat-6"
SWP = "<kit>/scripts/swarm.py"
spec_path = sys.argv[1]
msg = json.load(open(spec_path, encoding="utf-8"))
ev = msg.get("evidence") or {}
if "quote_lines" in ev:
    quotes = []
    for fname, prefix in ev.pop("quote_lines"):
        lines = open(os.path.join(SEAT, fname), encoding="utf-8").read().splitlines()
        hit = [ln.strip() for ln in lines if ln.strip().startswith(prefix)]
        assert len(hit) >= 1, (fname, prefix)
        quotes.append(hit[0][:300])
    ev["quotes"] = quotes
    msg["evidence"] = ev
out = spec_path.replace(".json", ".msg.json")
json.dump(msg, open(out, "w", encoding="utf-8"), indent=1)
cmd = ["uv", "run", "--no-project", "--python", "3.12", "--with", "numpy", "--with", "scipy", "python", "-B", SWP,
       "--run", RUN, "bb", "post", "--file", out]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-1500:])
if r.returncode != 0:
    print("STDERR", r.stderr[-800:])
