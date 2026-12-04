"""Build a blackboard message JSON. Quotes are cut verbatim from the artifact: for each (prefix, start_token, end_token)
the line starting with prefix is found and the passage from start_token to end_token (inclusive) is taken."""
import json, sys
RUN = "<record>/pool/agent-08/"
def quote(artifact, contains, start, end):
    for line in open(RUN + artifact, encoding="utf-8").read().splitlines():
        if contains in line:
            i = line.index(start); j = line.index(end, i) + len(end)
            q = line[i:j]
            assert 6 <= len(q) <= 300, (len(q), q)
            return q
    raise SystemExit("not found: " + contains)
def write(name, msg):
    json.dump(msg, open("msgs/%s.json" % name, "w"), indent=1)
    print(name, "result chars", len(msg["result"]), "subtask chars", len(msg["subtask"]), "rationale chars", len(msg.get("rationale", "")))
    for q in (msg.get("evidence") or {}).get("quotes", []): print("   quote:", q)
