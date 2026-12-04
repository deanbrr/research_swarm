"""Builds a blackboard message file; every quote is checked to be verbatim in its artifact before writing."""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
def build(name, msg):
    ev = msg.get("evidence", {})
    if "artifact" in ev:
        txt = open(os.path.join(HERE, os.path.basename(ev["artifact"]))).read()
        for q in ev["quotes"]:
            assert q in txt, "quote not verbatim: " + q
            assert 6 <= len(q) <= 300, len(q)
    assert len(msg["subtask"]) <= 300, len(msg["subtask"])
    assert len(msg["result"]) <= 2400, len(msg["result"])
    assert len(msg["rationale"]) <= 1500, len(msg["rationale"])
    with open(os.path.join(HERE, "msgs", name + ".json"), "w") as fh:
        json.dump(msg, fh, indent=1)
    print("built", name, "result chars", len(msg["result"]))
