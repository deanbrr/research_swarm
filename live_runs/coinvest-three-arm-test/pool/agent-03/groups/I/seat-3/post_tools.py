"""Helpers to build blackboard messages with verbatim quotes from artifacts in this seat directory."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
REL = "groups/I/seat-3/"
CMD = "uv run --no-project --python 3.12 --with numpy --with scipy python -B groups/I/seat-3/%s > groups/I/seat-3/%s"
def text(name):
    return open(os.path.join(HERE, name), encoding="utf-8").read()
def quote(name, *needles, end=None, occurrence=0):
    """The stripped line of `name` that contains all needles; optionally cut after the substring `end`."""
    hits = [ln.strip() for ln in text(name).splitlines() if all(nd in ln for nd in needles)]
    assert len(hits) > occurrence, (name, needles, hits)
    q = hits[occurrence]
    if end is not None:
        i = q.index(end) + len(end)
        q = q[:i]
    assert q in text(name) and 6 <= len(q) <= 300, (name, q, len(q))
    return q
def write(fname, msg):
    assert len(msg["subtask"]) <= 300, len(msg["subtask"])
    assert len(msg["result"]) <= 2400, len(msg["result"])
    assert len(msg.get("rationale", "")) <= 1500
    p = os.path.join(HERE, "msgs", fname)
    json.dump(msg, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p, "| subtask", len(msg["subtask"]), "result", len(msg["result"]), "rationale", len(msg.get("rationale", "")))
