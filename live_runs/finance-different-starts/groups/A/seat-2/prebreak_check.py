"""Equality check (not a score): each synthetic-break evaluation's daily net returns equal the base
candidate's on the days before the break, and differ after it."""
import json

RUN = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
       "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1")


def s(e):
    d = json.load(open(RUN + "/ledger/series/" + e + ".json"))
    k = [k for k in d if k != "unit_ids"][0]
    return d[k]


base = {"fixed z(EMA3 f01)": "E000064", "learned memory 125": "E000066", "learned memory 250": "E000068"}
stress = {"fixed z(EMA3 f01)": ["E000069", "E000073", "E000076"], "learned memory 125": ["E000070", "E000074", "E000077"],
          "learned memory 250": ["E000072", "E000075", "E000078"]}
for c in base:
    b = s(base[c])
    for i, e in enumerate(stress[c]):
        x = s(e)
        pre = max(abs(u - v) for u, v in zip(b[:750], x[:750]))
        post = sum(1 for u, v in zip(b[750:], x[750:]) if u != v)
        print("%s: base %s vs break variant %s (seed %d): max|difference| of the daily net return on days 0-749 = %.1e; "
              "days 750-1499 that differ: %d of 750" % (c, base[c], e, i + 1, pre, post))
