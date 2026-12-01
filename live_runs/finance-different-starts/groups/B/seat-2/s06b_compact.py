"""Seat B.2: append one compact line per paired test to s06_cost_multiples.txt (numbers copied from the JSON lines above them)."""
import json

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
PATH = SEAT + "/s06_cost_multiples.txt"
MARK = "-- the same tests, one compact line each"
with open(PATH, "rb") as fh:
    lines = fh.read().decode("utf-8").replace("\r", "").split("\n")   # the SW output carries carriage returns
keep = []
for ln in lines:
    if ln.startswith(MARK):
        break
    keep.append(ln)
while keep and not keep[-1].strip():
    keep.pop()
compact = [MARK + " (delta, se, z, one-sided p copied from the JSON lines above) --"]
for ln in keep:
    if " | {" in ln:
        label, js = ln.split(" | ", 1)
        r = json.loads(js)["result"]
        compact.append("%-46s delta %+.4f se %.4f z %+.2f p %.4f" % (label, r["delta"], r["se"], r["z"], r["p_one_sided"]))
with open(PATH, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(keep + [""] + compact) + "\n")
print("\n".join(compact))
