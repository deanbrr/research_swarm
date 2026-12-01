import json
p = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2/r1e2/msgs/n9_carrier_alone.json"
m = json.load(open(p, encoding="utf-8"))
r = m["result"]
a = "the leg's round trip of about 2.5 units of turnover is its exposure to costs."
b = "the leg's round trip, 2.3 to 2.6 units of turnover per burst in a replay, is its exposure to costs."
assert r.count(a) == 1
r = r.replace(a, b)
a = "and the carrier alone is positive in every third: neither half of the charter's stop rule is met."
b = "and the carrier alone is positive in every third: the charter's stop rule is not met."
assert r.count(a) == 1
r = r.replace(a, b)
m["result"] = r
json.dump(m, open(p, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
print(len(r))
