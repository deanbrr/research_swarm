import json
m = json.load(open("synthesis.json"))
r = m["result"]
drop = ["M000067","M000068","M000070","M000071","M000055","M000056","M000058","M000060"]
r = r.replace("40 sources: 20 read in full by the lead, 20 at header level only (marked h).", "Share has 40 sources: 20 read in full by the lead, 12 at header level only (marked h), 8 not synthesised (ids in rationale; refs cap 32).")
r = r.replace(" Header only: M000067h, M000068h, M000070h, M000071h.", "")
r = r.replace("Header only: M000048h, M000051h, M000054h, M000055h, M000056h, M000058h, M000060h, M000062h.", "Tests and haircuts, header only: M000048h, M000051h, M000054h, M000062h.")
r = r.replace("Nearly all are US equities with hundreds to thousands of names; none matches", "Nearly all US equities, hundreds to thousands of names; none matches")
r = r.replace(" (monthly, gross, data to 2016)", " (monthly, gross, to 2016)")
m["result"] = r
ra = m["rationale"]
a, b = ra.split("Header level only, because the stage reading budget ran out: ")
m["rationale"] = (a + "Header level only (reading budget ran out): M000046 (parametric portfolio policy), M000057 (quadratic-cost partial adjustment), M000061 (second band derivation), M000041 (anomaly Sharpe out of sample), M000043 and M000045 (replication rates), M000048 (expected maximum Sharpe), M000051 (PBO), M000053 and M000054 (t-hurdles, haircuts), M000062 (backtest discount model), M000064 (limits of p-hacking). "
 "In the share but not synthesised and not in refs (cap of 32): M000067, M000068, M000070, M000071, M000055, M000056, M000058, M000060.")
m["refs"] = [i for i in m["refs"] if i not in drop]
m["evidence"] = {"derived_from": m["refs"]}
print(len(m["result"]), len(m["rationale"]), len(m["refs"]))
json.dump(m, open("synthesis.json","w"), indent=1)
