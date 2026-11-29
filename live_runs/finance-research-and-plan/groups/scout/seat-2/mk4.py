import json
m = json.load(open("synthesis.json"))
r = m["result"]
reps = [
("40 sources: 20 read in full by the lead, 12 at header level (marked h), 8 not synthesised (see rationale).", "40 sources: 20 read in full, 12 header only (h), 8 not synthesised (see rationale)."),
("about 12 anonymous features", "12 anonymous features"),
("1.44 over 1997-2007", "1.44 in 1997-2007"),
("mean pairwise corr", "pairwise corr"),
]
for a,b in reps:
    assert a in r, a
    r = r.replace(a,b)
m["result"]=r
print(len(r))
json.dump(m, open("synthesis.json","w"), indent=1)
