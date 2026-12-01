import json, sys
LIM = {"subtask": 300, "result": 2400, "rationale": 1500}
for p in sys.argv[1:]:
    m = json.load(open(p, encoding="utf-8"))
    print(p.split("/")[-1], m["kind"], {k: len(m.get(k) or "") for k in LIM}, "OK" if all(len(m.get(k) or "") <= v for k, v in LIM.items()) else "TOO LONG",
          "refs", len(m.get("refs") or []), "tags", len(m.get("tags") or []))
    for r in m.get("refs") or []:
        rid = r.split("/")[-1] if r.startswith("file:") else r
        if rid not in (m.get("rationale") or ""):
            print("   ref not named in rationale:", r)
    art = (m.get("evidence") or {}).get("artifact")
    if art and (m.get("evidence") or {}).get("quotes"):
        txt = open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/" + art, encoding="utf-8").read()
        for q in m["evidence"]["quotes"]:
            print("   quote", "found" if q in txt else "MISSING", len(q), "|", q[:90])
