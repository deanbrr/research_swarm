import json
d = json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2/r1e2/ledger_my_evals.json", encoding="utf-8"))
rows = [e for e in d["evals"] if e["stage"] == "r1e2"]
for e in rows:
    print(e["id"], e["stage"], e["split"], e["cand_id"], e["valid"], e["public_score"], e["health"]["ok"])
print("r1e2 evaluations:", len(rows), "| dev:", sum(e["split"] == "train" for e in rows), "| selection:", sum(e["split"] != "train" for e in rows), "| total in listing:", d["count"])
