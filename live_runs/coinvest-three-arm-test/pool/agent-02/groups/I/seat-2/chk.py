import json
import numpy as np
RUN = "<record>/pool/agent-02"
for eid in ["E000001", "E000002", "E000004", "E000005", "E000006"]:
    s = json.load(open(f"{RUN}/ledger/series/{eid}.json"))
    u = np.array(s["unit_scores"], float)
    cl = s["unit_clusters"]
    print(eid, "n", len(u), "mean", round(float(u.mean()), 6), "min", round(float(u.min()), 4), "max", round(float(u.max()), 4), "clusters", sorted(set(cl))[:12], "first ids", s["unit_ids"][:2])
