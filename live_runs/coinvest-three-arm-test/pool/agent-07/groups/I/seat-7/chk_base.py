import json, numpy as np, sys
sys.path.insert(0, ".")
import replay
t = replay.load_table()
m = replay.dev_mask(t)
base = replay.run_protocol(replay.baseline_predict, t, m)[m]
y = t["loss"][m]
print("offline baseline brier", np.mean((base - y) ** 2), "n", m.sum())
for f in ("E000001", "E000002", "E000004"):
    try:
        s = json.load(open(f"<record>/pool/agent-07/ledger/series/{f}.json"))
    except Exception as e:
        print(f, "not readable", type(e).__name__); continue
    print(f, "keys", list(s.keys())[:12])
    u = np.array(s.get("unit_scores", []), float)
    print(f, "n", len(u), "mean", u.mean() if len(u) else None)
    if len(u) == m.sum():
        print("   max abs diff vs offline baseline units", np.max(np.abs(u + (base - y) ** 2)))
print("first quarters of baseline forecasts:", np.round(base[:12], 4))
yr = t["year"][m]
print("per-year offline baseline brier:", {int(k): round(float(np.mean((base[yr == k] - y[yr == k]) ** 2)), 5) for k in np.unique(yr)})
