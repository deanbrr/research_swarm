"""Level check of candidates: mean predicted probability by decision year next to the realised loss rate and
the running known loss rate (the incumbent's value). Prints levels only, no score.
calib.py <cand.py> [<cand2.py> ...]"""
import sys, importlib.util
import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
POST = ("loss", "multiple", "add_ons", "outcome_period")


def run(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    cand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand)
    if hasattr(cand, "fit"):
        cand.fit({k: v.copy() for k, v in d.items()})
    out = np.full(len(d["deal_id"]), np.nan)
    inc = np.full(len(d["deal_id"]), np.nan)
    for t in range(20, 80):
        cur = d["period"] == t
        if not cur.any():
            continue
        hist = d["period"] < t
        h = {k: v[hist].copy() for k, v in d.items()}
        unk = ~((h["outcome_period"] >= 0) & (h["outcome_period"] <= t))
        for k in ("loss", "multiple", "add_ons"):
            h[k] = h[k].astype(float)
            h[k][unk] = np.nan
        h["outcome_period"] = np.where(unk, -1, h["outcome_period"])
        c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
        out[cur] = np.asarray(cand.predict(h, c), float)
        inc[cur] = np.nanmean(h["loss"])
    return out, inc


preds = {}
for path in sys.argv[1:]:
    preds[path], inc = run(path)
print("year  n  realised  running_rate  " + "  ".join(f"{p[:14]:>14s}" for p in preds))
for y in range(5, 20):
    r = d["year"] == y
    real = d["loss"][r].mean() if y < 15 else float("nan")
    print(f"{y:4d} {r.sum():3d}  {real:8.3f}  {inc[r].mean():12.3f}  " + "  ".join(f"{preds[p][r].mean():14.3f}" for p in preds))
r = (d["year"] >= 5) & (d["year"] <= 14)
print(f"5-14 {r.sum():3d}  {d['loss'][r].mean():8.3f}  {inc[r].mean():12.3f}  " + "  ".join(f"{preds[p][r].mean():14.3f}" for p in preds))
print("sd of predictions, years 5-14: " + "  ".join(f"{p[:14]}={preds[p][r].std():.3f}" for p in preds))
