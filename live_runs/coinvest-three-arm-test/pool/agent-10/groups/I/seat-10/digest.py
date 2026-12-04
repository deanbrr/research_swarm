"""Prints a digest of an evaluator reply and, for dev replies, the paired difference to the incumbent's
per-deal scores (both taken from the evaluator's own series files), summed by decision year."""
import json
import sys

import numpy as np

D = "<record>/pool/agent-10/groups/I/seat-10"
r = json.load(open(sys.argv[1]))
if "error" in r and r.get("valid") is None:
    print(json.dumps(r, indent=1)[:3000])
    sys.exit(0)
print(f"{r.get('id')} cand={r.get('cand_id')} split={r.get('split')} valid={r.get('valid')} health_ok={r.get('health', {}).get('ok')} error={r.get('error')}")
if r.get("split_role") != "dev":
    print(json.dumps({k: v for k, v in r.items() if k not in ("diagnostics",)}, indent=1)[:3500])
    sys.exit(0)
dg = r.get("diagnostics") or {}
cal = dg.get("calibration") or {}
print(f"  score {r.get('public_score'):.6f} se {r.get('score_se'):.6f} | auc {dg.get('auc'):.4f} log_score {dg.get('log_score'):.4f} | calib intercept {cal.get('intercept'):.3f} slope {cal.get('slope'):.3f} ece {cal.get('expected_calibration_error'):.4f} mean_p {cal.get('mean_probability'):.4f}")
print("  champion_correlation:", r.get("champion_correlation"), "| twins:", r.get("behaviour_twins"))
by = dg.get("brier_by_year") or {}
print("  brier by year: " + " ".join(f"{k}:{v:.4f}" for k, v in by.items()))
if r.get("stderr_tail"):
    print("  stderr:", r["stderr_tail"][-1500:])
def paired(file_a, file_b):
    a = json.load(open(file_a)); b = json.load(open(file_b))
    assert a["unit_ids"] == b["unit_ids"]
    da = np.array(a["unit_scores"]) - np.array(b["unit_scores"])
    cl = np.array(a["unit_clusters"])
    ys = sorted(set(cl.tolist()))
    sums = np.array([da[cl == y].sum() for y in ys])
    cnt = np.array([(cl == y).sum() for y in ys])
    n = len(da); Y = len(ys)
    mean = da.mean()
    se = np.sqrt(Y / (Y - 1.0) * np.sum((sums - cnt * mean) ** 2)) / n
    return mean, se, ys, sums


try:
    ref = sys.argv[2] if len(sys.argv) > 2 else D + "/eval_c01_inc.json"
    rb = json.load(open(ref))
    mean, se, ys, sums = paired(r["series_file"], rb["series_file"])
    print(f"  paired vs {rb.get('id')}: mean difference {mean:+.6f}, year-clustered se {se:.6f}, ratio {mean/se if se > 0 else float('nan'):+.2f}, years ahead {int((sums > 0).sum())}/{len(ys)}")
    print("  yearly sums of the difference: " + " ".join(f"{y}:{v:+.3f}" for y, v in zip(ys, sums)))
except Exception as e:  # noqa
    print("  (no paired comparison:", repr(e), ")")
