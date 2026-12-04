"""Print a compact line from saved `swarm eval` replies (the evaluator's own numbers, nothing recomputed).
usage: python summ.py evals_a.json [evals_b.json ...]"""
import json
import sys

for path in sys.argv[1:]:
    try:
        r = json.load(open(path))
    except Exception as exc:  # noqa: BLE001
        print(path, "unreadable:", exc, open(path).read()[:400])
        continue
    if "error" in r and "id" not in r:
        print(path, "ERROR", r["error"])
        continue
    if not r.get("valid"):
        print(path, r.get("id"), "INVALID", r.get("error"), str(r.get("stderr_tail"))[-600:])
        continue
    dg = r.get("diagnostics") or {}
    cal = dg.get("calibration") or {}
    by = dg.get("brier_by_year") or {}
    tw = r.get("behaviour_twins")
    print(f"{path}: {r['id']} cand {r['cand_id']} split {r['split']} score {r['public_score']} se {r.get('score_se')} health {r['health']['ok']}"
          + (f" auc {dg.get('auc'):.4f} logscore {dg.get('log_score'):.4f} cal_int {cal.get('intercept'):+.4f} cal_slope {cal.get('slope'):.4f} ece {cal.get('expected_calibration_error'):.4f} meanP {cal.get('mean_probability'):.4f}" if dg else "")
          + (f" champ_corr {r['champion_correlation'].get('correlation')}" if r.get("champion_correlation") else "")
          + (f" twins {tw}" if tw else ""))
    if by:
        print("   brier by year: " + " ".join(f"{k}:{v:.4f}" for k, v in by.items()))
    for k in ("feedback", "selection_looks_left", "looks_left", "budget"):
        if k in r:
            print("  ", k, r[k])
