"""evals_table.py <out_dir>: one line per dev evaluation of this seat, read from the saved replies of `swarm eval`."""
import json, sys, os
out = sys.argv[1]
rows = [
    ("eval_base.json", "snapshot 3643665e5ffa unchanged (zema_f03_h3.py)"),
    ("eval_incumbent.json", "incumbent ed42f8a4f1e8 (rank of raw f03)"),
    ("eval_probe.json", "hand-off probe: the snapshot's book, flat on any day the hand-off is not point-in-time"),
    ("eval_lag1.json", "snapshot with LAG = 1"),
    ("eval_lag2.json", "snapshot with LAG = 2"),
    ("eval_lag3.json", "snapshot with LAG = 3"),
    ("eval_lag5.json", "snapshot with LAG = 5"),
    ("eval_lag10.json", "snapshot with LAG = 10"),
    ("eval_wfA.json", "walk-forward A: half-life and shape chosen daily from all past days"),
    ("eval_wfB.json", "walk-forward B: half-life and shape chosen daily from the last 250 days"),
    ("eval_placebo_rot13_incumbent.json", "placebo, asset labels rotated 13: incumbent's construction"),
    ("eval_placebo_rot13_zema.json", "placebo, asset labels rotated 13: snapshot's construction"),
    ("eval_placebo_rot27_incumbent.json", "placebo, asset labels rotated 27: incumbent's construction"),
    ("eval_placebo_rot27_zema.json", "placebo, asset labels rotated 27: snapshot's construction"),
    ("eval_prior_B1.json", "earlier selection look E000045 (M000043, bit true): group B seat 1 finalist, host-cached dev run"),
    ("eval_prior_B2.json", "earlier selection look E000048 (M000060, bit true): group B seat 2 finalist, host-cached dev run"),
    ("eval_prior_A1f01.json", "earlier selection look E000018 (M000022, bit false): seat A.1 EMA f01 rank, host-cached dev run"),
    ("eval_prior_A2f01.json", "earlier selection look E000046 (M000050, bit false): seat A.2 z-score f01, host-cached dev run"),
]
print("# dev evaluations of seat skeptic.leakage.M000072 (split train, days 0-1499), as returned by `swarm eval`")
for fn, label in rows:
    d = json.load(open(os.path.join(out, fn)))
    m, g = d["public_metrics"], d["diagnostics"]
    th = g["net_sharpe_by_third"]
    print("%s cand=%s net_sharpe=%.4f gross_sharpe=%.4f turnover=%.5f active_fraction=%.4f mean_daily_gross_bp=%.3f cost_bp=%.3f thirds=%.3f/%.3f/%.3f health_ok=%s | %s"
          % (d["id"], d["cand_id"], d["public_score"], m["gross_sharpe"], m["turnover"], m["active_fraction"],
             g["mean_daily_gross_bp"], g["mean_daily_cost_bp"], th[0], th[1], th[2], d["health"]["ok"], label))
b = json.load(open(os.path.join(out, "eval_base.json")))
p = json.load(open(os.path.join(out, "eval_probe.json")))
print("probe score minus snapshot score (E000140 minus E000138) = %r ; probe score = %r ; snapshot score = %r"
      % (p["public_score"] - b["public_score"], p["public_score"], b["public_score"]))
g0 = b["diagnostics"]["mean_daily_gross_bp"]
for L in (1, 2, 3, 5, 10):
    d = json.load(open(os.path.join(out, "eval_lag%d.json" % L)))
    print("LAG=%d: mean daily gross / unlagged = %.3f ; f03 autocorrelation 0.8958^%d = %.3f ; net Sharpe %.4f"
          % (L, d["diagnostics"]["mean_daily_gross_bp"] / g0, L, 0.8958 ** L, d["public_score"]))
