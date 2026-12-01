"""mkpair.py <series_dir> <E_challenger> <E_incumbent> <lo> <hi> <out.json>: argument file for `swarm stats sharpe_diff_test`."""
import json, sys
sdir, a, b, lo, hi, out = sys.argv[1:7]
lo, hi = int(lo), int(hi)
sa = json.load(open(f"{sdir}/{a}.json"))
sb = json.load(open(f"{sdir}/{b}.json"))
assert sa["unit_ids"] == sb["unit_ids"], "unit ids differ"
json.dump({"challenger": sa["unit_scores"][lo:hi], "incumbent": sb["unit_scores"][lo:hi], "periods_per_year": 252.0, "method": "ewc"}, open(out, "w"))
