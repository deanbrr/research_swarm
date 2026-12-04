import importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("c", "finalist.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = dict(np.load("<problem>/data/public/train.npz"))
X, S = m._features(d)
names = ["lrd", "rd_miss", "lsb", "spq", "first", "lev_a", "lev_b", "prem", "lgp"]
blocks = [(0, 4), (5, 9), (10, 14), (15, 19)]
print("feature means (sd) by block of decision years")
print("%-8s " % "" + " ".join("%16s" % ("years %d-%d" % b) for b in blocks))
for i, k in enumerate(names):
    print("%-8s " % k + " ".join("%7.3f (%5.3f) " % (X[(d["year"] >= lo) & (d["year"] <= hi), i].mean(), X[(d["year"] >= lo) & (d["year"] <= hi), i].std()) for lo, hi in blocks))
print("sector shares by block")
for s in range(8):
    print("sector %d " % s + " ".join("%16.3f" % S[(d["year"] >= lo) & (d["year"] <= hi), s].mean() for lo, hi in blocks))
print("n deals  " + " ".join("%16d" % ((d["year"] >= lo) & (d["year"] <= hi)).sum() for lo, hi in blocks))
print("new sponsors per block (first appearance): " + " ".join("%d" % len(set(d["sponsor"][(d["year"] >= lo) & (d["year"] <= hi)]) - set(d["sponsor"][d["year"] < lo])) for lo, hi in blocks))
