import json, sys, glob
import numpy as np
for p in sys.argv[1:]:
    r = json.load(open(p, encoding="utf-8"))
    us = np.array(r["unit_scores"], float)
    print(p.split("/")[-1], "n", len(us), "mean %.10f" % us.mean(), "clusters", sorted(set(r["unit_clusters"]))[:14])
