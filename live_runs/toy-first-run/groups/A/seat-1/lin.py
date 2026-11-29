# /// script
# dependencies = ["numpy"]
# ///
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); a, b, y = (np.array([r[k] for r in R], float) for k in "aby")
w, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), a, b]), y, rcond=None)
print("linear OLS const=%+.6f a=%+.6f b=%+.6f" % tuple(w))
