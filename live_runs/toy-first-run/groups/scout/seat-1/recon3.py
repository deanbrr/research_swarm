# /// script
# dependencies = ["numpy"]
# ///
# Is the a^3 signal real? Split-half stability and alternatives (in-sample diagnostics of train.json; not scores).
import json, sys, math
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
def fit(name, cols, labels, m=None):
    m = np.ones(n, bool) if m is None else m
    A = np.column_stack([np.ones(m.sum())] + [v[m] for v in cols]); yy = y[m]
    be, *_ = np.linalg.lstsq(A, yy, rcond=None)
    res = yy - A @ be; s2 = res @ res / (len(yy) - A.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    print(f"[{name}] n={len(yy)} resid_sd={math.sqrt(s2):.4f}  " + "  ".join(f"{l}={v:+.4f}(t={v/s:+.1f})" for l, v, s in zip(["const"] + labels, be, se)))
base = [a, b, a*a, a*b]; bl = ["a", "b", "a^2", "a*b"]
fit("reduced + a^3", base + [a**3], bl + ["a^3"])
ev = np.arange(n) % 2 == 0
fit("reduced + a^3, even rows", base + [a**3], bl + ["a^3"], ev)
fit("reduced + a^3, odd rows", base + [a**3], bl + ["a^3"], ~ev)
fit("reduced + a^3, |a|<=2 only", base + [a**3], bl + ["a^3"], abs(a) <= 2)
fit("reduced + sin(a)", base + [np.sin(a)], bl + ["sin(a)"])
fit("reduced + tanh(a)", base + [np.tanh(a)], bl + ["tanh(a)"])
fit("reduced, even rows", base, bl, ev)
fit("reduced, odd rows", base, bl, ~ev)
fit("reduced, first 250 rows", base, bl, np.arange(n) < 250)
fit("reduced, last 250 rows", base, bl, np.arange(n) >= 250)
