"""Red-team (d): fresh import, one call with long history and no state. Compare with untruncated recursion from day 0."""
import sys, importlib.util, numpy as np
d = np.load(sys.argv[1]); F = d["features"]; R = d["fwd_returns"]
for path in sys.argv[2:]:
    spec = importlib.util.spec_from_file_location("c", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    w = np.asarray(m.positions(F[:1500], R[:1499]), float)
    tgt = m._rank_book(m._score(F.astype(float))); u = tgt[0]
    for i in range(1, 1500):
        u = (1 - m.A) * u + m.A * tgt[i]; u = u - u.mean(); u = u / np.abs(u).sum()
    w0 = np.asarray(m.positions(F[:1], R[:0]), float)
    print("%s first call t=1499 no state: gross=%.6f mean=%.2e max_abs_diff_vs_full_recursion=%.2e ; t=0 call gross=%.6f" % (
        path, np.abs(w).sum(), w.mean(), np.abs(w - u).max(), np.abs(w0).sum()))
