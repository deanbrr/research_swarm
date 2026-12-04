"""Numerical check of the ordinal gradient and a comparison of ordinal vs binary coefficients on the public table (no scores)."""
import importlib.util, sys
import numpy as np
from scipy import optimize
np.set_printoptions(linewidth=200, precision=3, suppress=True)
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
d = np.load("<problem>/data/public/train.npz")
T = {k: d[k] for k in d.files}
rows = np.isfinite(T["loss"])
X = mod._features(T)[rows]; y = T["loss"][rows].astype(float); mult = T["multiple"][rows].astype(float)
mean, prec = mod._prior()
captured = {}
orig = optimize.minimize
def spy(fun, x0, **kw):
    captured["fun"] = fun; captured["x0"] = x0
    return orig(fun, x0, **kw)
mod.optimize.minimize = spy
th, beta = mod._fit_ordinal(X, mult, mean, prec, mod.CFG["cuts"])
fun = captured["fun"]; x0 = captured["x0"]
rng = np.random.default_rng(1)
for trial in range(3):
    x = x0 + rng.normal(0, 0.2, size=x0.shape)
    f, g = fun(x)
    num = np.array([(fun(x + 1e-6 * e)[0] - fun(x - 1e-6 * e)[0]) / 2e-6 for e in np.eye(len(x))])
    print("trial", trial, "max abs grad err", float(np.max(np.abs(num - g))), "max abs grad", float(np.max(np.abs(g))))
b0, bb = mod._fit_binary(X, y, mean, prec)
names = [nm for nm, _, _ in mod.PRIORS if nm not in mod.CFG["drop"]]
print("prior mean :", dict(zip(names, np.round(mean[:len(names)], 3))))
print("binary MAP : b0=%.3f" % b0, dict(zip(names, np.round(bb[:len(names)], 3))))
print("ordinal MAP: th=%.3f" % th, dict(zip(names, np.round(beta[:len(names)], 3))))
if len(bb) > len(names):
    print("sector binary :", np.round(bb[len(names):], 3))
    print("sector ordinal:", np.round(beta[len(names):], 3))
