import sys, importlib.util
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
T = {k: d[k] for k in d.files}
spec = importlib.util.spec_from_file_location("tpl", "template.py"); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
names = ["prem25","gp_log2","synd_log2","quart_steps","first_time","resp_log2","no_request","lev_146","lev_other","dtf_hinge","dtd_halv","roll10"]
loss = T["loss"].astype(float); known = ~np.isnan(loss)
X = t._feat(T)[known]; y = loss[known]; S = t._sec_dummies(T)[known]
z = np.log(np.clip(T["multiple"][known], 0.2, 8.0)); yr = T["year"][known].astype(float)
print("feature sd:", dict(zip(names, np.round(X.std(axis=0), 2))))
print("prior mean :", np.round(t._VET, 3)); print("prior sd   :", t._SD)
E = np.eye(len(names))
def coefs(kind, scale, sector, rows=None):
    rows = np.ones(len(y), bool) if rows is None else rows
    sd = t._SD * scale
    if kind == "index":
        eh, ec = t._index_eta(X[rows], z[rows], yr[rows], S[rows], E, np.zeros((len(names), 8)), t._VET, sd, sector)
    else:
        eh, ec = t._logit_eta(X[rows], y[rows], S[rows], E, np.zeros((len(names), 8)), t._VET, sd, sector)
    return ec
print("\nposterior coefficients (log-odds units), all 570 matured:")
print(" " * 26 + " ".join("%9s" % n[:9] for n in names))
for kind in ("index", "logit"):
    for scale in (1.0, 3.0, 100.0):
        for sector in (False, True):
            print("%-6s scale=%5.1f sec=%d " % (kind, scale, sector) + " ".join("%9.3f" % v for v in coefs(kind, scale, sector)))
print("\nposterior by half (scale 100 = data only), index member:")
for nm, rows in (("years0-7", yr <= 7), ("years8-14", yr >= 8)):
    print("%-10s" % nm + " ".join("%9.3f" % v for v in coefs("index", 100.0, False, rows)))
print("\nsector effects (log-odds units) at n=570, index member scale 1:")
eh, ec = t._index_eta(X, z, yr, S, np.zeros((8, len(names))), np.eye(8), t._VET, t._SD, True)
print(np.round(ec, 3))
eh, ec = t._logit_eta(X, y, S, np.zeros((8, len(names))), np.eye(8), t._VET, t._SD, True)
print("logit member:", np.round(ec, 3))
