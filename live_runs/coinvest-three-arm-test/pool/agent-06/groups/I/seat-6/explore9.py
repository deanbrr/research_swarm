"""Laplace log-evidence of the location model on the public table (570 known outcomes) as a function of each
hyperparameter, others at the c1.py defaults. A model-selection statistic of the data, not a candidate score."""
import numpy as np
import importlib.util

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
POST = ("loss", "multiple", "add_ons", "outcome_period")


def load():
    spec = importlib.util.spec_from_file_location("c1", "c1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def evidence(c1, upto_year=None):
    """log evidence (Laplace) for the table as it stands at the end of year 19 (or with outcomes up to a year)."""
    h = {k: v.copy() for k, v in d.items()}
    if upto_year is not None:
        unk = h["year"] > upto_year
        for k in ("loss", "multiple", "add_ons"):
            h[k] = h[k].astype(float)
            h[k][unk] = np.nan
    cur = {k: v[-1:].copy() for k, v in d.items() if k not in POST}
    Xk, Xc, yk, lk, m, sd, _ = c1._design(h, cur)
    lam = 1.0 / sd ** 2
    g0, g_sd = c1.CFG["g0"], c1.CFG["g_sd"]
    n = len(yk)
    Z = np.column_stack([yk, Xk])
    pm = np.concatenate([[g0], m])
    pl = np.concatenate([[1.0 / g_sd ** 2], lam])
    b, cov = c1._fit_cont(Xk, yk, m, lam, g0, g_sd)
    # recover g: refit quickly by 1-d maximisation given b (concave)
    g = g0
    for _ in range(200):
        z = g * yk + Xk @ b
        s = c1._sig(z)
        gr = n / g + (yk * (1 - 2 * s)).sum() - pl[0] * (g - g0)
        hh = -n / g ** 2 - (yk ** 2 * 2 * s * (1 - s)).sum() - pl[0]
        st = -gr / hh
        g = max(g + st, 1e-3)
        if abs(st) < 1e-12:
            break
    th = np.concatenate([[g], b])
    z = Z @ th
    ll = n * np.log(g) + c1._loglik_z(z)
    lp = -0.5 * np.sum(pl * (th - pm) ** 2) + 0.5 * np.sum(np.log(pl / (2 * np.pi)))
    s = c1._sig(z)
    H = -(Z * (2.0 * s * (1.0 - s))[:, None]).T @ Z - np.diag(pl)
    H[0, 0] -= n / g ** 2
    sign, logdet = np.linalg.slogdet(-H)
    return ll + lp + 0.5 * len(th) * np.log(2 * np.pi) - 0.5 * logdet, ll


base = load()
e0, ll0 = evidence(base)
print("default c1 config: log evidence %.2f, log likelihood at mode %.2f" % (e0, ll0))


def sweep(key, values):
    out = []
    for v in values:
        c1 = load()
        c1.CFG[key] = v
        e, ll = evidence(c1)
        out.append(f"{v}: {e - e0:+.2f}")
    print(f"{key:12s} log evidence minus default | " + "  ".join(out))


sweep("sector_sd", [0.0, 0.1, 0.2, 0.35, 0.5, 0.8])
sweep("extra_sd", [0.0, 0.03, 0.05, 0.08, 0.12, 0.2])
sweep("year_sd", [0.0, 0.15, 0.25, 0.4, 0.6])
sweep("prior_scale", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0])
sweep("use_notes", [True, False])
sweep("icpt_sd", [0.25, 0.5, 1.0])

# single prior entries: evidence when one prior mean is moved to the face value of its note, or to zero
print("\nsingle prior changes (mean:sd -> log evidence minus default)")
alts = {"synd_log2": [(0.916, 0.35), (0.45, 0.2), (0.0, 0.35)], "gp_log2": [(-0.799, 0.35), (-0.4, 0.2), (0.0, 0.35)],
        "first_time": [(-0.357, 0.30), (0.0, 0.15)], "roll10": [(-0.223, 0.10), (0.0, 0.05)],
        "dtd_halv": [(0.336, 0.20), (0.0, 0.10)], "lev_non": [(0.405, 0.15), (0.0, 0.15), (0.2, 0.15)],
        "resp_log2": [(0.405, 0.08), (0.2, 0.15), (0.405, 0.3)], "dtf_hinge": [(0.47, 0.10), (0.2, 0.2), (0.47, 0.4)],
        "quart_c": [(0.788, 0.12), (0.788, 0.5)], "prem": [(0.336, 0.06), (0.336, 0.25)],
        "no_request": [(-0.431, 0.08), (-0.431, 0.3)], "lev_cyc": [(0.405, 0.08), (0.405, 0.3), (0.2, 0.25)]}
for name, lst in alts.items():
    out = []
    for mean, sd in lst:
        c1 = load()
        c1.PRIOR = [(n_, (mean if n_ == name else m_), (sd if n_ == name else s_)) for n_, m_, s_ in c1.PRIOR]
        e, _ = evidence(c1)
        out.append(f"({mean},{sd}): {e - e0:+.2f}")
    print(f"{name:11s} " + "  ".join(out))

# posterior means under the default priors at the end of year 19
c1 = load()
h = {k: v.copy() for k, v in d.items()}
cur = {k: v[-1:].copy() for k, v in d.items() if k not in POST}
Xk, Xc, yk, lk, m, sd, _ = c1._design(h, cur)
b, cov = c1._fit_cont(Xk, yk, m, 1.0 / sd ** 2, c1.CFG["g0"], c1.CFG["g_sd"])
print("\nposterior under default priors (570 outcomes): mean (sd) | prior mean (sd)")
names = ["intercept"] + [p[0] for p in c1.PRIOR] + [f"sector{s}" for s in range(8)]
for i, nm in enumerate(names):
    print(f"{nm:11s} {b[i]:+.3f} ({np.sqrt(cov[i, i]):.3f}) | {m[i]:+.3f} ({sd[i]:.2f})")
