"""Logistic-error location model on log multiple, coefficients in log-odds units; calibration of its index
against the binary outcome. Public table only; no candidate is scored here."""
import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
loss = d["loss"]
known = ~np.isnan(loss)
n = int(known.sum())
y = np.log(d["multiple"][known])
lossk = loss[known]


def nz(v, fill):
    return np.where(np.isnan(v), fill, v)


rd = d["response_days"]
q = d["sponsor_prior_quartile"]
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
B = {
    "resp_log2": np.where(np.isnan(rd), 0.0, np.log2(nz(rd, 6.0) / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "synd_log2": np.log2(d["syndicate_breadth"] / 2.0),
    "quart_c": np.where(np.isnan(q), 0.0, (nz(q, 2.5) - 2.5) / 3.0),
    "first_time": np.isnan(q).astype(float),
    "lev_cyc": (d["leverage"] - 5.0) * cyc,
    "lev_non": (d["leverage"] - 5.0) * (1 - cyc),
    "prem": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "dtf_hinge": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0.0, 2.0),
    "gp_log2": np.log2(d["gp_commitment"] / 2.0),
    "roll10": np.where(np.isnan(d["management_rollover"]), 0.0, (nz(d["management_rollover"], 35.0) - 35.0) / 10.0),
    "dtd_halv": -np.log2(d["days_to_decide"] / 15.0),
}
for s in range(8):
    B[f"sector{s}"] = (d["sector"] == s).astype(float)
names = list(B)
NOTE = {"resp_log2": np.log(1.5), "no_request": np.log(0.65), "synd_log2": np.log(2.5), "quart_c": np.log(2.2),
        "first_time": np.log(0.7), "lev_cyc": np.log(1.5), "lev_non": np.log(1.5), "prem": np.log(1.4),
        "roll10": np.log(0.8), "dtd_halv": np.log(1.4), "dtf_hinge": np.log(1.6), "gp_log2": np.log(0.45)}


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_cont(X, y, lam, m, iters=100):
    """maximise sum[log g + log s(z)(1-s(z))] - 0.5*sum lam*(b-m)^2, z = g*y + X b. theta = (g, b)."""
    p = X.shape[1]
    g = 1.0 / (y.std() * np.sqrt(3) / np.pi)
    b = m.copy()
    Z = np.column_stack([y, X])
    for _ in range(iters):
        z = g * y + X @ b
        pz = sig(z)
        grad_z = 1.0 - 2.0 * pz
        hz = -2.0 * pz * (1 - pz)
        grad = Z.T @ grad_z
        grad[0] += len(y) / g
        grad[1:] -= lam * (b - m)
        H = (Z * hz[:, None]).T @ Z
        H[0, 0] -= len(y) / g ** 2
        H[1:, 1:] -= np.diag(lam)
        step = np.linalg.solve(H, -grad)
        t = 1.0
        while g + t * step[0] <= 0:
            t *= 0.5
        g += t * step[0]
        b += t * step[1:]
        if np.abs(step).max() < 1e-9:
            break
    z = g * y + X @ b
    pz = sig(z)
    hz = -2.0 * pz * (1 - pz)
    H = (Z * hz[:, None]).T @ Z
    H[0, 0] -= len(y) / g ** 2
    H[1:, 1:] -= np.diag(lam)
    cov = np.linalg.inv(-H)
    return g, b, np.sqrt(np.diag(cov))


def fit_bin(X, yb, lam, m, iters=100):
    b = m.copy()
    for _ in range(iters):
        pr = sig(X @ b)
        grad = X.T @ (yb - pr) - lam * (b - m)
        H = (X * (pr * (1 - pr))[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(H, grad)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    pr = sig(X @ b)
    H = (X * (pr * (1 - pr))[:, None]).T @ X + np.diag(lam)
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


X = np.column_stack([np.ones(n)] + [B[k][known] for k in names])
p = X.shape[1]
lam = np.zeros(p)
lam[-8:] = 1.0 / 0.4 ** 2          # sector effects shrunk toward 0 (sd 0.4), everything else flat
m0 = np.zeros(p)
g, b, se = fit_cont(X, y, lam, m0)
bb, seb = fit_bin(X, lossk, lam, m0)
print("== continuous (logistic-error) fit vs binary logistic fit, both flat priors except sectors (sd 0.4); n=%d" % n)
print("scale s = 1/g = %.4f (se of g %.3f)" % (1 / g, se[0]))
print(f"{'':12s} {'cont beta':>10s} {'se':>6s} {'bin beta':>9s} {'se':>6s} {'note':>7s} {'(cont-note)/se':>14s}")
for i, nm in enumerate(["intercept"] + names):
    note = NOTE.get(nm)
    extra = f" {note:+7.3f} {(b[i]-note)/se[i+1]:+14.2f}" if note is not None else ""
    print(f"{nm:12s} {b[i]:+10.3f} {se[i+1]:6.3f} {bb[i]:+9.3f} {seb[i]:6.3f}{extra}")

eta = X @ b
print("\n== calibration of the continuous-fit index against the binary outcome (logistic regression of loss on eta)")
C = np.column_stack([np.ones(n), eta])
cb, cse = fit_bin(C, lossk, np.zeros(2), np.zeros(2))
print("intercept %.3f (se %.3f), slope %.3f (se %.3f)   [ideal 0 and 1]" % (cb[0], cse[0], cb[1], cse[1]))
print("mean sigmoid(eta) = %.4f, observed loss rate = %.4f" % (sig(eta).mean(), lossk.mean()))
pr = sig(eta)
qs = np.quantile(pr, [0, .2, .4, .6, .8, 1])
for i in range(5):
    r = (pr >= qs[i]) & ((pr < qs[i + 1]) if i < 4 else (pr <= qs[i + 1]))
    print(f"  predicted [{qs[i]:.3f},{qs[i+1]:.3f}) n={r.sum()} mean pred={pr[r].mean():.3f} observed={lossk[r].mean():.3f}")

print("\n== year-block stability of the continuous fit (years 0-7 vs 8-14), same priors")
for lo, hi in ((0, 7), (8, 14)):
    r = (d["year"][known] >= lo) & (d["year"][known] <= hi)
    g_, b_, se_ = fit_cont(X[r], y[r], lam, m0)
    print(f"years {lo}-{hi} n={r.sum()} s={1/g_:.3f}: " + "  ".join(f"{nm}={b_[i+1]:+.2f}({se_[i+2]:.2f})" for i, nm in enumerate(names[:12])))
