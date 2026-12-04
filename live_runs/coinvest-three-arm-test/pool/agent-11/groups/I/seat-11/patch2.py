s = open("body.py", encoding="utf-8").read()
old = '''def predict(history, current):'''
new = '''def _latent_fit(Z, lm, m, s, lo, hi):
    """Slopes from the continuous outcome. log multiple = location - scale * (Z b) + scale * e with
    e standard logistic, so that P(log multiple < 0) = sigmoid(a + Z b): b is in log-odds units and
    takes the same prior N(m, s^2) as the logistic regression. Concave in (1/scale, a, b)."""
    n = Z.shape[0]
    sd = float(np.std(lm)) if n > 1 else 0.7
    tau0 = 1.0 / max(0.5513 * sd, 0.05)
    b0 = np.clip(m, lo, hi)
    a0 = -tau0 * float(np.mean(lm)) - float(np.mean(Z @ b0))
    x0 = np.concatenate([[tau0, a0], b0])
    prec = 1.0 / (s * s)

    def fun(v):
        tau = v[0]
        e = tau * lm + v[1] + Z @ v[2:]
        dv = v[2:] - m
        nll = float(np.sum(e + 2.0 * np.logaddexp(0.0, -e))) - n * float(np.log(tau)) + 0.5 * float(np.sum(prec * dv * dv))
        g = 2.0 * _sigmoid(e) - 1.0
        grad = np.concatenate([[float(g @ lm) - n / tau, float(g.sum())], Z.T @ g + prec * dv])
        return nll, grad

    bnds = [(0.05, 50.0), (None, None)] + [(float(l), float(h)) for l, h in zip(lo, hi)]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnds,
                   options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-8})
    v = res.x if np.all(np.isfinite(res.x)) else x0
    return np.asarray(v[2:], dtype=float)


def predict(history, current):'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''            a, b = _map_fit(Zk, y, m, float(CFG["prior_sd"]), lo, hi)
        p = _sigmoid(a + Zc @ b)'''
new2 = '''            if CFG["mode"] == "latent":
                mult = np.asarray(history["multiple"], dtype=float)[known]
                ok = np.isfinite(mult)
                lm = np.log(np.clip(np.where(ok, mult, 1.0), 0.02, 100.0))
                b = _latent_fit(Zk[ok], lm[ok], m, float(CFG["prior_sd"]), lo, hi) if ok.sum() >= 5 else np.clip(m, lo, hi)
                a = _intercept(Zk @ b, y)
            else:
                a, b = _map_fit(Zk, y, m, float(CFG["prior_sd"]), lo, hi)
        p = _sigmoid(a + Zc @ b)'''
assert old2 in s
s = s.replace(old2, new2, 1)
open("body.py", "w", encoding="utf-8", newline="\n").write(s)

t = open("make.py", encoding="utf-8").read()
old3 = '''}


def main():'''
new3 = '''    "e6_latent_clamp": ("As e5, the slopes learned from the continuous outcome (log multiple) instead of the binary loss.",
                        {"mode": "latent", "mult": HAIR, "prior_sd": 0.15, "clamp": True}),
}


def main():'''
assert old3 in t
t = t.replace(old3, new3, 1)
open("make.py", "w", encoding="utf-8", newline="\n").write(t)
print("patched")
