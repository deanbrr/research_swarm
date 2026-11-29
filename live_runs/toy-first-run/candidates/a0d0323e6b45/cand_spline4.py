"""B.1 semi-parametric model: y = w0 + f(a) + w_b * b + w_ab * a * b; c unused.
f is a restricted cubic spline in a with 4 knots at the 5%..95% quantiles of a (linear beyond the outer knots),
fitted by least squares on all 500 public rows. Inputs are clipped to the training box first."""
LO = [-3.259132, -2.522189]
HI = [2.734318, 3.078096]
KN = [-1.6909627999999999, -0.41778485000000004, 0.38815625000000026, 1.7293785499999987]
W = [0.14101353511359224, 1.6259908109849406, -0.5766119683139068, 6.5091827341554795, -0.7776735753194416, 0.9051749284390183]


def _p(u):
    return u * u * u if u > 0.0 else 0.0


def predict(rows):
    k = KN
    n = len(k)
    sc = (k[n - 1] - k[0]) ** 2
    den = k[n - 1] - k[n - 2]
    out = []
    for r in rows:
        a = min(max(float(r["a"]), LO[0]), HI[0])
        b = min(max(float(r["b"]), LO[1]), HI[1])
        v = W[0] + W[1] * a
        for j in range(n - 2):
            s = (_p(a - k[j]) - _p(a - k[n - 2]) * (k[n - 1] - k[j]) / den + _p(a - k[n - 1]) * (k[n - 2] - k[j]) / den) / sc
            v += W[2 + j] * s
        v += W[n] * b + W[n + 1] * a * b
        out.append(float(v))
    return out
