"""Seat B.2, step 1: this seat's regime put through the synthesist's scalar-control solver.

A MODEL computation: it reads no data file and produces no score of any candidate.
solve(), path() and merit() are imported from an unmodified copy of
groups/_roles/synthesist/leap2_scalar_control.py (sha256 139fe5fe...8946); only the grids of the
comparison are wider here, because at c near 1.8 the best half-life and the best half-width lie
beyond the original grids (half-life up to 8, half-width up to 0.6).

A band centred on k*a with half-width h is the band centred on a with half-width h/k, scaled by k,
and the figure of merit does not change with a constant scale: so only k = 1 is scanned and the
half-width is reported in units of the forecast sd.

Usage:  ... python -I s01_solver_myregime.py <phi> <c>      -> s01_solver_phi<phi>_c<c>.txt
"""
import sys
import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
from leap2_scalar_control import solve, path, merit  # noqa: E402

HLS = (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
HS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5)


def ema_path(a, hl):
    al = 1 - 0.5 ** (1 / hl)
    x = np.empty(len(a))
    xp = al * a[0]
    x[0] = xp
    al_ = float(al)
    for t, v in enumerate(a.tolist()):
        if t:
            xp = xp + al_ * (v - xp)
            x[t] = xp
    return x


def band_path(a, h):
    x = np.empty(len(a))
    xp = 0.0
    for t, v in enumerate(a.tolist()):
        lo = v - h
        hi = v + h
        if xp < lo:
            xp = lo
        elif xp > hi:
            xp = hi
        x[t] = xp
    return x


def product_path(phi, n=400000, seed=2):
    """Product of two independent Gaussian AR(1), each with persistence sqrt(phi): unit variance, acf phi^L, excess kurtosis 6."""
    rng = np.random.default_rng(seed)
    q = np.sqrt(phi)
    out = []
    for _ in range(2):
        e = (rng.standard_normal(n) * np.sqrt(1 - q * q)).tolist()
        z = np.empty(n)
        zp = float(rng.standard_normal())
        z[0] = zp
        for t in range(1, n):
            zp = q * zp + e[t]
            z[t] = zp
        out.append(z)
    return out[0] * out[1]


def scan(a, c, label, out, opt_x=None):
    n = len(a)
    free = np.sqrt((a * a).mean())
    raw, raw_to = merit(a, a.copy(), c)
    out.append("[%s] untreated (x = a): keeps %.4f of the zero-cost figure of merit ; turnover per gross %.4f" % (label, raw / free, raw_to))
    best_e = (None, -9.0, None)
    row = []
    for hl in HLS:
        xe = ema_path(a, hl)
        v, to = merit(a, xe, c)
        row.append("hl=%g:%.4f" % (hl, v / free))
        if v > best_e[1]:
            best_e = (hl, v, xe)
    out.append("[%s] EMA scan, fraction kept by half-life: %s" % (label, " ".join(row)))
    best_b = (None, -9.0, None)
    row = []
    for h in HS:
        xb = band_path(a, h)
        v, to = merit(a, xb, c)
        row.append("h=%.2f:%.4f" % (h, v / free))
        if v > best_b[1]:
            best_b = (h, v, xb)
    out.append("[%s] band scan (centre a), fraction kept by half-width in forecast sd: %s" % (label, " ".join(row)))
    e_to = merit(a, best_e[2], c)[1]
    b_to = merit(a, best_b[2], c)[1]
    out.append("[%s] best EMA: half-life %g keeps %.4f ; turnover per gross %.4f ; mean|x|/mean|a| %.4f" % (
        label, best_e[0], best_e[1] / free, e_to, np.abs(best_e[2]).mean() / np.abs(a).mean()))
    out.append("[%s] best band: half-width %.2f keeps %.4f ; turnover per gross %.4f ; mean|x|/mean|a| %.4f" % (
        label, best_b[0], best_b[1] / free, b_to, np.abs(best_b[2]).mean() / np.abs(a).mean()))
    out.append("[%s] PREDICTED GAIN of the best constant band over the best EMA: %+.2f%%  (EMA end of grid: %s ; band end of grid: %s)" % (
        label, 100 * (best_b[1] / best_e[1] - 1), best_e[0] in (HLS[0], HLS[-1]), best_b[0] in (HS[0], HS[-1])))
    for f in (2.0 / 3.0, 1.5):
        xb = band_path(a, f * best_b[0])
        v = merit(a, xb, c)[0]
        out.append("[%s] band at %.2f x the best half-width (h=%.3f): keeps %.4f ; against the best EMA %+.2f%%" % (
            label, f, f * best_b[0], v / free, 100 * (v / best_e[1] - 1)))
    if opt_x is not None:
        v, to = merit(a, opt_x, c)
        out.append("[%s] optimal policy of the Gaussian problem: keeps %.4f ; turnover per gross %.4f ; against the best EMA %+.2f%% ; against the best band %+.2f%%" % (
            label, v / free, to, 100 * (v / best_e[1] - 1), 100 * (v / best_b[1] - 1)))
    # the two FIXED rules (tuned at 1x) re-priced at 0, 1, 2, 3 times the cost rate: the red-team's test (b)
    row = []
    for m in (0, 1, 2, 3):
        ve = merit(a, best_e[2], m * c)[0]
        vb = merit(a, best_b[2], m * c)[0]
        row.append("%dx: EMA %.4f band %.4f lead %+.2f%%" % (m, ve / free, vb / free, 100 * (vb / ve - 1)))
    out.append("[%s] the same two rules re-priced at multiples of the cost rate: %s" % (label, " | ".join(row)))
    return best_e, best_b


def main():
    phi = float(sys.argv[1])
    c = float(sys.argv[2])
    out = []
    out.append("== s01 scalar trading-control problem at this seat's regime: phi=%.3f c=%.3f (model computation, no data, no score) ==" % (phi, c))
    ag, lo, hi = solve(phi, c)
    e = np.interp([0.0, 1.0, 2.0], ag, lo), np.interp([0.0, 1.0, 2.0], ag, hi)
    out.append("optimal no-trade interval at forecast a=0: [%+.2f, %+.2f]  a=1: [%+.2f, %+.2f]  a=2: [%+.2f, %+.2f]" % (
        e[0][0], e[1][0], e[0][1], e[1][1], e[0][2], e[1][2]))
    k1 = 0.5 * (e[0][1] + e[1][1])
    k2 = 0.25 * (e[0][2] + e[1][2])
    h0 = 0.5 * (e[1][0] - e[0][0])
    h1 = 0.5 * (e[1][1] - e[0][1])
    h2 = 0.5 * (e[1][2] - e[0][2])
    out.append("optimal policy as a band: centre slope k = %.3f (at a=1), %.3f (at a=2) ; half-width %.3f, %.3f, %.3f at a=0,1,2 ; half-width / k = %.3f (at a=1)" % (
        k1, k2, h0, h1, h2, h1 / k1))
    a = path(phi)
    n = len(a)
    L = np.interp(a, ag, lo)
    H = np.interp(a, ag, hi)
    x = np.empty(n)
    xp = 0.0
    Ll = L.tolist()
    Hl = H.tolist()
    for t in range(n):
        xp = min(max(xp, Ll[t]), Hl[t])
        x[t] = xp
    scan(a, c, "Gaussian AR(1) path", out, opt_x=x)
    ap = product_path(phi)
    out.append("product path: sd %.4f excess kurtosis %.2f lag-1 acf %.4f E|a|/sd %.4f" % (
        ap.std(), ((ap / ap.std()) ** 4).mean() - 3, np.corrcoef(ap[1:], ap[:-1])[0, 1], np.abs(ap).mean() / ap.std()))
    Lp = np.interp(ap, ag, lo).tolist()
    Hp = np.interp(ap, ag, hi).tolist()
    xo = np.empty(n)
    xp = 0.0
    for t in range(n):
        xp = min(max(xp, Lp[t]), Hp[t])
        xo[t] = xp
    scan(ap, c, "product-of-two-AR(1) path", out, opt_x=xo)
    txt = "\n".join(out) + "\n"
    with open(SEAT + "/s01_solver_phi%.2f_c%.2f.txt" % (phi, c), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
