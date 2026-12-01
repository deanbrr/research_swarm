"""Seat B.2, stage r1e2, step Y1: the FULL carrier's regime put through the synthesist's scalar-control solver.

A MODEL computation: it reads no data file and produces no score of any candidate.
solve(), path() and merit() are imported from the unmodified copy of
groups/_roles/synthesist/leap2_scalar_control.py in this seat's directory (sha256 139fe5fe...8946).

Regime (r1e2/t00_regime_full.txt, features only): S = 5.1*demeaned(f03) + 5.8*demeaned(f07*f10):
  c = 10 bp / 7.565 bp = 1.32 ; lag-1 autocorrelation 0.925 ; the f03 leg is Gaussian with phi 0.899 and
  0.435 of the variance, the product leg has phi 0.9414, excess kurtosis 8 and 0.565 of the variance.
Two simulated paths: a Gaussian AR(1) at phi 0.925, and a MIXTURE path with the shapes of the two legs:
  sqrt(0.435) * Gaussian AR(1)(0.899) + sqrt(0.565) * product of two Gaussian AR(1)(sqrt(0.9414)).
Rules compared on each path (figure of merit = mean(a*x - c|dx|) / sqrt(mean(x^2)), scale free):
  untreated, EMA scan, band scan centred on the target, and THE ARM OF CONJECTURE M000065:
  a band of half-width 0.50 target sd around the target smoothed with an EMA of half-life 1 day.

Usage: uv run --no-project --python 3.12 --with numpy --with scipy python -I r1e2/t01_solver_full.py [phi] [c]
"""
import sys
import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
from leap2_scalar_control import solve, path, merit  # noqa: E402

HLS = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 24)
HS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0, 1.2)
W3, WP, PHI3, PHIP = 0.435, 0.565, 0.899, 0.9414


def ema_path(a, hl, start_full=False):
    al = float(1 - 0.5 ** (1 / hl))
    x = np.empty(len(a))
    xp = float(a[0]) if start_full else al * float(a[0])
    x[0] = xp
    for t, v in enumerate(a.tolist()):
        if t:
            xp = xp + al * (v - xp)
            x[t] = xp
    return x


def band_path(target, h):
    x = np.empty(len(target))
    xp = 0.0
    for t, v in enumerate(target.tolist()):
        lo = v - h
        hi = v + h
        if xp < lo:
            xp = lo
        elif xp > hi:
            xp = hi
        x[t] = xp
    return x


def ar1(phi, n, rng):
    e = (rng.standard_normal(n) * np.sqrt(1 - phi * phi)).tolist()
    z = np.empty(n)
    zp = float(rng.standard_normal())
    z[0] = zp
    for t in range(1, n):
        zp = phi * zp + e[t]
        z[t] = zp
    return z


def mixture_path(n=400000, seed=3):
    rng = np.random.default_rng(seed)
    g = ar1(PHI3, n, rng)
    q = float(np.sqrt(PHIP))
    p = ar1(q, n, rng) * ar1(q, n, rng)
    a = np.sqrt(W3) * g + np.sqrt(WP) * p
    return a / a.std()


def scan(a, c, label, out, opt_x=None):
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
    out.append("[%s] best EMA: half-life %g keeps %.4f ; turnover per gross %.4f ; mean|x|/mean|a| %.4f" % (
        label, best_e[0], best_e[1] / free, merit(a, best_e[2], c)[1], np.abs(best_e[2]).mean() / np.abs(a).mean()))
    out.append("[%s] best band: half-width %.2f keeps %.4f ; turnover per gross %.4f ; mean|x|/mean|a| %.4f" % (
        label, best_b[0], best_b[1] / free, merit(a, best_b[2], c)[1], np.abs(best_b[2]).mean() / np.abs(a).mean()))
    out.append("[%s] gain of the best constant band over the best EMA: %+.2f%%  (EMA end of grid: %s ; band end of grid: %s)" % (
        label, 100 * (best_b[1] / best_e[1] - 1), best_e[0] in (HLS[0], HLS[-1]), best_b[0] in (HS[0], HS[-1])))
    # the pre-registered half-width 0.50 around the raw target
    xb50 = band_path(a, 0.50)
    v50 = merit(a, xb50, c)[0]
    out.append("[%s] band 0.50 around the RAW target: keeps %.4f ; against the best EMA %+.2f%% ; turnover per gross %.4f ; mean|x|/mean|a| %.4f" % (
        label, v50 / free, 100 * (v50 / best_e[1] - 1), merit(a, xb50, c)[1], np.abs(xb50).mean() / np.abs(a).mean()))
    # the arm of M000065: band 0.50 (in sd of the smoothed target) around the EMA(half-life 1) target
    e1 = ema_path(a, 1.0, start_full=True)
    e1 = e1 / e1.std()
    xd = band_path(e1, 0.50)
    vd = merit(a, xd, c)[0]
    out.append("[%s] ARM OF M000065, band 0.50 around the EMA(1)-smoothed target: keeps %.4f ; against the best EMA %+.2f%% ; against the band 0.50 on the raw target %+.2f%% ; turnover per gross %.4f ; mean|x|/mean|a| %.4f" % (
        label, vd / free, 100 * (vd / best_e[1] - 1), 100 * (vd / v50 - 1), merit(a, xd, c)[1], np.abs(xd).mean() / np.abs(a).mean()))
    if opt_x is not None:
        v, to = merit(a, opt_x, c)
        out.append("[%s] optimal policy of the Gaussian problem: keeps %.4f ; turnover per gross %.4f ; against the best EMA %+.2f%%" % (
            label, v / free, to, 100 * (v / best_e[1] - 1)))
    row = []
    for m in (0, 1, 2, 3):
        ve = merit(a, best_e[2], m * c)[0]
        vb = merit(a, xb50, m * c)[0]
        vdm = merit(a, xd, m * c)[0]
        row.append("%dx: EMA %.4f | band0.50 %.4f lead %+.2f%% | M000065 arm %.4f lead %+.2f%%" % (
            m, ve / free, vb / free, 100 * (vb / ve - 1), vdm / free, 100 * (vdm / ve - 1)))
    out.append("[%s] the three FIXED rules (EMA tuned at 1x) re-priced at multiples of the cost rate:" % label)
    for r in row:
        out.append("      " + r)


def main():
    phi = float(sys.argv[1]) if len(sys.argv) > 1 else 0.925
    c = float(sys.argv[2]) if len(sys.argv) > 2 else 1.32
    out = []
    out.append("== t01 scalar trading-control problem at the FULL carrier regime: phi=%.3f c=%.3f (model computation, no data, no score) ==" % (phi, c))
    ag, lo, hi = solve(phi, c)
    e = np.interp([0.0, 1.0, 2.0], ag, lo), np.interp([0.0, 1.0, 2.0], ag, hi)
    out.append("optimal no-trade interval at forecast a=0: [%+.2f, %+.2f]  a=1: [%+.2f, %+.2f]  a=2: [%+.2f, %+.2f]" % (
        e[0][0], e[1][0], e[0][1], e[1][1], e[0][2], e[1][2]))
    k1 = 0.5 * (e[0][1] + e[1][1])
    h1 = 0.5 * (e[1][1] - e[0][1])
    out.append("optimal policy as a band: centre slope k = %.3f (at a=1) ; half-width %.3f ; half-width / k = %.3f" % (k1, h1, h1 / k1))

    def follow(a):
        L = np.interp(a, ag, lo).tolist()
        H = np.interp(a, ag, hi).tolist()
        x = np.empty(len(a))
        xp = 0.0
        for t in range(len(a)):
            xp = min(max(xp, L[t]), H[t])
            x[t] = xp
        return x

    a = path(phi)
    scan(a, c, "Gaussian AR(1) path", out, opt_x=follow(a))
    am = mixture_path()
    out.append("mixture path: sd %.4f excess kurtosis %.2f acf lag 1 %.4f lag 5 %.4f lag 10 %.4f E|a|/sd %.4f" % (
        am.std(), ((am / am.std()) ** 4).mean() - 3, np.corrcoef(am[1:], am[:-1])[0, 1], np.corrcoef(am[5:], am[:-5])[0, 1],
        np.corrcoef(am[10:], am[:-10])[0, 1], np.abs(am).mean() / am.std()))
    scan(am, c, "mixture path (f03-like + product-like)", out, opt_x=follow(am))
    txt = "\n".join(out) + "\n"
    with open(SEAT + "/r1e2/t01_solver_full_phi%.3f_c%.2f.txt" % (phi, c), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
