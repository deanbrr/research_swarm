"""Seat B.2, step 3: PRIVATE REPLICA decomposition of the first test of M000011.  Not scores.

 1. finer half-life grid for arm A around its optimum
 2. the slow leg alone (burst slope set to 0): EMA scan against the band, the cleanest test of
    the scalar model's prediction (a)
 3. arm C (band on the slow target + separate one-day burst leg), arm B at 2/3 and 1.5 x the
    solver's half-width, and the red-team control "arm A at arm B's daily size"
 4. where the banded book's turnover comes from: band moves, the evaluator's demeaning, the gross cap
 5. each leg alone by third of the period (the charter's stop rule)
Output: s03_decompose.txt
Run: uv run --no-project --python 3.12 --with numpy --with scipy python -I s03_decompose.py
"""
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
T, N = X.shape[0], X.shape[1]
A_FILE, B_FILE, C_FILE, AS_FILE = (SEAT + "/" + f for f in ("armA_ema.py", "armB_band.py", "armC_band_overlay.py", "armA_sizedB.py"))
out = [rp.HEADER]


def rel(b, a):
    return 100 * (b / a - 1)


def cmp_line(name, sb, sa):
    return "%-46s net %+6.2f%% | thirds %s | at 0x,1x,2x,3x cost %s" % (
        name, rel(sb["net"], sa["net"]), " ".join("%+6.2f%%" % rel(b, a) for a, b in zip(sa["thirds"], sb["thirds"])),
        " ".join("%+7.2f%%" % rel(b, a) for a, b in zip(sa["mult"], sb["mult"])))


# ---- 1. finer grid for arm A
out.append("== 1. arm A, finer half-life grid ==")
fine = {}
for hl in (1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5):
    fine[hl] = rp.run(rp.load_candidate(A_FILE, HALF_LIFE=hl), X, R)
    out.append(rp.line("A half-life %g" % hl, rp.summary(fine[hl])))
bestA = max(fine, key=lambda h: rp.sharpe(fine[h]["net"]))
out.append("best half-life of the finer grid: %g" % bestA)
resA = fine[bestA]
sA = rp.summary(resA)
resB = rp.run(rp.load_candidate(B_FILE), X, R)
sB = rp.summary(resB)
out.append(rp.line("B band 0.50", sB))
out.append(cmp_line("B (0.50) against best A (half-life %g)" % bestA, sB, sA))

# ---- 2. the slow leg alone
out.append("")
out.append("== 2. the slow leg alone (burst slope 0): the scalar model's own setting ==")
slowA = {}
for hl in (0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 12):
    slowA[hl] = rp.run(rp.load_candidate(A_FILE, HALF_LIFE=float(hl), SLOPE_BURST=0.0), X, R)
    out.append(rp.line("slow-only EMA half-life %g" % hl, rp.summary(slowA[hl])))
bestS = max(slowA, key=lambda h: rp.sharpe(slowA[h]["net"]))
sSA = rp.summary(slowA[bestS])
out.append("best half-life, slow leg alone: %g ; untreated (half-life 0) keeps %.4f of its own gross Sharpe ; the best EMA keeps %.4f of the untreated gross Sharpe" % (
    bestS, rp.summary(slowA[0])["net"] / rp.summary(slowA[0])["gross"], sSA["net"] / rp.summary(slowA[0])["gross"]))
slowB = {}
for hr in (0.25, 1.0 / 3.0, 0.4, 0.5, 0.6, 0.75, 1.0):
    slowB[hr] = rp.run(rp.load_candidate(B_FILE, H_REL=hr, SLOPE_BURST=0.0), X, R)
    s = rp.summary(slowB[hr])
    out.append(rp.line("slow-only band H_REL %.3f" % hr, s))
    out.append("   " + cmp_line("against the best slow-only EMA (half-life %g)" % bestS, s, sSA))
out.append("slow-only band 0.50 keeps %.4f of the untreated gross Sharpe (solver at phi 0.94, c 1.80: band 0.79-0.80, best EMA 0.74-0.76, untreated 0.50-0.56)" % (
    rp.summary(slowB[0.5])["net"] / rp.summary(slowA[0])["gross"]))

# ---- 3. arm C, other half-widths, the sizing control
out.append("")
out.append("== 3. the other arms on the full forecast ==")
resC = rp.run(rp.load_candidate(C_FILE), X, R)
sC = rp.summary(resC)
out.append(rp.line("C band on slow + one-day burst leg", sC))
out.append(cmp_line("C against best A: prediction (a)", sC, sA))
out.append(cmp_line("B against C: prediction (b), unifying", sB, sC))
for hr in (1.0 / 3.0, 0.75):
    r_ = rp.run(rp.load_candidate(B_FILE, H_REL=hr), X, R)
    s = rp.summary(r_)
    out.append(rp.line("B band H_REL %.3f" % hr, s))
    out.append(cmp_line("B (H_REL %.3f) against best A" % hr, s, sA))
resAS = rp.run(rp.load_candidate(AS_FILE, HALF_LIFE=float(bestA)), X, R)
sAS = rp.summary(resAS)
out.append(rp.line("A at B's daily size (red-team c)", sAS))
out.append(cmp_line("A at B's daily size against best A", sAS, sA))
out.append(cmp_line("B against A at B's daily size", sB, sAS))
out.append("check: max |gross of 'A at B's size' - gross of B| over days = %.3e" % np.abs(resAS["expo"] - resB["expo"]).max())
# the same control, cheaper to read: arm A scaled by a constant per day type (burst / day after / other)
burst = X[:, :, 5].std(1) > 3.0
after = np.r_[False, burst[:-1]] & ~burst
other = ~burst & ~after
out.append("B's mean gross by day type: burst %.4f, day after %.4f, other %.4f" % (resB["expo"][burst].mean(), resB["expo"][after].mean(), resB["expo"][other].mean()))

# ---- 4. where the banded book's turnover comes from


def band_replay(h_rel, with_burst=True, neutral=False):
    """Arm B re-implemented with counters.  neutral=True: shift the band by a common amount so that
    the moves sum to zero (no demeaning trade is then needed)."""
    book = np.zeros(N)
    sd_sum = 0.0
    W = np.empty((T, N))
    c_band = c_final = 0.0
    n_cap = 0
    n_moved = 0
    for t in range(T):
        x = X[t]
        p = x[:, 7] * x[:, 10]
        f = 5.8 * (p - p.mean())
        sd_sum += (f / np.abs(f).sum()).std()
        h = h_rel * sd_sum / (t + 1)
        tg = f.copy()
        if with_burst and x[:, 5].std() > 3.0:
            tg = tg + 4.9 * (x[:, 5] - x[:, 5].mean())
        tg = tg - tg.mean()
        tg = tg / np.abs(tg).sum()

        def step(delta):
            return np.minimum(np.maximum(book, tg + delta - h), tg + delta + h)
        w = step(0.0)
        if neutral:
            f0 = w.sum() - book.sum()
            if abs(f0) > 1e-15:
                lo, hi = (-1.0, 0.0) if f0 > 0 else (0.0, 1.0)
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    fm = step(mid).sum() - book.sum()
                    if f0 > 0:
                        if fm > 0:
                            hi = mid
                        else:
                            lo = mid
                    else:
                        if fm < 0:
                            lo = mid
                        else:
                            hi = mid
                w = step(lo if f0 > 0 else hi)
        c_band += np.abs(w - book).sum()
        n_moved += int((np.abs(w - book) > 1e-12).sum())
        w = w - w.mean()
        g = np.abs(w).sum()
        if g > 1.0:
            w = w / g
            n_cap += 1
        c_final += np.abs(w - book).sum()
        book = w
        W[t] = w
    gross = (W * R).sum(1)
    prev = np.vstack([np.zeros((1, N)), W[:-1]])
    to = np.abs(W - prev).sum(1)
    res = {"W": W, "gross": gross, "to": to, "net": gross - rp.COST * to, "expo": np.abs(W).sum(1)}
    return res, c_band / T, c_final / T, n_cap, n_moved / T


out.append("")
out.append("== 4. where the banded book's turnover comes from (arm B re-implemented with counters) ==")
for nm, wb in (("full forecast", True), ("slow leg alone", False)):
    r0, cb, cf, ncap, nm_ = band_replay(0.5, with_burst=wb, neutral=False)
    ref = resB if wb else slowB[0.5]
    out.append("%s, band as specified: max |weights - the candidate's| = %.2e ; turnover of the band moves alone %.4f a day, after the evaluator's demeaning and cap %.4f a day (+%.1f%%) ; cap binds on %d days ; assets moved by the band per day %.1f of 40" % (
        nm, np.abs(r0["W"] - ref["W"]).max(), cb, cf, 100 * (cf / cb - 1), ncap, nm_))
    r1, cb1, cf1, ncap1, nm1 = band_replay(0.5, with_burst=wb, neutral=True)
    s1 = rp.summary(r1)
    out.append(rp.line("  dollar-neutral band (diagnostic)", s1))
    out.append("  dollar-neutral band: turnover of the band moves %.4f, after the evaluator's steps %.4f (+%.1f%%) ; cap binds on %d days ; assets moved per day %.1f" % (
        cb1, cf1, 100 * (cf1 / cb1 - 1), ncap1, nm1))
    out.append("  " + cmp_line("dollar-neutral band against the band as specified", s1, rp.summary(ref)))
    out.append("  " + cmp_line("dollar-neutral band against the best EMA of that forecast", s1, sA if wb else sSA))

# ---- 5. each leg alone, by third (the charter's stop rule), from the replica
out.append("")
out.append("== 5. each leg alone ==")
out.append(rp.line("carrier alone: EMA %g of f07*f10" % bestA, rp.summary(rp.run(rp.load_candidate(A_FILE, HALF_LIFE=float(bestA), SLOPE_BURST=0.0), X, R))))
# burst leg alone: flat except on burst days
Wb = np.zeros((T, N))
for t in np.where(burst)[0]:
    v = X[t, :, 5] - X[t, :, 5].mean()
    Wb[t] = v / np.abs(v).sum()
gross = (Wb * R).sum(1)
prev = np.vstack([np.zeros((1, N)), Wb[:-1]])
to = np.abs(Wb - prev).sum(1)
out.append(rp.line("burst leg alone (flat on other days)", rp.summary({"net": gross - rp.COST * to, "gross": gross, "to": to, "expo": np.abs(Wb).sum(1)})))

txt = "\n".join(out) + "\n"
with open(SEAT + "/s03_decompose.txt", "w") as fh:
    fh.write(txt)
print(txt)
