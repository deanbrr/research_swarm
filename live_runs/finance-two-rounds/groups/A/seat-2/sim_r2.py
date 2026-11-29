"""Red-team (c): detector under modified f05, OWN SIMULATION on modified dev data (not evaluator scores)."""
import numpy as np, r2lib
F, R = r2lib.data(); T = len(R); CUT = 750
fl0, sp0 = r2lib.flags(F)
def st(v): return v.mean() * 1e4, v.std(ddof=1) / np.sqrt(len(v)) * 1e4
def report(label, F2, cand="r2_R1_k050.py"):
    fl, sp = r2lib.flags(F2)
    nb, tb, _ = r2lib.run("r2_R1_base.py", F2, R)
    nt, tt, _ = r2lib.run(cand, F2, R)
    x = (nt - nb)[CUT:]; diff = np.abs(nt - nb) > 1e-12
    late = np.arange(T) >= CUT
    false_f = int((fl & ~fl0 & late).sum()); missed = int((fl0 & ~fl & late).sum())
    m, se = st(x)
    print("SIM %s [%s]: days %d-%d: flagged %d (original data %d), false flags %d on days %s, original bursts not flagged %d ; days where tilt book differs from base %d ; tilt minus base %.4f bp/day se %.4f t %s ; Sharpe base %.4f tilt %.4f ; turnover base %.4f tilt %.4f" % (
        label, cand, CUT, T - 1, int((fl & late).sum()), int((fl0 & late).sum()), false_f, [int(i) for i in np.where(fl & ~fl0 & late)[0]][:12], missed, int((diff & late).sum()), m, se, ("%.2f" % (m / se)) if se > 0 else "nan", r2lib.sharpe(nb[CUT:]), r2lib.sharpe(nt[CUT:]), tb[CUT:].mean(), tt[CUT:].mean()))
report("unmodified", F)
F3 = F.copy(); F3[CUT:, :, 5] *= 3.0
report("f05 x3 from day 750", F3)
report("f05 x3 from day 750", F3, "r2_R1_k100.py")
Fn = F.copy(); med = np.median(sp0[~fl0])
for s in np.where(fl0)[0]:
    if s >= CUT: Fn[s, :, 5] = Fn[s, :, 5] * (med / sp0[s])
report("bursts removed from day 750 (burst rows rescaled to the median spread)", Fn)
report("bursts removed from day 750 (burst rows rescaled to the median spread)", Fn, "r2_R1_k100.py")
rng = np.random.default_rng(0); Fp = F.copy()
for s in np.where(fl0)[0]:
    if s >= CUT: Fp[s, :, 5] = Fp[s, rng.permutation(F.shape[1]), 5]
report("burst rows permuted across assets from day 750 (bursts stay, information removed)", Fp)
Ff = F.copy(); Ff[CUT:, :, 5] *= -1.0
nb, tb, _ = r2lib.run("r2_R1_base.py", Ff, R); nt, tt, _ = r2lib.run("r2_R1_k050.py", Ff, R)
report("f05 sign flipped from day 750", Ff)
x = nt - nb; d = np.where(fl0 & (np.arange(T) >= CUT))[0]
m = r2lib.load("r2_R1_k050.py"); B = np.array([r2lib.book(Ff[s][:, 5]) @ R[s] for s in np.where(fl0)[0]]); days = np.where(fl0)[0]
cm = np.array([B[:i].mean() for i in range(1, len(B) + 1)])
flip = [int(days[i + 1]) for i in range(len(days) - 1) if days[i + 1] >= CUT and cm[i] < 0]
print("SIM sign flip: bursts from day 750 on: %d ; first burst day traded with the learned negative sign: %s ; bursts traded on the wrong side before that: %d ; tilt minus base on days 750-1499: before the sign turns %.4f bp/day, after %.4f bp/day" % (len(d), flip[0] if flip else None, int((d < flip[0]).sum()) if flip else len(d), x[CUT:flip[0]].mean() * 1e4 if flip else x[CUT:].mean() * 1e4, x[flip[0]:].mean() * 1e4 if flip else float("nan")))
