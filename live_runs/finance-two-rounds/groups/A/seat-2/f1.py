import numpy as np, r2lib
F, R = r2lib.data(); T = len(R)
fl, sp = r2lib.flags(F); days = np.where(fl)[0]
TH = ((0, 500), (500, 1000), (1000, 1500))
print("burst days flagged by relative detector (spread > 4 x trailing-250 median of past days): %d of %d ; per third %s ; first flagged day %d ; day of 10th burst %d ; day of 11th burst %d" % (len(days), T, [int(fl[i:j].sum()) for i, j in TH], days[0], days[9], days[10]))
print("spread of f05: median over non-burst days %.3f, max over non-burst days %.3f, min over burst days %.3f" % (np.median(sp[~fl]), sp[~fl].max(), sp[fl].min()))
B = np.array([r2lib.book(F[s][:, 5]) for s in range(T)])
g = (B * R).sum(axis=1) * 1e4
def st(v): return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)
m, se, n = st(g[fl]); print("pure f05 rank book GROSS return on burst days: mean %.2f bp per burst day, se %.2f, t %.2f, n %d, share of burst days positive %.3f" % (m, se, m / se, n, (g[fl] > 0).mean()))
for i, j in TH:
    x = g[i:j][fl[i:j]]; m, se, n = st(x); print("  third days %d-%d: mean %.2f bp per burst day, se %.2f, t %.2f, n %d" % (i, j - 1, m, se, m / se, n))
m, se, n = st(g[~fl]); print("pure f05 rank book GROSS return on non-burst days: mean %.3f bp per day, se %.3f, t %.2f, n %d" % (m, se, m / se, n))
print("round-trip cost of a stand-alone gross-1 f05 book held one day (flat -> book -> flat): turnover 2.000, cost 20.00 bp per burst")
print("pairs of consecutive burst days: %d" % int((fl[1:] & fl[:-1]).sum()))
P = [r2lib.book(F[0][:, 3])]
for s in range(1, T):
    w = 0.75 * P[-1] + 0.25 * r2lib.book(F[s][:, 3]); w = w - w.mean(); P.append(w / np.abs(w).sum())
P = np.array(P)
for k in (0.25, 0.5, 1.0):
    ent = []; ext = []; gain = []
    for s in days:
        if s == 0 or s + 1 >= T or fl[s - 1] or fl[s + 1]: continue
        w = (1 - k) * P[s] + k * B[s]; w = w - w.mean(); w = w / np.abs(w).sum()
        ent.append(np.abs(w - P[s - 1]).sum() - np.abs(P[s] - P[s - 1]).sum())
        ext.append(np.abs(P[s + 1] - w).sum() - np.abs(P[s + 1] - P[s]).sum())
        gain.append(((w - P[s]) * R[s]).sum() * 1e4)
    ent = np.array(ent); ext = np.array(ext); gain = np.array(gain); net = gain - 10 * (ent + ext)
    se = net.std(ddof=1) / np.sqrt(len(net))
    print("tilt k=%.2f over the f03 slow base path, isolated burst days n=%d (f05 sign +1, no warm-up): extra turnover in %.3f out %.3f, extra round-trip cost %.2f bp, extra gross %.2f bp, extra net %.2f bp per burst (se %.2f, t %.2f)" % (k, len(ent), ent.mean(), ext.mean(), 10 * (ent + ext).mean(), gain.mean(), net.mean(), se, net.mean() / se))
gb = g[days]; cm = np.array([gb[:i].mean() if i >= 10 else np.nan for i in range(len(gb))]); ok = np.isfinite(cm)
print("sign learned from trailing mean of past bursts: bursts with at least 10 past bursts %d ; of these learned sign positive %d ; smallest trailing mean %.2f bp" % (int(ok.sum()), int((cm[ok] > 0).sum()), np.nanmin(cm)))
