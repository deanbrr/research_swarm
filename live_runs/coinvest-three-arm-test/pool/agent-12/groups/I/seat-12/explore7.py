import numpy as np
P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])
y = d["loss"][known]; lm = np.log(d["multiple"][known])
q = d["sponsor_prior_quartile"][known]; sec = d["sector"][known]
print("loss rate (n) by sector x prior quartile (1..4, nan)")
for s in range(8):
    line = "sector %d: " % s
    for qq in [1, 2, 3, 4]:
        m = (sec == s) & (q == qq)
        line += "q%d %.2f (%2d)  " % (qq, y[m].mean() if m.any() else float('nan'), m.sum())
    m = (sec == s) & np.isnan(q)
    line += "first %.2f (%2d)" % (y[m].mean(), m.sum())
    m2 = (sec == s) & ~np.isnan(q)
    c = np.corrcoef(q[m2], y[m2])[0, 1]; c2 = np.corrcoef(q[m2], lm[m2])[0, 1]
    line += "  corr(q,loss)=%+.2f corr(q,logmult)=%+.2f n=%d" % (c, c2, m2.sum())
    print(line)
print("mean log multiple by sector x quartile")
for s in range(8):
    line = "sector %d: " % s
    for qq in [1, 2, 3, 4]:
        m = (sec == s) & (q == qq)
        line += "q%d %+.2f  " % (qq, lm[m].mean() if m.any() else float('nan'))
    print(line)
