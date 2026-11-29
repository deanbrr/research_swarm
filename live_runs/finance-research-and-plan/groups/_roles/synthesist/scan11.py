"""Does the common daily level of f09 (known at the close) gate the relation of f01, f03, f06 or f07*f10 to the label?
Daily Pearson IC by quintile of the f09 daily mean, and with an exponentially smoothed level. Public dev file; descriptive, not a score."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
lvl = X[:, :, 9].mean(1)
sm = np.zeros(T); sm[0] = lvl[0]
for t in range(1, T): sm[t] = 0.9 * sm[t - 1] + 0.1 * lvl[t]
sigs = {"f01": Xd[:, :, 1], "f03": Xd[:, :, 3], "f06": Xd[:, :, 6], "f07*f10": prod}
for nm, state in (("f09 daily mean", lvl), ("f09 daily mean, exponentially smoothed (0.9)", sm)):
    q = np.argsort(np.argsort(state)) * 5 // T
    print(f"{nm}: quintile means of the state " + " ".join(f"{state[q == i].mean():+.2f}" for i in range(5)))
    for sn, s in sigs.items():
        c = icser(s, Rd)
        print(f"  IC {sn:<8s} by quintile: " + " ".join(f"{c[q == i].mean():+.4f}" for i in range(5)) + f" | se per quintile about {c.std()/np.sqrt(300):.4f} | corr with state {np.corrcoef(c, state)[0,1]:+.4f} | halves {np.corrcoef(c[:750], state[:750])[0,1]:+.4f} {np.corrcoef(c[750:], state[750:])[0,1]:+.4f}")
