"""Own simulation (NOT evaluator scores) of candidate files on unmodified and modified dev data.
usage: python sim.py <train.npz> <seat dir> <a_w250.py>"""
import sys, importlib.util
import numpy as np
npz, seat, w250 = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(npz); F0 = z["features"].astype(float); R0 = z["fwd_returns"].astype(float)
T, N, K = F0.shape
def load(path, tag):
    sp = importlib.util.spec_from_file_location(tag, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
def run(path, F, R):
    m = load(path, "c"); W = np.zeros((T, N))
    for t in range(T):
        W[t] = m.positions(F[:t + 1], R[:t])
    W = W - W.mean(1, keepdims=True); g = np.abs(W).sum(1, keepdims=True)
    W = np.where(g > 1, W / np.maximum(g, 1e-12), W)
    to = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, N)))).sum(1)
    return (W * R).sum(1) - 0.001 * to, to, W
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252) if x.std() > 0 else 0.0
def blocks(x): return " ".join(f"{sh(b):+.2f}" for b in np.array_split(x, len(x) // 150))
C = {"inc": f"{seat}/c0_incumbent.py", "w250": w250, "H040": f"{seat}/ewr_h040.py", "H080": f"{seat}/ewr_h080.py", "H160": f"{seat}/ewr_h160.py"}
print("0. COLD-START: book of a fresh module called once at t=1499 minus book of the incremental run (max abs diff)")
for k in ("H040", "H080", "H160"):
    n, to, W = run(C[k], F0, R0); m = load(C[k], "cold"); wc = np.asarray(m.positions(F0, R0[:T - 1]))
    wc = wc - wc.mean(); print(f"COLD {k}: max abs diff {np.abs(wc - W[-1]).max():.3e} gross of cold book {np.abs(wc).sum():.6f}")
print("1. UNMODIFIED dev (simulation): net Sharpe, turnover, 150-day blocks")
for k, p in C.items():
    n, to, _ = run(p, F0, R0); print(f"DEV {k}: sharpe {sh(n):+.4f} turnover {to.mean():.4f} from-day-250 {sh(n[250:]):+.4f} | blocks {blocks(n)}")
print("2. (a) NO SIGNAL: from day 750 each day's returns permuted across assets; days 750-1499")
acc = {k: [] for k in C}
for seed in range(5):
    rng = np.random.default_rng(seed); R1 = R0.copy()
    for t in range(750, T): R1[t] = R0[t, rng.permutation(N)]
    res = {k: run(p, F0, R1) for k, p in C.items()}
    ni = res["inc"][0][750:]
    for k in C:
        n = res[k][0][750:]; d = n - ni; se = d.std(ddof=1) / np.sqrt(len(d)); acc[k].append(d.mean())
        print(f"NOSIG seed {seed} {k}: sharpe {sh(n):+.3f} net {n.mean()*1e4:+.3f} bp/day turnover {res[k][1][750:].mean():.3f} | minus incumbent {d.mean()*1e4:+.3f} bp/day se {se*1e4:.3f} t {(d.mean()/se if se > 0 else 0):+.2f} | blocks {blocks(n)}")
for k in C: print(f"NOSIG mean over 5 seeds {k}: minus incumbent {np.mean(acc[k])*1e4:+.3f} bp/day")
print("3. (b) CHANGE at day 750; days 750-1499, Sharpe in 150-day blocks")
F1 = F0.copy(); F1[750:, :, 1] = F0[750:, :, 7]; F1[750:, :, 7] = F0[750:, :, 1]
F2 = F0.copy(); F2[750:, :, 1] = -F0[750:, :, 1]
for tag, Fm in (("SWAP f01<->f07", F1), ("FLIP f01", F2)):
    for k, p in C.items():
        n, to, _ = run(p, Fm, R0); n = n[750:]
        print(f"{tag} {k}: sharpe {sh(n):+.3f} turnover {to[750:].mean():.3f} | blocks {blocks(n)}")
