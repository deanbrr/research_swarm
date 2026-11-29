"""Own simulation (NOT evaluator scores): f03-prior ridge in the F01-DEAD and NO-SIGNAL worlds. usage: python sim_p03.py <train.npz> <seat-1> <seat-2>"""
import sys, importlib.util
import numpy as np
npz, seat, s2 = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(npz); F0 = z["features"].astype(float); R0 = z["fwd_returns"].astype(float)
T, N, K = F0.shape
def run(path, F, R):
    sp = importlib.util.spec_from_file_location("c", path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); W = np.zeros((T, N))
    for t in range(T): W[t] = m.positions(F[:t + 1], R[:t])
    W = W - W.mean(1, keepdims=True)
    to = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, N)))).sum(1)
    return (W * R).sum(1) - 0.001 * to, to
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
C = {"inc": f"{seat}/c0_incumbent.py", "f03slow": f"{s2}/r2_R1_base.py", "ewr080": f"{seat}/ewr_h080.py", "ewr080_p03": f"{seat}/ewr_h080_p03.py"}
n, to = run(C["ewr080_p03"], F0, R0); print(f"DEV ewr080_p03 (simulation): sharpe {sh(n):+.4f} turnover {to.mean():.4f}")
for seed in range(3):
    rng = np.random.default_rng(100 + seed); F1 = F0.copy()
    for t in range(750, T): F1[t, :, 1] = F0[t, rng.permutation(N), 1]
    res = {k: run(p, F1, R0)[0] for k, p in C.items()}
    for k in ("ewr080", "ewr080_p03"):
        x = res[k][750:]; d = x - res["f03slow"][750:]; se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"F01DEAD seed {seed} {k}: sharpe {sh(x):+.3f} (f03slow {sh(res['f03slow'][750:]):+.3f}) | minus f03slow {d.mean()*1e4:+.3f} bp/day se {se*1e4:.3f} t {d.mean()/se:+.2f} | by 150-day block " + " ".join(f"{d[a:a+150].mean()*1e4:+.2f}" for a in range(0, 750, 150)))
acc = []
for seed in range(5):
    rng = np.random.default_rng(seed); R1 = R0.copy()
    for t in range(750, T): R1[t] = R0[t, rng.permutation(N)]
    x = run(C["ewr080_p03"], F0, R1)[0][750:]; i = run(C["inc"], F0, R1)[0][750:]; d = x - i; acc.append(d.mean())
    print(f"NOSIG seed {seed} ewr080_p03: sharpe {sh(x):+.3f} | minus incumbent {d.mean()*1e4:+.3f} bp/day")
print(f"NOSIG mean over 5 seeds ewr080_p03: minus incumbent {np.mean(acc)*1e4:+.3f} bp/day")
