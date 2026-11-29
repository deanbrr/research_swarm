import json, numpy as np
D=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X={k:np.array([r[k] for r in D],float) for k in "abcy"}
n=len(D); print("rows:",n, "fields:",sorted(D[0].keys()))
print("non-finite values:",{k:int((~np.isfinite(v)).sum()) for k,v in X.items()})
print("duplicate input rows:", n-len({(r['a'],r['b'],r['c']) for r in D}))
for k,v in X.items():
    q=np.percentile(v,[0,1,25,50,75,99,100])
    print(f"{k}: mean {v.mean():.4f} sd {v.std(ddof=1):.4f} min {q[0]:.3f} p1 {q[1]:.3f} p25 {q[2]:.3f} median {q[3]:.3f} p75 {q[4]:.3f} p99 {q[5]:.3f} max {q[6]:.3f} n_abs_z_gt_4 {int((abs((v-v.mean())/v.std())>4).sum())}")
ks="abcy"
for i in range(4):
    for j in range(i+1,4):
        print(f"corr({ks[i]},{ks[j]}) = {np.corrcoef(X[ks[i]],X[ks[j]])[0,1]:.4f}")
idx=np.arange(n)
print("ids in file order sequential:", all(r['id']==f"train-{i:04d}" for i,r in enumerate(D)))
print(f"corr(row index, y) = {np.corrcoef(idx,X['y'])[0,1]:.4f}  (approx 2 s.e. band +-{2/np.sqrt(n):.4f})")
for k in "abc": print(f"corr(row index, {k}) = {np.corrcoef(idx,X[k])[0,1]:.4f}")
y=X['y']; yc=y-y.mean()
print(f"lag-1 autocorrelation of y in id order = {(yc[1:]*yc[:-1]).sum()/(yc**2).sum():.4f}")
print("mean of y by fifth of id order:", " ".join(f"{y[i*100:(i+1)*100].mean():.3f}" for i in range(5)))
print(f"variance of y (ddof=0) = {y.var():.4f}")
