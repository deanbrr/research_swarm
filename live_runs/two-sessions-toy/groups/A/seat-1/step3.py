import json, numpy as np
D=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
a,b,c,y=(np.array([r[k] for r in D],float) for k in "abcy"); n=len(y)
F={"a":a,"b":b,"c":c,"a*b":a*b,"a*c":a*c,"b*c":b*c,"a^2":a*a,"b^2":b*b,"c^2":c*c,"a^3":a**3,"b^3":b**3,"a^2*b":a*a*b,"a*b^2":a*b*b,"a*b*c":a*b*c,"|a|":abs(a)}
def X(t): return np.column_stack([np.ones(n)]+[F[k] for k in t])
def fit(t,idx): return np.linalg.lstsq(X(t)[idx],y[idx],rcond=None)[0]
perm=np.random.default_rng(0).permutation(n); folds=np.array_split(perm,5)
def cv(t):
    return np.array([((y[f]-X(t)[f]@fit(t,np.setdiff1d(perm,f)))**2).mean() for f in folds])
def show(name,t,ref=None):
    m=cv(t); s=f"{name:28s} 5-fold CV MSE mean {m.mean():.4f} fold sd {m.std(ddof=1):.4f}"
    if ref is not None:
        d=ref-m; s+=f" | gain vs parent {d.mean():.4f} sd of per-fold gain {d.std(ddof=1):.4f} folds improved {int((d>0).sum())}/5"
    print(s); return m
P=["a","b","a*b","a^2"]
print("== parent: 1, a, b, a*b, a^2 (same seed-0 folds as terms.txt) ==")
mp=show("parent a,b,a*b,a^2",P)
print("== third step: add one term ==")
for k in F:
    if k not in P: show("... + "+k,P+[k],mp)
print("== pruning: drop one term ==")
for k in P: show("without "+k,[t for t in P if t!=k],mp)
w=fit(P,perm); r=y-X(P)@w; fv=X(P)@w
print("FINAL terms 1,a,b,a*b,a^2 coefs"," ".join(f"{v:.6f}" for v in w))
Xm=X(P); cov=np.linalg.inv(Xm.T@Xm)*(r@r)/(n-Xm.shape[1]); print("t-stats"," ".join(f"{v:.2f}" for v in w/np.sqrt(np.diag(cov))))
print(f"in-sample MSE {np.mean(r**2):.4f}  var(y) {y.var():.4f}  residual share of var(y) {np.mean(r**2)/y.var():.4f}")
print("== residuals of FINAL: correlations (2 s.e. band +-%.4f) =="%(2/np.sqrt(n)))
for k in F:
    if k not in P: print(f"corr(final resid, {k}) = {np.corrcoef(r,F[k])[0,1]:.4f}")
print(f"corr(final resid, fitted^2) = {np.corrcoef(r,fv**2)[0,1]:.4f}")
print(f"corr(final resid^2, fitted) = {np.corrcoef(r**2,fv)[0,1]:.4f}")
for k in "abc": print(f"corr(final resid^2, {k}^2) = {np.corrcoef(r**2,F[k]**2)[0,1]:.4f}")
print(f"corr(final resid, row index) = {np.corrcoef(r,np.arange(n))[0,1]:.4f}")
z=(r-r.mean())/r.std(); print(f"final resid skew {np.mean(z**3):.3f} excess kurtosis {np.mean(z**4)-3:.3f} max |resid| {abs(r).max():.3f} sd {r.std():.4f}")
for k,v in (("a",a),("b",b),("c",c)):
    o=np.argsort(v); print(f"mean final resid by quintile of {k}:"," ".join(f"{r[q].mean():+.3f}" for q in np.array_split(o,5)), "| resid sd by quintile:"," ".join(f"{r[q].std():.3f}" for q in np.array_split(o,5)))
