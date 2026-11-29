import json, numpy as np
D=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
a,b,c,y=(np.array([r[k] for r in D],float) for k in "abcy"); n=len(y)
F={"a":a,"b":b,"c":c,"a*b":a*b,"a*c":a*c,"b*c":b*c,"a^2":a*a,"b^2":b*b,"c^2":c*c}
def X(t): return np.column_stack([np.ones(n)]+[F[k] for k in t])
def fit(t,idx): return np.linalg.lstsq(X(t)[idx],y[idx],rcond=None)[0]
rng=np.random.default_rng(0); perm=rng.permutation(n); folds=np.array_split(perm,5)
def cv(t):
    out=[]
    for f in folds:
        tr=np.setdiff1d(perm,f); w=fit(t,tr) if t else np.array([y[tr].mean()])
        out.append(((y[f]-X(t)[f]@w)**2).mean())
    return np.array(out)
def show(name,t,ref=None):
    m=cv(t); s=f"{name:28s} 5-fold CV MSE mean {m.mean():.4f} fold sd {m.std(ddof=1):.4f}"
    if ref is not None:
        d=ref-m; s+=f" | gain vs parent {d.mean():.4f} sd of per-fold gain {d.std(ddof=1):.4f} folds improved {int((d>0).sum())}/5"
    print(s); return m
print("== 5-fold CV (seed 0 permutation), training rows only ==")
m0=show("mean only",[]); 
for k in "abc": show("y ~ "+k,[k],m0)
base=["a","b","c"]; mb=show("OLS a,b,c",base,m0)
w=fit(base,perm); res=y-X(base)@w; fitv=X(base)@w
print("OLS a,b,c full-sample coefs (1,a,b,c):"," ".join(f"{v:.6f}" for v in w), f"in-sample MSE {np.mean(res**2):.4f}")
print("== residuals of OLS a,b,c: correlation with candidate terms (2 s.e. band +-%.4f) =="%(2/np.sqrt(n)))
for k in ["a*b","a*c","b*c","a^2","b^2","c^2"]: print(f"corr(resid, {k}) = {np.corrcoef(res,F[k])[0,1]:.4f}")
print(f"corr(resid, fitted^2) = {np.corrcoef(res,fitv**2)[0,1]:.4f}")
print(f"corr(resid^2, fitted) = {np.corrcoef(res**2,fitv)[0,1]:.4f}")
for k in "abc": print(f"corr(resid^2, {k}^2) = {np.corrcoef(res**2,F[k]**2)[0,1]:.4f}   corr(resid, {k}^3) = {np.corrcoef(res,F[k]**3)[0,1]:.4f}")
print("== add one term to OLS a,b,c ==")
R={}
for k in ["a*b","a*c","b*c","a^2","b^2","c^2"]: R[k]=show("a,b,c + "+k,base+[k],mb)
best=min(R,key=lambda k:R[k].mean()); print("best single addition:",best)
print("== second step: add one more term to a,b,c + %s =="%best)
p=base+[best]
for k in ["a*b","a*c","b*c","a^2","b^2","c^2"]:
    if k!=best: show("... + "+k,p+[k],R[best])
print("== pruning: drop one term from a,b,c + %s =="%best)
for k in p:
    q=[t for t in p if t!=k]; show("without "+k,q,R[best])
small=[t for t in p if t!="c"] if True else p
for name,t in [("FULL a,b,c,"+best,p),("SMALL without c",[t for t in p if t!='c'])]:
    w=fit(t,perm); r=y-X(t)@w
    print(name,"terms",["1"]+t,"coefs"," ".join(f"{v:.6f}" for v in w),f"in-sample MSE {np.mean(r**2):.4f} resid var share of var(y) {np.mean(r**2)/y.var():.4f}")
    Xm=X(t); cov=np.linalg.inv(Xm.T@Xm)*r.var()*n/(n-Xm.shape[1]); print("   t-stats"," ".join(f"{v:.2f}" for v in w/np.sqrt(np.diag(cov))))
    for k in F:
        if k not in t: print(f"   corr(final resid, {k}) = {np.corrcoef(r,F[k])[0,1]:.4f}")
    print(f"   corr(final resid, fitted) = {np.corrcoef(r,Xm@w)[0,1]:.4f}  corr(final resid^2, fitted) = {np.corrcoef(r**2,Xm@w)[0,1]:.4f} corr(final resid, a*b*c) = {np.corrcoef(r,a*b*c)[0,1]:.4f}")
