import json, numpy as np
R=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
a,b,c=X.T; one=np.ones_like(a)
def cv(F,reps=20,k=10):
    n=len(y); out=[]
    for s in range(reps):
        idx=np.random.default_rng(s).permutation(n)%k; e=0
        for f in range(k):
            tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
        out.append(e/n)
    return np.mean(out)
S={"mean":[one],"lin_ab":[one,a,b],"sparse4":[a,b,a*a,a*b],"sparse5":[one,a,b,a*a,a*b],"sparse5+c":[one,a,b,c,a*a,a*b],
"quad":[one,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c],"sparse5+a3":[one,a,b,a*a,a*b,a**3],"sparse5+sina":[one,a,b,a*a,a*b,np.sin(a)],
"sparse5+a2b":[one,a,b,a*a,a*b,a*a*b],"sparse5+ab2":[one,a,b,a*a,a*b,a*b*b],"sparse5+|a|":[one,a,b,a*a,a*b,abs(a)],"sp5+b2":[one,a,b,a*a,a*b,b*b]}
for n,F in S.items():
    F=np.array(F).T; w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(f"{n:14s} cv_mse {cv(F):.4f} insample {((F@w-y)**2).mean():.4f} w {w.round(4).tolist()}")
F=np.array(S["sparse5"]).T; w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
# residual by bins of each input
for j,nm in enumerate("abc"):
    q=np.quantile(X[:,j],np.linspace(0,1,9)); g=np.digitize(X[:,j],q[1:-1])
    print(nm,"bin resid means",[round(r[g==i].mean(),2) for i in range(8)],"sd",[round(r[g==i].std(),2) for i in range(8)])
# knn on residuals
from itertools import product
d=((X[:,None,:]-X[None,:,:])**2).sum(-1); np.fill_diagonal(d,1e9)
for k in (5,15,40):
    nn=np.argsort(d,1)[:,:k]; print("knn",k,"loo resid mse",((r-r[nn].mean(1))**2).mean(),"vs",(r**2).mean())
