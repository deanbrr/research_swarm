import json, numpy as np, itertools
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
print("means",X.mean(0),X.std(0),y.mean(),y.var())
print("corr",np.corrcoef(np.c_[X,y].T).round(3))
a,b,c=X.T
def cv(F,k=10,lam=1e-8):
    n=len(y); idx=np.arange(n)%k; e=0
    for f in range(k):
        tr=idx!=f; w=np.linalg.solve(F[tr].T@F[tr]+lam*np.eye(F.shape[1]),F[tr].T@y[tr]); e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n
one=np.ones_like(a)
sets={"lin":[one,a,b,c],
"quad":[one,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]}
cub=[one]+[a**i*b**j*c**k for i in range(4) for j in range(4) for k in range(4) if 0<i+j+k<=3]
sets["cubic"]=cub
for k,v in sets.items():
    F=np.c_[tuple(v)]; w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(k,"cv mse",cv(F),"train",((F@w-y)**2).mean()); print(w.round(3))
