import json, numpy as np, itertools
R=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
print("n",len(y),"ymean",y.mean(),"yvar",y.var()); print("X mean",X.mean(0),"std",X.std(0),"min",X.min(0),"max",X.max(0))
print("corr",[np.corrcoef(X[:,i],y)[0,1] for i in range(3)])
a,b,c=X.T
def cv(F,k=10):
    rng=np.random.RandomState(0); idx=rng.permutation(len(y)); e=[]
    for f in np.array_split(idx,k):
        tr=np.setdiff1d(idx,f); w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e.append(((F[f]@w-y[f])**2))
    return np.concatenate(e).mean()
one=np.ones_like(a)
sets={"mean":[one],"lin":[one,a,b,c],
"quad":[one,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c],
"cubic":[one,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c,a**3,b**3,c**3,a*a*b,a*a*c,b*b*a,b*b*c,c*c*a,c*c*b,a*b*c]}
for k,v in sets.items():
    F=np.stack(v,1); w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(k,"cvmse",round(cv(F),4),"w",np.round(w,3))
F=np.stack(sets["quad"],1); w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("resid std",r.std())
for n,v in [("a",a),("b",b),("c",c)]:
    o=np.argsort(v); print(n,[round(r[o[i:i+50]].mean(),3) for i in range(0,500,50)])
for n,v in [("sin a",np.sin(a)),("sin b",np.sin(b)),("sin c",np.sin(c)),("|a|",abs(a)),("|b|",abs(b)),("|c|",abs(c)),("exp a",np.exp(a)),("exp b",np.exp(b)),("exp c",np.exp(c))]:
    print(n,round(np.corrcoef(v,r)[0,1],3))
