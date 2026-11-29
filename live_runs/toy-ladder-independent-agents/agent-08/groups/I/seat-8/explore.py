import json, numpy as np, itertools
R=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
print("X mean",X.mean(0),"sd",X.std(0),"min",X.min(0),"max",X.max(0)); print("y var",y.var(),"mean",y.mean())
print("corr X",np.corrcoef(X.T).round(3))
a,b,c=X.T
def cv(F,k=10):
    n=len(y); idx=np.arange(n)%k; e=0
    for f in range(k):
        tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n
one=np.ones_like(a)
sets={"lin":[one,a,b,c],
"quad":[one,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]}
cub=list(sets["quad"])
for i,j,k in itertools.combinations_with_replacement(range(3),3): cub.append(X[:,i]*X[:,j]*X[:,k])
sets["cubic"]=cub
for n,F in sets.items():
    F=np.array(F).T; w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(n,"cv mse",cv(F),"w",w.round(3))
F=np.array(sets["quad"]).T; w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("resid sd",r.std())
for nm,f in [("sin a",np.sin(a)),("sin b",np.sin(b)),("sin c",np.sin(c)),("|a|",abs(a)),("|b|",abs(b)),("|c|",abs(c)),("abc",a*b*c),("a>0",a>0),("b>0",b>0),("c>0",c>0),("r^2|a|",r*0+abs(a))]:
    print(nm,np.corrcoef(f,r)[0,1].round(3), "with r^2:",np.corrcoef(f,r*r)[0,1].round(3))
