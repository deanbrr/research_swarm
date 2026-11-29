import json, numpy as np, itertools
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
print("mean/std X",X.mean(0),X.std(0),"y",y.mean(),y.var())
print("corr",[np.corrcoef(X[:,i],y)[0,1] for i in range(3)], np.corrcoef(X.T))
def cv(F,k=10):
    n=len(y); idx=np.arange(n)%k; e=0
    for f in range(k):
        tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n
a,b,c=X.T; o=np.ones(len(y))
sets={"lin":[o,a,b,c],"quad":[o,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]}
cub=[o]+[a**i*b**j*c**k for i in range(4) for j in range(4) for k in range(4) if 0<i+j+k<=3]
sets["cubic"]=cub
for n,F in sets.items():
    F=np.array(F).T; w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(n,"cv mse",cv(F),"w",np.round(w,3))
names=["1"]+[f"a{i}b{j}c{k}" for i in range(4) for j in range(4) for k in range(4) if 0<i+j+k<=3]
print(names)
