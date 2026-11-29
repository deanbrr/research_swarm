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
base=[a,b,a*a,a*b]
for v,nm in ((a,"a"),(b,"b"),(c,"c")):
    for k in (0.5,1,1.5,2,2.5,3,4,5,6):
        F=np.array(base+[np.sin(k*v)]).T; G=np.array(base+[np.cos(k*v)]).T; H=np.array(base+[np.sin(k*v),np.cos(k*v)]).T
        print(nm,k,"sin %.4f cos %.4f both %.4f"%(cv(F),cv(G),cv(H)))
for nm,f in [("tanh a",np.tanh(a)),("tanh 2a",np.tanh(2*a)),("sign a",np.sign(a)),("a3",a**3),("relu a",np.maximum(a,0)),("exp a",np.exp(a)),("exp -a2",np.exp(-a*a)),("a*exp(-a2)",a*np.exp(-a*a)),("a*exp(-a2/2)",a*np.exp(-a*a/2))]:
    F=np.array(base+[f]).T; w=np.linalg.lstsq(F,y,rcond=None)[0]; print(nm,"%.4f"%cv(F),w.round(3).tolist())
