import json, numpy as np
R=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R]); a,b,c=X.T; one=np.ones_like(a)
def cv(F,k=10):
    out=[]
    for seed in range(5):
        rng=np.random.RandomState(seed); idx=rng.permutation(len(y)); e=[]
        for f in np.array_split(idx,k):
            tr=np.setdiff1d(idx,f); w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e.append(((F[f]@w-y[f])**2))
        out.append(np.concatenate(e).mean())
    return round(np.mean(out),4)
base=[one,a,b,a*a,a*b]
def rep(n,cols):
    F=np.stack(cols,1); w=np.linalg.lstsq(F,y,rcond=None)[0]; print(n,cv(F),"insample",round(((y-F@w)**2).mean(),4),np.round(w,4).tolist())
rep("base",base)
for k in [0.5,1,1.5,2,3,5]: rep("tanh%g"%k,base+[np.tanh(k*a)])
for k in [0.75,1,1.25,1.5,2]: rep("sin%g"%k,base+[np.sin(k*a)])
rep("sin1 no a2",[one,a,b,a*b,np.sin(a)])
rep("a3",base+[a**3])
rep("tanh+b terms",base+[np.tanh(a),np.tanh(b)])
rep("tanh a, a*tanh... ",base+[np.tanh(a),b*np.tanh(a)])
rep("sin a + cos a",base+[np.sin(a),np.cos(a)])
