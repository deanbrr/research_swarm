import json, numpy as np
R=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R]); a,b,c=X.T; one=np.ones_like(a)
def cv(F,k=10,seed=0):
    rng=np.random.RandomState(seed); idx=rng.permutation(len(y)); e=[]
    for f in np.array_split(idx,k):
        tr=np.setdiff1d(idx,f); w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e.append(((F[f]@w-y[f])**2))
    e=np.concatenate(e); return round(e.mean(),4)
base=[one,a,b,a*a,a*b]
print("sparse", cv(np.stack(base,1)), np.round(np.linalg.lstsq(np.stack(base,1),y,rcond=None)[0],3))
print("a,b,ab", cv(np.stack([one,a,b,a*b],1)))
print("a,b,ab,a2,b2", cv(np.stack(base+[b*b],1)))
print("+c", cv(np.stack(base+[c],1)))
for v,n in [(a,"a"),(b,"b"),(c,"c")]:
    best=[]
    for f in np.arange(0.5,8.01,0.25):
        best.append((cv(np.stack(base+[np.sin(f*v),np.cos(f*v)],1)),f))
    print(n,sorted(best)[:4])
for n,v in [("a3",a**3),("tanh a",np.tanh(a)),("|a|",abs(a)),("relu a",np.maximum(a,0)),("relu b",np.maximum(b,0)),("a>0",(a>0)*1.),("b>0",(b>0)*1.),("c>0",(c>0)*1.),("a2b",a*a*b),("abc",a*b*c),("ac",a*c),("bc",b*c)]:
    print(n,cv(np.stack(base+[v],1)))
F=np.stack(base,1); w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("resid kurt",((r/r.std())**4).mean(),"corr r2 w/ |a|,|b|,|c|",[round(np.corrcoef(r*r,abs(v))[0,1],3) for v in (a,b,c)])
print("max|r|",np.sort(abs(r))[-5:])
