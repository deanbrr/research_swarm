import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; o=np.ones_like(a)
F=np.c_[o,a,b,a*a,a*b]
rng=np.random.default_rng(0)
def cv(F,reps=20):
    t=0
    for s in range(reps):
        idx=rng.permutation(len(y))%5
        t+=sum(((y[idx==k]-F[idx==k]@np.linalg.lstsq(F[idx!=k],y[idx!=k],rcond=None)[0])**2).sum() for k in range(5))/len(y)
    return t/reps
print("base",round(cv(F),4))
for k in [0.5,1,1.5,2,2.5,3,4,5]:
    print("sin",k,round(cv(np.c_[F,np.sin(k*a)]),4),"cos",round(cv(np.c_[F,np.cos(k*a)]),4),"sinb",round(cv(np.c_[F,np.sin(k*b)]),4),"sinc",round(cv(np.c_[F,np.sin(k*c)]),4),"cosc",round(cv(np.c_[F,np.cos(k*c)]),4))
for nm,f in [("a3",a**3),("tanh",np.tanh(a)),("tanh2a",np.tanh(2*a)),("sign",np.sign(a)),("a3+a5",np.c_[a**3,a**5]),("a>0",(a>0)*1.0),("c>0",(c>0)*1.0),("b>0",(b>0)*1.0),("a*(c>0)",a*(c>0)),("|c|",abs(c))]:
    G=np.c_[F,f]; print(nm,round(cv(G),4),np.linalg.lstsq(G,y,rcond=None)[0].round(3))
