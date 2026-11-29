import json, numpy as np
R=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
a,b,c=X.T; o=np.ones(len(y))
def cv(F,k=10,lam=0):
    n=len(y); e=0
    for rep in range(5):
        idx=np.random.RandomState(rep).permutation(n)%k
        for i in range(k):
            tr=idx!=i; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n/5
base=[o,a,b,a*b,a*a]
F=np.c_[tuple(base)]; w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("base cv",cv(F),w.round(4),"resid var",r.var())
for nm,v in [("a",a),("b",b),("c",c)]:
    q=np.quantile(v,np.linspace(0,1,9)); print(nm,[round(r[(v>=q[i])&(v<=q[i+1])].mean(),2) for i in range(8)],[round(r[(v>=q[i])&(v<=q[i+1])].std(),2) for i in range(8)])
ex={"sina":np.sin(a),"a3":a**3,"tanh a":np.tanh(a),"max(a,0)":np.maximum(a,0),"a2b":a*a*b,"ab2":a*b*b,"sin2a":np.sin(2*a),"cosa":np.cos(a),"exp a":np.exp(a),"a>0":(a>0)*1.,"sinc":np.sin(c),"cos c":np.cos(c),"sin 2c":np.sin(2*c),"sin3c":np.sin(3*c),"cos2c":np.cos(2*c),"sinb":np.sin(b),"b>0":(b>0)*1.,"c>0":(c>0)*1.,"ac":a*c,"|c|":abs(c)}
for k,v in ex.items(): print(k, round(cv(np.c_[F,v]),4))
print("no a2, expa", cv(np.c_[o,a,b,a*b,np.exp(a)]), "abs", cv(np.c_[o,a,b,a*b,abs(a)]),"relu",cv(np.c_[o,a,b,a*b,np.maximum(a,0)]), cv(np.c_[o,a,b,a*b,np.maximum(a,0),a*a]))
