import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; one=np.ones_like(a)
def cv(F,k=10):
    n=len(y); e=0
    for s in range(5):
        idx=np.random.RandomState(s).permutation(n)%k
        for f in range(k):
            tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n/5
S={"a,b,a2,ab":[one,a,b,a*a,a*b],"a,b,ab":[one,a,b,a*b],"a,b,a2,ab noint":[a,b,a*a,a*b],
"+c":[one,a,b,c,a*a,a*b],"+sin c":[one,a,b,a*a,a*b,np.sin(c),np.cos(c)],"+|c|":[one,a,b,a*a,a*b,abs(c)],
"+a3":[one,a,b,a*a,a*b,a**3],"+b2,b3":[one,a,b,a*a,a*b,b*b,b**3],"+a2b,ab2":[one,a,b,a*a,a*b,a*a*b,a*b*b],
"+abc":[one,a,b,a*a,a*b,a*b*c],"+sin a, sin b":[one,a,b,a*a,a*b,np.sin(a),np.sin(b)],"+|a|,|b|":[one,a,b,a*a,a*b,abs(a),abs(b)]}
for k,v in S.items():
    F=np.c_[tuple(v)]; w=np.linalg.lstsq(F,y,rcond=None)[0]; print(f"{k:20s} cv {cv(F):.4f} train {((F@w-y)**2).mean():.4f}", w.round(4))
F=np.c_[one,a,b,a*a,a*b]; w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("resid sd",r.std(),"kurt",((r/r.std())**4).mean(),"skew",((r/r.std())**3).mean())
for n,v in [("a",a),("b",b),("c",c)]:
    o=np.argsort(v); q=np.array_split(o,8)
    print(n,"bin mean",[round(r[i].mean(),2) for i in q],"bin sd",[round(r[i].std(),2) for i in q])
print("corr r2 with",[round(np.corrcoef(r*r,v)[0,1],3) for v in (a,b,c,a*a,b*b,c*c)])
print("top |r|",np.sort(abs(r))[-8:].round(2))
