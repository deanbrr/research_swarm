import json, numpy as np, itertools
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
print("means",X.mean(0),X.std(0),y.mean(),y.var())
print("corr",np.corrcoef(np.c_[X,y].T).round(3))
a,b,c=X.T
def fit(F,names):
    w,*_=np.linalg.lstsq(F,y,rcond=None); r=y-F@w
    # 5-fold CV
    idx=np.arange(len(y))%5; cv=0
    for k in range(5):
        wk,*_=np.linalg.lstsq(F[idx!=k],y[idx!=k],rcond=None); cv+=((y[idx==k]-F[idx==k]@wk)**2).sum()
    print("mse %.4f cv %.4f"%((r**2).mean(),cv/len(y)), dict(zip(names,w.round(3))))
    return r
o=np.ones_like(a)
fit(np.c_[o,a,b,c],["1","a","b","c"])
names=["1","a","b","c","aa","bb","cc","ab","ac","bc"]
F2=np.c_[o,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]
r=fit(F2,names)
names3=names+["aaa","bbb","ccc","aab","aac","abb","bbc","acc","bcc","abc"]
F3=np.c_[F2,a**3,b**3,c**3,a*a*b,a*a*c,a*b*b,b*b*c,a*c*c,b*c*c,a*b*c]
r=fit(F3,names3)
for nm,f in [("sin a",np.sin(a)),("sin b",np.sin(b)),("sin c",np.sin(c)),("|a|",abs(a)),("|b|",abs(b)),("|c|",abs(c)),("exp a",np.exp(a)),("exp b",np.exp(b)),("exp c",np.exp(c))]:
    print(nm, np.corrcoef(f,r)[0,1].round(3))
