import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; o=np.ones(len(y))
def cv(F,k=10):
    F=np.array(F).T; n=len(y); idx=np.arange(n)%k; e=0
    for f in range(k):
        tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n, np.round(np.linalg.lstsq(F,y,rcond=None)[0],4)
base=[o,a,b,a*a,a*b]
print("sparse5",cv(base))
print("no intercept",cv(base[1:]))
print("a,b,ab",cv([o,a,b,a*b]))
for n,f in [("c",c),("c2",c*c),("|c|",abs(c)),("sin c",np.sin(c)),("sin a",np.sin(a)),("|a|",abs(a)),("|b|",abs(b)),("b2",b*b),("a3",a**3),("sin3c",np.sin(3*c)),("c>0",(c>0)*1.),("a>0",(a>0)*1.),("max(a,0)",np.maximum(a,0)),("exp a",np.exp(a)),("abc",a*b*c),("sin b",np.sin(b)),("cos2c",np.cos(2*c))]:
    print(n,cv(base+[f])[0])
F=np.array(base).T; w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("resid var",r.var(),"kurt",(r**4).mean()/r.var()**2,"skew",(r**3).mean()/r.var()**1.5)
for n,v in [("a",a),("b",b),("c",c)]:
    q=np.quantile(v,np.linspace(0,1,9)); g=np.digitize(v,q[1:-1])
    print(n,"bin mean",np.round([r[g==i].mean() for i in range(8)],2),"bin var",np.round([r[g==i].var() for i in range(8)],2))
print("max |r|",np.sort(abs(r))[-8:])
