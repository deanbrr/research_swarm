import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; o=np.ones_like(a)
F=np.c_[o,a,b,a*a,a*b]; w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w
print("resid var",r.var(),"kurt",((r/r.std())**4).mean(),"max|r|",abs(r).max())
for nm,v in [("a",a),("b",b),("c",c)]:
    q=np.quantile(v,np.linspace(0,1,11)); 
    print(nm,[ (round(r[(v>=q[i])&(v<=q[i+1])].mean(),2), round(r[(v>=q[i])&(v<=q[i+1])].std(),2)) for i in range(10)])
idx=np.arange(len(y))%5
def cv(F): return sum(((y[idx==k]-F[idx==k]@np.linalg.lstsq(F[idx!=k],y[idx!=k],rcond=None)[0])**2).sum() for k in range(5))/len(y)
for nm,f in [("a3",a**3),("sin a",np.sin(a)),("tanh a",np.tanh(a)),("a|a|",a*abs(a)),("sin2a",np.sin(2*a)),("relu a",np.maximum(a,0)),("exp a",np.exp(a)),("c2",c*c),("abc",a*b*c),("sin c",np.sin(c)),("cos c",np.cos(c)),("sin3c",np.sin(3*c)),("b3",b**3),("ab2",a*b*b),("a2b",a*a*b)]:
    print(nm, round(cv(np.c_[F,f]),4))
