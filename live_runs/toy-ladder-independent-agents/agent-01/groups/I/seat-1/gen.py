import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; o=np.ones_like(a)
specs={"lin":(["1.0","a","b","c"],np.c_[o,a,b,c]),
"quadfull":(["1.0","a","b","c","a*a","b*b","c*c","a*b","a*c","b*c"],np.c_[o,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]),
"sparse":(["1.0","a","b","a*a","a*b"],np.c_[o,a,b,a*a,a*b]),
"sparse3":(["1.0","a","b","a*a","a*b","a*a*a"],np.c_[o,a,b,a*a,a*b,a**3])}
idx=np.arange(len(y))%5
for n,(t,F) in specs.items():
    w,*_=np.linalg.lstsq(F,y,rcond=None)
    cv=sum(((y[idx==k]-F[idx==k]@np.linalg.lstsq(F[idx!=k],y[idx!=k],rcond=None)[0])**2).sum() for k in range(5))/len(y)
    print(n,"cv",round(cv,4),w.round(4))
    expr=" + ".join("%r*%s"%(float(wi),ti) for wi,ti in zip(w,t))
    open(f"cand_{n}.py","w").write('def predict(rows):\n    out = []\n    for r in rows:\n        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])\n        out.append(%s)\n    return out\n'%expr)
