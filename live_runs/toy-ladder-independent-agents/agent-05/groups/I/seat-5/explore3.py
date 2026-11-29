import json, numpy as np
R=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
a,b,c=X.T; o=np.ones(len(y))
def fit(F,names):
    w=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@w; s2=r@r/(len(y)-F.shape[1])
    se=np.sqrt(np.diag(np.linalg.inv(F.T@F))*s2)
    print(" ".join(f"{n}={v:.4f}(t={v/s:.1f})" for n,v,s in zip(names,w,se)),"s2=%.4f"%s2)
    return w
fit(np.c_[o,a,b,a*b,a*a],["1","a","b","ab","a2"])
fit(np.c_[o,a,b,a*b,a*a,np.tanh(a)],["1","a","b","ab","a2","tanh"])
fit(np.c_[o,a,b,a*b,a*a,np.sin(a)],["1","a","b","ab","a2","sin"])
fit(np.c_[o,a,b,a*b,a*a,a**3],["1","a","b","ab","a2","a3"])
fit(np.c_[o,a,b,a*b,a*a,np.sin(2*a)],["1","a","b","ab","a2","sin2a"])
fit(np.c_[o,a,b,a*b,a*a,np.sin(3*a)],["1","a","b","ab","a2","sin3a"])
fit(np.c_[o,a,b,a*b,a*a,np.sin(a),np.sin(2*a),np.sin(3*a),np.cos(2*a),np.cos(3*a)],["1","a","b","ab","a2","s1","s2","s3","c2","c3"])
