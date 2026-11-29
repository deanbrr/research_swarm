import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; one=np.ones_like(a)
def cv(F,k=10):
    n=len(y); e=0
    for s in range(20):
        idx=np.random.RandomState(s).permutation(n)%k
        for f in range(k):
            tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n/20
base=[a,b,a*a,a*b]
S={"base":[],"a3":[a**3],"sin a":[np.sin(a)],"sin 2a":[np.sin(2*a)],"sin 3a":[np.sin(3*a)],"tanh a":[np.tanh(a)],"a|a|":[a*abs(a)],"a3+a4":[a**3,a**4],"a3+a5":[a**3,a**5],
"sin2a+cos2a":[np.sin(2*a),np.cos(2*a)],"a3+sin2a":[a**3,np.sin(2*a)],"exp a":[np.exp(a)],"a3 + a2b":[a**3,a*a*b],"a3+c":[a**3,c],"a3+b2":[a**3,b*b],"a3+one":[a**3,one]}
for k,v in S.items():
    F=np.c_[tuple(base+v)]; w=np.linalg.lstsq(F,y,rcond=None)[0]; print(f"{k:14s} cv {cv(F):.4f} train {((F@w-y)**2).mean():.4f}", w.round(4))
for om in [0.5,1,1.5,2,2.5,3,4]:
    F=np.c_[tuple(base+[np.sin(om*a)])]; print(om, round(cv(F),4))
