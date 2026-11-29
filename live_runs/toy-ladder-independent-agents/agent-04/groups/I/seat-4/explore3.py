import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; o=np.ones(len(y))
def cv(F,k=10,reps=5):
    F=np.array(F).T; n=len(y); tot=0
    for s in range(reps):
        idx=np.random.RandomState(s).permutation(n)%k; e=0
        for f in range(k):
            tr=idx!=f; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
        tot+=e/n
    return round(tot/reps,4), np.round(np.linalg.lstsq(F,y,rcond=None)[0],3)
base=[a,b,a*a,a*b]
print("base",cv(base))
for k in [0.5,1,1.5,2,2.5,3,4,5,6]:
    print("sin",k,cv(base+[np.sin(k*a)])[0],"cos",cv(base+[np.cos(k*a)])[0],"both",cv(base+[np.sin(k*a),np.cos(k*a)])[0])
print("a3",cv(base+[a**3])); print("a3,a4",cv(base+[a**3,a**4])[0]); print("a3..a5",cv(base+[a**3,a**4,a**5])[0])
print("tanh",cv(base+[np.tanh(a)])); print("sin a only (no a)",cv([np.sin(a),b,a*a,a*b]))
print("a*b*b",cv(base+[a*b*b])[0],"a2b",cv(base+[a*a*b])[0],"a|a|",cv(base+[a*abs(a)])[0])
print("sin a + b terms", cv(base+[np.sin(a),np.sin(a)*b])[0])
for k in [2,2.5,3,3.5]:
  print("sin(ka)+c stuff",k,cv(base+[np.sin(k*a),np.sin(k*c)])[0])
# knots
for K in [4,6,8]:
    kn=np.quantile(a,np.linspace(0,1,K+2)[1:-1]); print("spline",K,cv(base+[np.maximum(a-t,0) for t in kn])[0])
