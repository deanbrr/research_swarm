import json, numpy as np
D=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
a,b,c,y=(np.array([r[k] for r in D],float) for k in "abcy"); n=len(y)
F={"a":a,"b":b,"c":c,"a*b":a*b,"a^2":a*a}
def X(t): return np.column_stack([np.ones(n)]+[F[k] for k in t])
L=[("mean",[]),("a",["a"]),("a,b",["a","b"]),("a,b,a*b",["a","b","a*b"]),("a,b,a*b,a^2",["a","b","a*b","a^2"]),("a,b,c,a*b,a^2",["a","b","c","a*b","a^2"])]
S=20; H=np.zeros((S,len(L))); I=np.zeros((S,len(L)))
for s in range(S):
    p=np.random.default_rng(1000+s).permutation(n); tr,te=p[:250],p[250:]
    for j,(nm,t) in enumerate(L):
        w=np.linalg.lstsq(X(t)[tr],y[tr],rcond=None)[0]
        H[s,j]=((y[te]-X(t)[te]@w)**2).mean(); I[s,j]=((y[tr]-X(t)[tr]@w)**2).mean()
print("== red-team (i): refit on a random half (250 rows), score the other half; 20 seeds (1000..1019) ==")
for j,(nm,t) in enumerate(L):
    print(f"{nm:16s} held-out MSE mean {H[:,j].mean():.4f} seed sd {H[:,j].std(ddof=1):.4f} | fit-half MSE mean {I[:,j].mean():.4f}")
print("== gain over the mean predictor ==")
for j,(nm,t) in enumerate(L[1:],1):
    g=H[:,0]-H[:,j]; gi=I[:,0]-I[:,j]
    print(f"{nm:16s} held-out gain mean {g.mean():.4f} seed sd {g.std(ddof=1):.4f} min {g.min():.4f} | fit-half gain mean {gi.mean():.4f} | held-out/fit-half ratio {g.mean()/gi.mean():.3f}")
print("== incremental held-out gain of each added term (previous rung minus this rung) ==")
for j in range(1,len(L)):
    g=H[:,j-1]-H[:,j]
    print(f"add -> {L[j][0]:16s} gain mean {g.mean():.4f} seed sd {g.std(ddof=1):.4f} min {g.min():.4f} seeds positive {int((g>0).sum())}/20")
