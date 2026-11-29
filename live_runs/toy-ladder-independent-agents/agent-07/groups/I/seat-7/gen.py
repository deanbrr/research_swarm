import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; one=np.ones_like(a)
FE={"one":"1.0","a":"a","b":"b","c":"c","a2":"a*a","ab":"a*b","b2":"b*b","c2":"c*c","ac":"a*c","bc":"b*c","a3":"a*a*a","tanh":"math.tanh(a)","sin":"math.sin(a)","aabs":"a*abs(a)"}
V={"one":one,"a":a,"b":b,"c":c,"a2":a*a,"ab":a*b,"b2":b*b,"c2":c*c,"ac":a*c,"bc":b*c,"a3":a**3,"tanh":np.tanh(a),"sin":np.sin(a),"aabs":a*abs(a)}
def fit(names):
    F=np.c_[tuple(V[n] for n in names)]; w=np.linalg.lstsq(F,y,rcond=None)[0]; return dict(zip(names,w))
def write(fn,coef):
    expr=" + ".join(f"({v!r})*{FE[k]}" for k,v in coef.items())
    open(fn,"w").write("import math\n\ndef predict(rows):\n    out = []\n    for r in rows:\n        a = float(r['a']); b = float(r['b']); c = float(r['c'])\n        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b)); c = max(-6.0, min(6.0, c))\n        out.append("+expr+")\n    return out\n")
M={"c1_linear":["one","a","b","c"],"c2_quadfull":["one","a","b","c","a2","b2","c2","ab","ac","bc"],"c3_sparse4":["a","b","a2","ab"],
"c4_a3":["a","b","a2","ab","a3"],"c5_tanh":["a","b","a2","ab","tanh"]}
fits={k:fit(v) for k,v in M.items()}
for k,co in fits.items(): write(k+".py",{n:float(v) for n,v in co.items()})
ens={}
for names in (M["c4_a3"],M["c5_tanh"],["a","b","a2","ab","sin"],["a","b","a2","ab","aabs"]):
    for n,v in fit(names).items(): ens[n]=ens.get(n,0)+float(v)/4
write("c6_ens.py",ens); print(ens)
