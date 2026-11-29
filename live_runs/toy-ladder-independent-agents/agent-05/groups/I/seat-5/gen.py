import json, numpy as np
R=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
a,b,c=X.T; o=np.ones(len(y))
specs={
 "c1_linear":("[1.0,a,b,c]",[o,a,b,c]),
 "c2_quad5":("[1.0,a,b,a*b,a*a]",[o,a,b,a*b,a*a]),
 "c3_quad5_tanh":("[1.0,a,b,a*b,a*a,math.tanh(a)]",[o,a,b,a*b,a*a,np.tanh(a)]),
 "c4_quad5_cube":("[1.0,a,b,a*b,a*a,a**3]",[o,a,b,a*b,a*a,a**3]),
 "c5_quad5_sin":("[1.0,a,b,a*b,a*a,math.sin(a)]",[o,a,b,a*b,a*a,np.sin(a)]),
}
for n,(expr,F) in specs.items():
    w=np.linalg.lstsq(np.c_[tuple(F)],y,rcond=None)[0]
    open(n+".py","w").write(f'''import math
W = {[float(v) for v in w]!r}
def predict(rows):
    out = []
    for r in rows:
        a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b))
        f = {expr}
        out.append(sum(wi * fi for wi, fi in zip(W, f)))
    return out
''')
