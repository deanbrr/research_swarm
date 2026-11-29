import json, numpy as np
D=json.load(open("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in D]); y=np.array([r["y"] for r in D])
a,b,c=X.T; o=np.ones_like(a)
t=["1.0","a","b","a*a","a*b","math.tanh(a)"]
w=np.linalg.lstsq(np.c_[o,a,b,a*a,a*b,np.tanh(a)],y,rcond=None)[0]
expr=" + ".join("%r*%s"%(float(wi),ti) for wi,ti in zip(w,t))
open("cand_tanh.py","w").write('import math\n\n\ndef predict(rows):\n    out = []\n    for r in rows:\n        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])\n        out.append(%s)\n    return out\n'%expr)
