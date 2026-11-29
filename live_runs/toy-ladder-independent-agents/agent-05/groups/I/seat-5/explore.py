import json, numpy as np, itertools
R=json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X=np.array([[r["a"],r["b"],r["c"]] for r in R]); y=np.array([r["y"] for r in R])
print(X.mean(0),X.std(0),X.min(0),X.max(0),y.mean(),y.var())
print(np.corrcoef(np.c_[X,y].T).round(3))
def cv(F,k=10):
    n=len(y); idx=np.arange(n)%k; e=0
    for i in range(k):
        tr=idx!=i; w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0]; e+=((F[~tr]@w-y[~tr])**2).sum()
    return e/n
a,b,c=X.T; o=np.ones(len(y))
feats={"1":o,"a":a,"b":b,"c":c,"a2":a*a,"b2":b*b,"c2":c*c,"ab":a*b,"ac":a*c,"bc":b*c,"a3":a**3,"b3":b**3,"c3":c**3,"abc":a*b*c,"sina":np.sin(a),"sinb":np.sin(b),"sinc":np.sin(c),"|a|":abs(a),"|b|":abs(b),"|c|":abs(c)}
def run(names):
    F=np.c_[tuple(feats[n] for n in names)]; w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(names,"cv",round(cv(F),4),dict(zip(names,w.round(3))))
run(["1"]); run(["1","a","b","c"])
run(["1","a","b","c","a2","b2","c2","ab","ac","bc"])
run(list(feats))
# greedy forward
sel=["1"]
for _ in range(8):
    best=min((cv(np.c_[tuple(feats[n] for n in sel+[f])]),f) for f in feats if f not in sel)
    sel.append(best[1]); print(sel,round(best[0],4))
