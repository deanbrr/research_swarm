import json, numpy as np
exec(open("explore3.py").read().split("base=[a,b")[0])
p=np.maximum(a,0)
T={"lin":[o,a,b,c],"quad":[a,b,a*a,a*b],"a3":[a,b,a*a,a*b,a**3],"tanh":[a,b,a*a,a*b,np.tanh(a)],"p2":[a,b,p*p,a*b]}
for n,F in T.items(): print(n,cv(F,reps=20)[0],repr(list(np.linalg.lstsq(np.array(F).T,y,rcond=None)[0])))
