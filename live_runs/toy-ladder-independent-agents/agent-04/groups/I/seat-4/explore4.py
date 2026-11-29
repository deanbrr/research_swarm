import json, numpy as np
exec(open("explore3.py").read().split("base=[a,b")[0])
p=np.maximum(a,0); m=np.minimum(a,0)
T={"base":[a,b,a*a,a*b],"p2 for a2":[a,b,p*p,a*b],"p2,m2":[a,b,p*p,m*m,a*b],"exp":[a,b,np.exp(a),a*b,o],"exp.5":[a,b,np.exp(.5*a),a*b,o],
"a3":[a,b,a*a,a*b,a**3],"tanh":[a,b,a*a,a*b,np.tanh(a)],"a|a|":[a,b,a*a,a*b,a*abs(a)],"tanh+i":[o,a,b,a*a,a*b,np.tanh(a)],
"sinh":[np.sinh(a),b,a*a,a*b],"a*exp(b)":[a,b,a*a,a*np.exp(b)], "tanh2a":[a,b,a*a,a*b,np.tanh(2*a)],"tanh.5a":[a,b,a*a,a*b,np.tanh(.5*a)],
"a3 & b-int":[a,b,a*a,a*b,a**3,a*a*b], "exp,a2":[a,b,a*a,np.exp(a),a*b,o]}
for n,F in T.items(): print(n,*cv(F,reps=20))
