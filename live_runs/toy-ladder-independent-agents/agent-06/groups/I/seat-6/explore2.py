import json,sys
import numpy as np
d=json.load(open(sys.argv[1]))
X=np.array([[r['a'],r['b'],r['c']] for r in d]);y=np.array([r['y'] for r in d])
a,b,c=X.T;o=np.ones_like(a)
def cv(F,name):
    n=len(y);idx=np.arange(n)%5;e=0
    for k in range(5):
        tr=idx!=k;w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0];e+=((F[~tr]@w-y[~tr])**2).sum()
    w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(name,'cvmse',round(e/n,4),'w',[float(x) for x in w.round(4)]);return w,y-F@w
w,r=cv(np.c_[a,b,a*b,a*a],'sparse4')
cv(np.c_[o,a,b,a*b,a*a],'sparse5')
cv(np.c_[a,b,a*b,np.abs(a)],'abs')
cv(np.c_[a,b,a*b],'noa2')
cv(np.c_[a,b,a*b,np.maximum(a,0)],'relu')
cv(np.c_[a,b,a*b,np.maximum(a,0)**2],'relu2')
cv(np.c_[a,b,a*b,a*a,np.sin(a)],'sin')
cv(np.c_[a,b,a*b,a*a,a**3],'a3')
print('resid var',r.var(),'kurt',((r/r.std())**4).mean())
for nm,v in [('a',a),('b',b),('c',c)]:
    q=np.quantile(v,np.linspace(0,1,9));g=np.digitize(v,q[1:-1])
    print(nm,'mean',[round(float(r[g==i].mean()),2) for i in range(8)],'sd',[round(float(r[g==i].std()),2) for i in range(8)])
print(sorted(np.abs(r))[-8:])
