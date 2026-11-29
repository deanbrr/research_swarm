import json,sys,itertools
import numpy as np
d=json.load(open(sys.argv[1]))
X=np.array([[r['a'],r['b'],r['c']] for r in d]);y=np.array([r['y'] for r in d])
a,b,c=X.T
print(X.mean(0),X.std(0),X.min(0),X.max(0),y.mean(),y.var())
print(np.corrcoef(np.c_[X,y].T).round(3))
def cv(F,name):
    n=len(y);idx=np.arange(n)%5;e=0
    for k in range(5):
        tr=idx!=k;w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0];e+=((F[~tr]@w-y[~tr])**2).sum()
    w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(name,'cvmse',round(e/n,4),'w',w.round(3))
    return w
o=np.ones_like(a)
cv(np.c_[o,a,b,c],'lin')
cv(np.c_[o,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c],'quad')
F3=[o,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]+[X[:,i]*X[:,j]*X[:,k] for i,j,k in itertools.combinations_with_replacement(range(3),3)]
cv(np.c_[tuple(F3)],'cubic')
cv(np.c_[o,a,b,c,a*b,a*c,b*c,np.sin(a),np.sin(b),np.sin(c),np.abs(a),np.abs(b),np.abs(c),a*a,b*b,c*c],'mix')
