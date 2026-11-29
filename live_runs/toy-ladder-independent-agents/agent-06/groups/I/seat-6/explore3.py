import json,sys
import numpy as np
d=json.load(open(sys.argv[1]))
X=np.array([[r['a'],r['b'],r['c']] for r in d]);y=np.array([r['y'] for r in d])
a,b,c=X.T;o=np.ones_like(a)
def cv(F,name,reps=20):
    n=len(y);e=0;rng=np.random.default_rng(0)
    for _ in range(reps):
        idx=rng.permutation(n)%5
        for k in range(5):
            tr=idx!=k;w=np.linalg.lstsq(F[tr],y[tr],rcond=None)[0];e+=((F[~tr]@w-y[~tr])**2).sum()
    w=np.linalg.lstsq(F,y,rcond=None)[0]
    print(name,'cvmse',round(e/n/reps,4),'w',[float(x) for x in w.round(4)]);return w,y-F@w
B=[a,b,a*b]
p=np.maximum(a,0);m=np.maximum(-a,0)
for nm,ex in [('a2',[a*a]),('relu2',[p*p]),('a2+a3',[a*a,a**3]),('a2+sin',[a*a,np.sin(a)]),('exp',[np.exp(a)]),('exp+1',[np.exp(a),o]),('relu2+neg2',[p*p,m*m]),('relu2+1',[p*p,o]),('relu,relu2',[p,p*p]),('a2+sin2a',[a*a,np.sin(2*a)]),('a2,tanh',[a*a,np.tanh(a)]),('a|a|',[a*np.abs(a)]),('a2,a|a|',[a*a,a*np.abs(a)]),('relu2+c',[p*p,c]),('relu2+b2',[p*p,b*b]),('relu2+ab2',[p*p,a*b*b,a*a*b]),('relu2,sinb',[p*p,np.sin(b)]),('p*b',[p*p,p*b]),('exp,sin3a',[np.exp(a),o,np.sin(3*a)])]:
    cv(np.c_[tuple(B+ex)],nm)
