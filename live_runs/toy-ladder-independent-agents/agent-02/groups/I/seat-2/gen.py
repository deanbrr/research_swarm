import json,sys,numpy as np
d=json.load(open(sys.argv[1]));out=sys.argv[2]
a,b,c=[np.array([r[k] for r in d]) for k in 'abc'];y=np.array([r['y'] for r in d])
T={'1':'1.0','a':'a','b':'b','c':'c','aa':'a*a','bb':'b*b','cc':'c*c','ab':'a*b','ac':'a*c','bc':'b*c','aaa':'a*a*a','bbb':'b*b*b','ccc':'c*c*c','aab':'a*a*b','aac':'a*a*c','abb':'a*b*b','bbc':'b*b*c','acc':'a*c*c','bcc':'b*c*c','abc':'a*b*c'}
quad=['1','a','b','c','aa','bb','cc','ab','ac','bc']
S={'c1':['1','a','b','c'],'c2':['1','a','b','ab'],'c3':['1','a','b','ab','aa'],'c4':quad,'c5':list(T),'c6':['1','a','b','ab','aa','aaa']}
for n,ts in S.items():
    F=np.c_[tuple(eval(T[t])*np.ones(len(y)) for t in ts)]
    w=np.linalg.lstsq(F,y,rcond=None)[0]
    expr=' + '.join('%r*%s'%(float(v),T[t]) for v,t in zip(w,ts))
    open(f'{out}/{n}.py','w').write(f'def predict(rows):\n    out = []\n    for r in rows:\n        a, b, c = r["a"], r["b"], r["c"]\n        out.append({expr})\n    return out\n')
    print(n,dict(zip(ts,w.round(4))))
