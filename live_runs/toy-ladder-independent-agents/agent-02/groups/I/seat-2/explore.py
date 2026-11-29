import json,sys,numpy as np,itertools
d=json.load(open(sys.argv[1]))
X=np.array([[r['a'],r['b'],r['c']] for r in d]);y=np.array([r['y'] for r in d])
print(X.mean(0),X.std(0),X.min(0),X.max(0),y.mean(),y.var())
print(np.corrcoef(np.c_[X,y].T).round(3))
def fit(F,names):
    w,_,_,_=np.linalg.lstsq(F,y,rcond=None);r=y-F@w
    print('resvar %.4f'%r.var(),dict(zip(names,w.round(3))));return r
a,b,c=X.T;o=np.ones(len(y))
r=fit(np.c_[o,a,b,c],['1','a','b','c'])
names=['1','a','b','c','aa','bb','cc','ab','ac','bc']
F2=np.c_[o,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c]
r2=fit(F2,names)
cub=[('aaa',a**3),('bbb',b**3),('ccc',c**3),('aab',a*a*b),('aac',a*a*c),('abb',a*b*b),('bbc',b*b*c),('acc',a*c*c),('bcc',b*c*c),('abc',a*b*c)]
r3=fit(np.c_[F2]+0 if False else np.c_[F2,np.array([v for _,v in cub]).T],names+[n for n,_ in cub])
for nm,f in [('sin a',np.sin(a)),('sin b',np.sin(b)),('sin c',np.sin(c)),('|a|',abs(a)),('|b|',abs(b)),('|c|',abs(c)),('exp a',np.exp(a)),('exp b',np.exp(b)),('exp c',np.exp(c)),('a>0',a>0),('b>0',b>0),('c>0',c>0)]:
    print(nm,'corr r2 %.3f r3 %.3f'%(np.corrcoef(f,r2)[0,1],np.corrcoef(f,r3)[0,1]))
