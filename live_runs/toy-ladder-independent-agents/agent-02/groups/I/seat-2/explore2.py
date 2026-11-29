import json,sys,numpy as np
d=json.load(open(sys.argv[1]))
a,b,c=[np.array([r[k] for r in d]) for k in 'abc'];y=np.array([r['y'] for r in d]);o=np.ones(len(y))
def rss(cols):
    F=np.c_[cols];w=np.linalg.lstsq(F,y,rcond=None)[0];return ((y-F@w)**2).mean(),w.round(3)
base=(o,a,b,a*b)
for nm,ex in [('aa',(a*a,)),('aa,aaa',(a*a,a**3)),('aa,a4',(a*a,a**4)),('aa,aaa,a4',(a*a,a**3,a**4)),('exp a',(np.exp(a),)),('exp a,aa',(np.exp(a),a*a)),('relu a',(np.maximum(a,0),)),('relu,aa',(np.maximum(a,0),a*a)),('a|a|',(a*abs(a),)),('aa,a|a|',(a*a,a*abs(a))),('aa,sin a',(a*a,np.sin(a))),('aa,tanh a',(a*a,np.tanh(a))),('aa,sin2a',(a*a,np.sin(2*a))),('aa,cos a',(a*a,np.cos(a))),('aa,aab',(a*a,a*a*b)),('aa,aaa,sin c',(a*a,a**3,np.sin(c))),('aa,aaa,bb',(a*a,a**3,b*b))]:
    print('%-12s mse %.4f'%(nm,rss(base+ex)[0]),rss(base+ex)[1])
F=np.c_[o,a,b,a*b,a*a];w=np.linalg.lstsq(F,y,rcond=None)[0];r=y-F@w
q=np.quantile(a,np.linspace(0,1,11))
for i in range(10):
    m=(a>=q[i])&(a<=q[i+1]);print('a bin %.2f..%.2f resid mean %.3f se %.3f var %.3f'%(q[i],q[i+1],r[m].mean(),r[m].std()/np.sqrt(m.sum()),r[m].var()))
