import io, contextlib, numpy as np, combine as c
ts=c.load_tsmom(); mkt,rf=c.load_french(); b10=c.load_bond10()
funds=['AQMIX','ASFYX','PQTIX','ABYIX','AHLIX','EVOIX','GMSSX','RYMFX','WTMF','FMF','DBMF','KMLM','CTA','MFTNX','EBSIX','TFPN','LFMIX']
fr={f:{k:v for k,v in c.load_yahoo(f)[0].items() if k<=(2026,10)} for f in funds}
allk=sorted(set(k for r in fr.values() for k in r)); basket={}
for k in allk:
    v=[fr[f][k] for f in funds if k in fr[f]]
    if len(v)>=3: basket[k]=float(np.mean(v))
keys=[k for k in sorted(basket) if k in mkt and k in b10]
S=np.array([mkt[k] for k in keys]);B=np.array([b10[k] for k in keys]);RF=np.array([rf[k] for k in keys]);T=np.array([basket[k] for k in keys])
print("n",len(keys),keys[0],keys[-1])
for seed in (7,1,2,3,11,2026):
    for block in (12,):
        p,pos,dd=c.bootstrap_dsharpe(S,B,T,RF,.6,.2,seed=seed,block=block)
        print("SEED %d block %d: p5=%+.3f median=%+.3f p95=%+.3f share_positive=%.3f share_smaller_maxdd=%.3f"%(seed,block,p[0],p[1],p[2],pos,dd))
for block in (6,24):
    p,pos,dd=c.bootstrap_dsharpe(S,B,T,RF,.6,.2,seed=7,block=block)
    print("SEED 7 block %d: p5=%+.3f median=%+.3f p95=%+.3f share_positive=%.3f share_smaller_maxdd=%.3f"%(block,p[0],p[1],p[2],pos,dd))
