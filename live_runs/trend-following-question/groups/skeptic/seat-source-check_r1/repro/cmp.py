import json, datetime, sys
def load(p):
    r=json.load(open(p))['chart']['result'][0]; px={}
    for s,a in zip(r['timestamp'], r['indicators']['adjclose'][0]['adjclose']):
        if a is None: continue
        d=datetime.datetime.fromtimestamp(s, datetime.timezone.utc)+datetime.timedelta(hours=12); px[(d.year,d.month)]=a
    ks=sorted(px); return {b:px[b]/px[a]-1 for a,b in zip(ks[:-1],ks[1:]) if (b[0]-a[0])*12+b[1]-a[1]==1}
for t in ('AQMIX','DBMF'):
    a=load('dl/yh/%s.json'%t); b=load('refetch/%s.json'%t)
    common=[k for k in a if k in b and k<=(2026,10)]
    md=max(abs(a[k]-b[k]) for k in common)
    print("REFETCH %s: months compared %d, max abs difference in monthly return %.6f, return 2022-03 stored %.4f refetched %.4f"%(t,len(common),md,a[(2022,3)],b[(2022,3)]))
