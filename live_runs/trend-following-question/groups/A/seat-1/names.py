import json,glob,os,datetime
for f in sorted(glob.glob('dl/yh/*.json')):
    try:
        r=json.load(open(f))['chart']['result'][0]; m=r['meta']; ts=r['timestamp']
        print(os.path.basename(f)[:-5], '|', m.get('longName'), '|', datetime.date.fromtimestamp(ts[0]), datetime.date.fromtimestamp(ts[-1]), len(ts))
    except Exception as e: print(f,'ERR',str(e)[:80], open(f).read()[:200])
