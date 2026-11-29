import json, numpy as np
L=r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-wing-test/ledger/series/"
B=json.load(open(L+"E000004.json")); C=json.load(open(L+"E000006.json")); O=json.load(open(L+"E000005.json"))
print("series keys:",sorted(B.keys()))
key=[k for k in B if k!="unit_ids"][0]
assert B["unit_ids"]==C["unit_ids"]==O["unit_ids"]
sb,sc,so=(np.array(x[key],float) for x in (B,C,O)); n=len(sb)
print(f"per-unit field '{key}': mean baseline {sb.mean():.4f} final {sc.mean():.4f} ols {so.mean():.4f} (scores = minus squared error)")
for nm,s in (("final E000006",sc),("OLS a,b,c E000005",so)):
    d=s-sb; print(f"== red-team (ii): {nm} vs baseline E000004 ==")
    print(f"mean per-unit improvement {d.mean():.4f} paired se {d.std(ddof=1)/np.sqrt(n):.4f} ratio {d.mean()/(d.std(ddof=1)/np.sqrt(n)):.1f} units improved {int((d>0).sum())}/{n}")
    o=np.argsort(sb); top=o[:n//20]; rest=o[n//20:]
    print(f"top 5% of rows by baseline error ({len(top)} rows): share of total improvement {d[top].sum()/d.sum():.4f}; their share of baseline squared error {sb[top].sum()/sb.sum():.4f}")
    dr=d[rest]; print(f"other 95% ({len(rest)} rows): baseline MSE {-sb[rest].mean():.4f} candidate MSE {-s[rest].mean():.4f} mean improvement {dr.mean():.4f} paired se {dr.std(ddof=1)/np.sqrt(len(rest)):.4f} rows improved {int((dr>0).sum())}/{len(rest)}")
d=sc-so; print(f"final vs OLS a,b,c: mean per-unit improvement {d.mean():.4f} paired se {d.std(ddof=1)/np.sqrt(n):.4f}")
