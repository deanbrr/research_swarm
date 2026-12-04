"""Local estimates of the eleven usable claims on the 570 resolved public deals (offline analysis, all years)."""
import numpy as np
from lib import load, claim_cues, CLAIMS, CLAIM_NAMES, fit_logit, cluster_cov

d = load()
known = ~np.isnan(d["loss"])
y = d["loss"][known]
yr = d["year"][known]
f = claim_cues(d)
F = {k: v[known] for k, v in f.items()}
n = len(y)
print("resolved deals", n, "loss rate %.4f" % y.mean())

print("\ncue sd on the note's scale, share nonzero")
for k in CLAIM_NAMES:
    print(f"  {k:6s} sd={F[k].std():.3f} mean={F[k].mean():+.3f} min={F[k].min():+.2f} max={F[k].max():+.2f}")

print("\ncorrelation matrix of claim cues")
M = np.column_stack([F[k] for k in CLAIM_NAMES])
C = np.corrcoef(M.T)
print("        " + " ".join(f"{k:>6s}" for k in CLAIM_NAMES))
for i, k in enumerate(CLAIM_NAMES):
    print(f"  {k:6s}" + " ".join(f"{C[i, j]:+6.2f}" for j in range(len(CLAIM_NAMES))))

# univariable (N01+N09 jointly since they share a variable; N03+N04 jointly)
print("\nUNIVARIABLE local ln OR (year-clustered se) vs claim centre")
uni = {}
groups = {"resp": ["resp", "noreq"], "noreq": ["resp", "noreq"], "quart": ["quart", "first"], "first": ["quart", "first"]}
for k in CLAIM_NAMES:
    cols = groups.get(k, [k])
    X = np.column_stack([np.ones(n)] + [F[c] for c in cols])
    b, H = fit_logit(X, y)
    V, Hi = cluster_cov(X, y, b, H, yr)
    j = 1 + cols.index(k)
    uni[k] = (b[j], np.sqrt(V[j, j]), np.sqrt(Hi[j, j]))
    note, c, ns = CLAIMS[k]
    print(f"  {k:6s} {note} local={b[j]:+.3f} se_cl={np.sqrt(V[j, j]):.3f} se_model={np.sqrt(Hi[j, j]):.3f} claim={c:+.3f} n_note={ns}")

print("\nMULTIVARIABLE (11 claim cues + intercept), unpenalised")
X = np.column_stack([np.ones(n)] + [F[k] for k in CLAIM_NAMES])
b, H = fit_logit(X, y)
V, Hi = cluster_cov(X, y, b, H, yr)
multi = {}
for j, k in enumerate(CLAIM_NAMES, start=1):
    note, c, ns = CLAIMS[k]
    multi[k] = (b[j], np.sqrt(V[j, j]), np.sqrt(Hi[j, j]))
    z = (b[j] - c) / np.sqrt(V[j, j])
    print(f"  {k:6s} {note} local={b[j]:+.3f} se_cl={np.sqrt(V[j, j]):.3f} se_model={np.sqrt(Hi[j, j]):.3f} claim={c:+.3f} (local-claim)/se={z:+.2f} local/se={b[j]/np.sqrt(V[j, j]):+.2f}")
print("  intercept %.3f" % b[0])

print("\nMULTIVARIABLE with year fixed effects (within-year estimates)")
yd = np.column_stack([(yr == t).astype(float) for t in np.unique(yr)])
X2 = np.column_stack([yd] + [F[k] for k in CLAIM_NAMES])
b2, H2 = fit_logit(X2, y)
Hi2 = np.linalg.inv(H2)
for j, k in enumerate(CLAIM_NAMES, start=yd.shape[1]):
    note, c, ns = CLAIMS[k]
    print(f"  {k:6s} {note} local={b2[j]:+.3f} se_model={np.sqrt(Hi2[j, j]):.3f} claim={c:+.3f}")

# The check of field-notes method 1: pooled 2 tau^2 from spread of (local - centre) beyond se^2 + s^2.
print("\nPOOLED 2tau^2 CHECK (multivariable local, year-clustered se; s^2 = 1/(n_note * i), i = 0.21 * resid var of cue)")
tot = 0.0
rows = []
for j, k in enumerate(CLAIM_NAMES, start=1):
    note, c, ns = CLAIMS[k]
    # residual variance of cue given the other cues
    others = [m for m in CLAIM_NAMES if m != k]
    Z = np.column_stack([np.ones(n)] + [F[m] for m in others])
    res = F[k] - Z @ np.linalg.lstsq(Z, F[k], rcond=None)[0]
    rv = res.var()
    i_unit = 0.21 * rv
    s2 = 1.0 / (ns * i_unit)
    loc, se, _ = multi[k]
    d2 = (loc - c) ** 2
    excess = d2 - se ** 2 - s2
    rows.append((k, note, loc - c, se, np.sqrt(s2), excess, rv))
    print(f"  {k:6s} {note} diff={loc - c:+.3f} se={se:.3f} s={np.sqrt(s2):.3f} resid_var={rv:.3f} diff^2-se^2-s^2={excess:+.4f}  -> tau_single={np.sqrt(max(excess, 0) / 2):.3f}")
ex = np.array([r[5] for r in rows])
print("  mean excess (all 11) = %.4f -> pooled tau = %.3f" % (ex.mean(), np.sqrt(max(ex.mean(), 0) / 2)))
keep = [r[5] for r in rows if r[0] in ("resp", "quart", "price", "dfr")]
print("  mean excess (keep group N01,N03,N07,N11) = %.4f -> tau = %.3f" % (np.mean(keep), np.sqrt(max(np.mean(keep), 0) / 2)))
med = [r[5] for r in rows if r[0] in ("noreq", "days", "lev")]
print("  mean excess (medium N09,N10,N05) = %.4f -> tau = %.3f" % (np.mean(med), np.sqrt(max(np.mean(med), 0) / 2)))
lar = [r[5] for r in rows if r[0] in ("first", "roll")]
print("  mean excess (large N04,N08) = %.4f -> tau = %.3f" % (np.mean(lar), np.sqrt(max(np.mean(lar), 0) / 2)))
sm = [r[5] for r in rows if r[0] in ("synd", "gp")]
print("  mean excess (tiny-sample N02,N12) = %.4f -> tau = %.3f" % (np.mean(sm), np.sqrt(max(np.mean(sm), 0) / 2)))
