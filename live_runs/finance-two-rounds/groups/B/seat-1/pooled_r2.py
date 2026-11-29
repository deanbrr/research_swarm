"""Round 2 stage 2: pooled selection table of B.1 and B.2 (7 cells) set against the same cells in 355-day dev windows.
Rule fixed in NOTEBOOK.md before this ran: a selection bucket gap between two cells is 'outside the dev range' only if it
differs by 2 or more buckets from EVERY one of the four dev-window bucket gaps of the same pair."""
import json, itertools, numpy as np
STEP = 0.8417732500909205
L = "../../../ledger/series/%s.json"
# cell: (dev eval of this seat, selection bucket index, beats bit, selection eval, source message)
C = {"f03_daily_incumbent": ("E000041", -1, None, "incumbent", "brief"),
     "f03_a025": ("E000033", 1, True, "E000113", "M000099"),
     "f00_a025_null": ("E000122", -1, False, "E000115", "M000100"),
     "f01_daily": ("E000104", -1, False, "E000045", "M000025"),
     "f01_a025": ("E000102", 0, False, "E000119", "M000103"),
     "R2_daily": ("E000103", 0, False, "E000120", "M000104"),
     "R2_a025": ("E000035", 1, True, "E000047", "M000039")}
def ser(e):
    j = json.load(open(L % e)); k = [k for k in j if k != "unit_ids"]
    return np.array(j[k[0]], float)
S = {n: ser(v[0]) for n, v in C.items()}
sh = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
bk = lambda v: int(np.round(v / STEP))
W = [80, 435, 790, 1145]
SL = list(range(0, 1146, 5))
print("bucket step %.10f ; bucket index = round(sharpe / step) ; selection buckets from the coarse scores" % STEP)
print("== cells ==")
for n, (e, sb, bit, se_, src) in C.items():
    v = [sh(S[n][w:w + 355]) for w in W]
    print("cell %s: dev_eval=%s dev_sharpe=%.4f dev_window_buckets=%s selection_bucket=%d beats=%s selection_eval=%s source=%s" % (
        n, e, sh(S[n]), [bk(x) for x in v], sb, bit, se_, src))
print("== pairwise gaps: selection bucket gap against the four dev-window bucket gaps (x minus y) ==")
out = []
for x, y in itertools.combinations(C, 2):
    dg = [bk(sh(S[x][w:w + 355])) - bk(sh(S[y][w:w + 355])) for w in W]
    sg = C[x][1] - C[y][1]
    mind = min(abs(sg - g) for g in dg)
    sl = np.array([bk(sh(S[x][w:w + 355])) - bk(sh(S[y][w:w + 355])) for w in SL])
    raw = np.array([sh(S[x][w:w + 355]) - sh(S[y][w:w + 355]) for w in SL])
    frac = float(np.mean(np.abs(sl - sg) <= 1))
    flag = "OUTSIDE dev range" if mind >= 2 else "not separated from dev"
    has01 = ("f01" in x or "R2" in x) != ("f01" in y or "R2" in y)
    out.append((x, y, sg, dg, mind, frac, flag, has01))
    print("pair %s minus %s: selection_gap=%+d dev_window_gaps=%s min_abs_distance=%d ; sliding(230 windows, step 5): dev gap range [%+d, %+d], raw sharpe diff range [%+.3f, %+.3f], share of windows within 1 bucket of the selection gap=%.3f ; %s ; one side has f01 and the other not: %s" % (
        x, y, sg, dg, mind, sl.min(), sl.max(), raw.min(), raw.max(), frac, flag, has01))
print("== summary ==")
a = [o for o in out if o[7]]; b = [o for o in out if not o[7]]
print("pairs where exactly one side contains f01 (f01 or R2 against f03/f00 books): %d ; OUTSIDE dev range: %d" % (len(a), sum(o[6].startswith("OUT") for o in a)))
print("pairs where both or neither side contains f01 (controls): %d ; OUTSIDE dev range: %d" % (len(b), sum(o[6].startswith("OUT") for o in b)))
for o in out:
    if o[6].startswith("OUT"): print("outside: %s minus %s selection %+d dev %s" % (o[0], o[1], o[2], o[3]))
