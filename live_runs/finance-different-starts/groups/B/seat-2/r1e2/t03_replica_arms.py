"""Seat B.2, stage r1e2, step Y3: PRIVATE REPLICA of the arms on the full carrier, with the state checks of the brief.

NOT scores, NOT evidence of a score.  Run AFTER the pre-registration in NOTEBOOK.md (10:39:31) and Q4 (10:40:32).
Checks for the leap arm (fullD_band.py):
  1. the weights it returns are already what the evaluator will hold (mean removed, gross <= 1);
  2. its module state _slow_book equals the evaluator's book on every day that is not a burst day;
  3. the turnover implied by the returned weights (to be compared with the evaluator's turnover metric);
  4. cold start: first call at day 1000 with the whole history and an empty book;
  5. active_fraction and the days below gross 0.5, at G_ORD 1 and 0.7.
Output: r1e2/t03_replica_arms.txt
"""
import sys
import time

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
C = SEAT + "/r1e2/cands/"
burst = X[:, :, 5].std(1) > 3.0
out = [rp.HEADER, "== t03 arms on the FULL carrier (replica) =="]
res = {}
for nm, f, kw, st in (
        ("A   EMA 2.5, gross 1", "fullA_ema.py", {}, None),
        ("D   band on EMA 1, gross 1", "fullD_band.py", {}, "_slow_book"),
        ("AsD EMA 2.5 at D's size, g 1", "fullA_sizedD.py", {}, None),
        ("A07 EMA 2.5, ordinary 0.7", "fullA_ema.py", {"G_ORD": 0.7}, None),
        ("D07 band on EMA 1, ordinary 0.7", "fullD_band.py", {"G_ORD": 0.7}, "_slow_book"),
        ("AsD07 EMA 2.5 at D07's size", "fullA_sizedD.py", {"G_ORD": 0.7}, None)):
    t0 = time.time()
    r = rp.run(rp.load_candidate(C + f, **kw), X, R, state_name=st)
    r["secs"] = time.time() - t0
    res[nm] = r
    out.append(rp.line(nm[:34], rp.summary(r)))
out.append("")
for nm in ("D   band on EMA 1, gross 1", "D07 band on EMA 1, ordinary 0.7"):
    r = res[nm]
    W, S = r["W"], r["state"]
    gap_ord = float(np.abs(S[~burst] - W[~burst]).max())
    gap_burst = float(np.abs(S[burst] - W[burst]).sum(1).mean())
    expo = r["expo"]
    out.append("%s: state check: max |_slow_book - evaluator book| on the %d non-burst days = %.2e ; mean L1 gap on the %d burst days = %.3f (the burst book is held that day)" % (
        nm.split()[0], (~burst).sum(), gap_ord, burst.sum(), gap_burst))
    out.append("%s: turnover implied by the returned weights = %.12f ; gross: ordinary days mean %.4f min %.4f p01 %.4f max %.4f ; burst days mean %.4f ; days below gross 0.5: %d (first days: %s) ; slow-book gross cap binds on %d days ; seconds for 1500 calls %.1f" % (
        nm.split()[0], r["to"].mean(), expo[~burst].mean(), expo[~burst].min(), np.quantile(expo[~burst], 0.01), expo[~burst].max(),
        expo[burst].mean(), int((expo < 0.5).sum()), " ".join("%.3f" % v for v in expo[:6]), int((np.abs(S).sum(1) > 1 - 1e-12).sum()), r["secs"]))
out.append("")
# cold start at day 1000 (the whole history handed over, empty book), leap arm at both sizes
for kw, tag in (({}, "D"), ({"G_ORD": 0.7}, "D07")):
    full = res["D   band on EMA 1, gross 1" if tag == "D" else "D07 band on EMA 1, ordinary 0.7"]
    cold = rp.run(rp.load_candidate(C + "fullD_band.py", **kw), X, R, first=1000, state_name="_slow_book")
    gaps = [float(np.abs(cold["state"][k] - full["state"][1000 + k]).sum()) for k in (0, 5, 10, 20, 40, 80)]
    out.append("%s cold start at day 1000: L1 gap of the slow book to the day-0-start book after 0, 5, 10, 20, 40, 80 days: %s ; gross of the first 6 days: %s ; days below gross 0.5: %d" % (
        tag, " ".join("%.4f" % g for g in gaps), " ".join("%.3f" % v for v in cold["expo"][:6]), int((cold["expo"] < 0.5).sum())))
coldA = rp.run(rp.load_candidate(C + "fullA_ema.py"), X, R, first=1000)
out.append("A cold start at day 1000: max |weights - day-0-start weights| over days 1000..1499 = %.2e (a pure function of the history)" % float(
    np.abs(coldA["W"] - res["A   EMA 2.5, gross 1"]["W"][1000:]).max()))
out.append("")
# by kind of day
after = np.r_[False, burst[:-1]] & ~burst
other = ~burst & ~after
for nm in res:
    r = res[nm]
    row = []
    for lab, m in (("burst", burst), ("day after", after), ("other", other)):
        row.append("%s: net %+7.2f bp gross %+7.2f cost %5.2f turnover %.3f size %.3f" % (
            lab, r["net"][m].mean() * 1e4, r["gross"][m].mean() * 1e4, (r["gross"][m] - r["net"][m]).mean() * 1e4, r["to"][m].mean(), r["expo"][m].mean()))
    out.append("%-32s %s" % (nm[:32], " | ".join(row)))
np.savez(SEAT + "/r1e2/t03_replica_arms.npz", **{k.split()[0] + "_" + q: v[q] for k, v in res.items() for q in ("gross", "to", "net", "expo")})
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/t03_replica_arms.txt", "w") as fh:
    fh.write(txt)
print(txt)
