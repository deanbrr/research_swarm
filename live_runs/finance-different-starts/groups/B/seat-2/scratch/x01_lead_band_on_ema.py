"""Seat B.2 SCRATCH: private replica look at a lead for the exchange stage.  NOT scores, NOT evidence, nothing posted.
Band on the slow book + separate one-day burst leg (arm C's layout), dollar neutral, around a lightly smoothed
forecast.  Two pre-chosen smoothing half-lives only (1 = the synthesist's own choice in x17/x18, and 2), next to 0.
Output: scratch/x01_lead_band_on_ema.txt
"""
import sys

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
D = SEAT + "/scratch/armD_band_on_ema.py"
out = [rp.HEADER, "== scratch: band on the slow book + separate burst leg; variants (replica only) =="]
ref = {}
for nm, f, kw in (("A  EMA 2.75 + burst leg (evaluated: E000027)", SEAT + "/armA_ema.py", {}),
                  ("C  plain band, raw target (evaluated: E000039)", SEAT + "/armC_band_overlay.py", {}),
                  ("D0 neutral band, raw target", D, {"PRE_HL": 0.0}),
                  ("D1 neutral band on EMA 1", D, {"PRE_HL": 1.0}),
                  ("D2 neutral band on EMA 2", D, {"PRE_HL": 2.0}),
                  ("D1p plain band on EMA 1", D, {"PRE_HL": 1.0, "NEUTRAL": False})):
    s = rp.summary(rp.run(rp.load_candidate(f, **kw), X, R))
    ref[nm] = s
    out.append(rp.line(nm[:34], s))
a = ref["A  EMA 2.75 + burst leg (evaluated: E000027)"]
for nm, s in ref.items():
    out.append("%-46s against A: net %+5.2f%% | thirds %s | at 2x cost %+6.2f%%" % (
        nm, 100 * (s["net"] / a["net"] - 1), " ".join("%+6.2f%%" % (100 * (y / x - 1)) for x, y in zip(a["thirds"], s["thirds"])),
        100 * (s["mult"][2] / a["mult"][2] - 1)))
txt = "\n".join(out) + "\n"
with open(SEAT + "/scratch/x01_lead_band_on_ema.txt", "w") as fh:
    fh.write(txt)
print(txt)
