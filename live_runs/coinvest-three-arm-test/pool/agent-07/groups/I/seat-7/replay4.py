import sys, time
import replay
table = replay.load_table()
variants = [
    ("B  base (no sponsor effect)", {}),
    ("S3 sponsor EB tau 0.3", {"sponsor_tau": 0.3}),
    ("S5 sponsor EB tau 0.5", {"sponsor_tau": 0.5}),
    ("SM sponsor EB tau by moments", {"sponsor_tau": "mom"}),
]
print("Offline replay diagnostics on the public table (NOT evaluator scores). gain = Brier(reference) - Brier(candidate).")
for label, fn in (("WALK-FORWARD years 5-14", replay.walk_forward), ("BLOCK-CV 5 x 3 years", replay.block_cv)):
    print("==", label, "==")
    for name, ov in variants:
        mod = replay.load_candidate(sys.argv[1], ov)
        t0 = time.time()
        s, p, b = fn(mod.predict, table)
        print(replay.line(name, s), "sec=%.1f" % (time.time() - t0))
