import sys
import replay
table = replay.load_table()
base = {"ss_discount": 0.5, "a_scale": 0.9}
variants = [
    ("B  base (R1 + a_scale 0.9)", {}),
    ("R7a sponsor effect tau 0.3", {"sponsor_tau": 0.3}),
    ("R7b sponsor effect tau 0.5", {"sponsor_tau": 0.5}),
    ("R7c sponsor tau 0.3, min 6", {"sponsor_tau": 0.3, "sponsor_min": 6}),
    ("R4a sector effects n=400", {"sector_n": 400.0}),
    ("R4a+R7a sector + sponsor", {"sector_n": 400.0, "sponsor_tau": 0.3}),
]
print("Offline replay diagnostics on the public table (NOT evaluator scores). gain = Brier(reference) - Brier(candidate).")
for label, fn in (("WALK-FORWARD years 5-14", replay.walk_forward), ("BLOCK-CV 5 x 3 years", replay.block_cv)):
    print("==", label, "==")
    for name, ov in variants:
        mod = replay.load_candidate(sys.argv[1], dict(base, **ov))
        s, p, b = fn(mod.predict, table)
        print(replay.line(name, s))
