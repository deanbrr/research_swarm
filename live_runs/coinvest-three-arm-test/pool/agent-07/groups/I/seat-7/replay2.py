import sys
import numpy as np
import replay
table = replay.load_table()
variants = [
    ("V5 reference", {}),
    ("R1 small-sample notes halved", {"ss_discount": 0.5}),
    ("R2a cap_a 200", {"cap_a": 200.0}),
    ("R2b cap_a 800", {"cap_a": 800.0}),
    ("R3a a_scale 0.85", {"a_scale": 0.85}),
    ("R3b a_max 1.25", {"a_max": 1.25}),
    ("R3c a0 0.8", {"a0": 0.8}),
    ("R4a sector effects n=400", {"sector_n": 400.0}),
    ("R4b sector effects n=1000", {"sector_n": 1000.0}),
    ("R5a window 4", {"window": 4}),
    ("R5b window 16", {"window": 16}),
    ("R5c window all", {"window": 100000}),
    ("R6 log sector median n=100", {"level_n": 100.0}),
]
print("Offline replay diagnostics on the public table (NOT evaluator scores). gain = Brier(reference) - Brier(candidate).")
res = {}
for label, fn in (("WALK-FORWARD years 5-14", replay.walk_forward), ("BLOCK-CV 5 x 3 years", replay.block_cv)):
    print("==", label, "==")
    for name, ov in variants:
        mod = replay.load_candidate(sys.argv[1], ov)
        s, p, base = fn(mod.predict, table)
        print(replay.line(name, s))
        if name.startswith("V5"):
            tr = mod._TRACE
            print("    damping factor a by call (period:a):", " ".join(f"{int(t)}:{a:.2f}" for t, r, a, m, b in tr[:: max(1, len(tr) // 20)]))
