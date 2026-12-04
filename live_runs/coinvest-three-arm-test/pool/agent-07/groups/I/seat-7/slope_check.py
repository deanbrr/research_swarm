"""Field note 1 check: reliability slope b of (loss - r) on the departure d, decision years as clusters,
for forecasts made from history only (walk-forward years 5-14) and for leave-three-years-out forecasts
(about 456 known outcomes). Prints slopes and departure sizes only; scores come from the evaluator."""
import numpy as np
import replay
table = replay.load_table()
variants = [
    ("five large-sample notes at face value, a=1 (E000005)", {"mode": "prior", "cues": "A", "damp": "none"}),
    ("all 11 notes at face value, a=1 (E000007)", {"mode": "prior", "damp": "none"}),
    ("notes as priors + data, a=1 (E000006)", {"damp": "none"}),
    ("notes as priors + data, LOYO damping (E000004)", {}),
    ("prior mean 0 + data, LOYO damping (E000008)", {"mode": "ridge0"}),
    ("small-sample notes halved, 0.9 x LOYO damping (E000009)", {"ss_discount": 0.5, "a_scale": 0.9}),
]
for label, fn in (("walk-forward, decision years 5-14, n=374", replay.walk_forward), ("leave three years out, n=570", replay.block_cv)):
    print("==", label, "==")
    for name, ov in variants:
        mod = replay.load_candidate("cand_base.py", ov)
        s, p, base = fn(mod.predict, table)
        a = [x[2] for x in mod._TRACE]
        print(f"{name:58s} slope b={s['b']:+.3f} (cluster se {s['se_b']:.3f})  mean d^2={s['S']:.5f}  damping factor a: min {min(a):.2f} max {max(a):.2f}")
        if "E000009" in name:
            print("   yearly sum of d: " + " ".join(f"{v:+.2f}" for v in s["sum_d"]))
