"""Seat B.2: write the variant candidates as exact copies of the arm files with one or two constants changed.
Each variant starts with a comment line that says what it is.  Usage: python -I make_variants.py
"""
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"

VARIANTS = [
    # (source, target, [(old line, new line)], note)
    ("armA_ema.py", "variants/armA_ema_hl150.py", [("HALF_LIFE = 2.75", "HALF_LIFE = 1.5")], "red-team (a): arm A at half-life 1.5, below the scan's optimum"),
    ("armA_ema.py", "variants/armA_ema_hl500.py", [("HALF_LIFE = 2.75", "HALF_LIFE = 5.0")], "red-team (a): arm A at half-life 5, above the scan's optimum"),
    ("armB_band.py", "variants/armB_band_h033.py", [("H_REL = 0.50", "H_REL = 1.0 / 3.0")], "step 3: arm B at two thirds of the solver's half-width"),
    ("armB_band.py", "variants/armB_band_h075.py", [("H_REL = 0.50", "H_REL = 0.75")], "step 3: arm B at one and a half times the solver's half-width"),
    ("armA_ema.py", "variants/armA_ema_slowonly_hl250.py", [("HALF_LIFE = 2.75", "HALF_LIFE = 2.5"), ("SLOPE_BURST = 4.9", "SLOPE_BURST = 0.0")],
     "the slow leg alone (burst slope 0): EMA at the slow leg's own best half-life, 2.5"),
    ("armB_band.py", "variants/armB_band_slowonly_h050.py", [("SLOPE_BURST = 4.9", "SLOPE_BURST = 0.0")],
     "the slow leg alone (burst slope 0): band at the solver's half-width, 0.50"),
]

for src, dst, subs, note in VARIANTS:
    with open(SEAT + "/" + src, encoding="utf-8") as fh:
        text = fh.read()
    for old, new in subs:
        assert text.count("\n" + old + "\n") == 1, (src, old)
        text = text.replace("\n" + old + "\n", "\n" + new + "\n")
    text = "# VARIANT of %s (seat B.2): %s\n" % (src, note) + text
    with open(SEAT + "/" + dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", dst)
