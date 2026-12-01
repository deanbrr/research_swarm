"""Seat B.2, stage r1e2: write the variant candidates as exact copies of the arm files with constants changed.
Each variant starts with a comment line that says what it is.  Usage: python -I r1e2/make_variants.py
"""
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
C = SEAT + "/r1e2/cands/"

VARIANTS = [
    # (source, target, [(old line, new line)], note)
    ("fullA_ema.py", "fullA_ema_hl150.py", [("HL_F03 = 2.5", "HL_F03 = 1.5"), ("HL_PROD = 2.5", "HL_PROD = 1.5")],
     "red-team (a): the control at half-life 1.5, below the optimum of the scan"),
    ("fullA_ema.py", "fullA_ema_hl400.py", [("HL_F03 = 2.5", "HL_F03 = 4.0"), ("HL_PROD = 2.5", "HL_PROD = 4.0")],
     "red-team (a): the control at half-life 4, above the optimum of the scan"),
    ("fullA_ema.py", "fullA_ema_g070.py", [("G_ORD = 1.0", "G_ORD = 0.7")],
     "two-level sizing (seat B.1, M000025): ordinary days at gross 0.7, burst days at gross 1"),
    ("fullD_band.py", "fullD_band_g070.py", [("G_ORD = 1.0", "G_ORD = 0.7")],
     "the two leaps together: the band arm with ordinary days at about gross 0.7, burst days at gross 1"),
    ("fullA_sizedD.py", "fullA_sizedD_g070.py", [("G_ORD = 1.0", "G_ORD = 0.7")],
     "red-team (c) at ordinary gross 0.7: the EMA book at the daily size of fullD_band_g070.py"),
]

for src, dst, subs, note in VARIANTS:
    with open(C + src, encoding="utf-8") as fh:
        text = fh.read()
    for old, new in subs:
        assert text.count("\n" + old + "\n") == 1, (src, old)
        text = text.replace("\n" + old + "\n", "\n" + new + "\n")
    text = "# VARIANT of %s (seat B.2, stage r1e2): %s\n" % (src, note) + text
    with open(C + dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", dst)
