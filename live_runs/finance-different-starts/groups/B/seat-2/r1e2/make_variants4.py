"""Seat B.2, stage r1e2: the EMA control at a CONSTANT ordinary gross equal to the banded book's mean ordinary gross
(0.905 for fullD_band.py, 0.634 for fullD_band_g070.py; means from the replay r1e2/t03_replica_arms.txt), burst days at
gross 1.  Exact copies of fullA_ema.py with one constant changed.  Seat B.1 ran this control on its own EMA book
(M000098); here it is run on the best-EMA book so that it can be paired with this seat's band evaluations."""
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
C = SEAT + "/r1e2/cands/"
with open(C + "fullA_ema.py", encoding="utf-8") as fh:
    src = fh.read()
for g, name, note in (("0.905", "fullA_ema_g0905.py", "constant ordinary gross 0.905 = mean ordinary gross of the banded book fullD_band.py"),
                      ("0.634", "fullA_ema_g0634.py", "constant ordinary gross 0.634 = mean ordinary gross of the sized banded book fullD_band_g070.py")):
    old, new = "G_ORD = 1.0", "G_ORD = " + g
    assert src.count("\n" + old + "\n") == 1
    text = "# VARIANT of fullA_ema.py (seat B.2, stage r1e2), red-team (c) with a constant level: %s\n" % note + src.replace("\n" + old + "\n", "\n" + new + "\n")
    with open(C + name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", name)
