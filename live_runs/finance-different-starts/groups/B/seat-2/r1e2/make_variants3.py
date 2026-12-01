"""Seat B.2, stage r1e2: the merged carrier without the burst leg, as an exact copy of fullA_ema.py (gross 1 every day)
with one constant changed.  (A first version of this script copied fullA_ema_g070.py; that file would have held the
carrier at gross 1 on burst days and 0.7 otherwise, which is not the carrier alone. It was deleted before any evaluation.)"""
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
C = SEAT + "/r1e2/cands/"
with open(C + "fullA_ema.py", encoding="utf-8") as fh:
    text = fh.read()
old, new = "SLOPE_BURST = 4.9", "SLOPE_BURST = 0.0"
assert text.count("\n" + old + "\n") == 1
text = "# VARIANT of fullA_ema.py (seat B.2, stage r1e2), diagnostic: the merged carrier alone, burst slope 0, gross 1 every day\n" + text.replace("\n" + old + "\n", "\n" + new + "\n")
with open(C + "fullA_ema_noburst.py", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(text)
print("wrote fullA_ema_noburst.py")
