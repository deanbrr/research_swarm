"""Seat B.2, stage r1e2: the second lag variant (slow legs lagged, burst leg timely) as an exact copy with one constant changed."""
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
C = SEAT + "/r1e2/cands/"
with open(C + "fullA_ema_lagtest.py", encoding="utf-8") as fh:
    text = fh.read()
old, new = "LAG_BURST = 1", "LAG_BURST = 0"
assert text.count("\n" + old + "\n") == 1
text = "# VARIANT of fullA_ema_lagtest.py (seat B.2, stage r1e2): slow legs one day older, burst leg on time\n" + text.replace("\n" + old + "\n", "\n" + new + "\n")
with open(C + "fullA_ema_lagtest_slow.py", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(text)
print("wrote fullA_ema_lagtest_slow.py")
