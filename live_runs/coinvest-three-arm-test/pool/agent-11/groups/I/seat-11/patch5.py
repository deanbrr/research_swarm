s = open("cand_final.py", encoding="utf-8").read()
old = '''decision) enters as a log-odds slope on the note's own scale. The slope starts at the note's
stated odds ratio cut by a fixed haircut for the kind of sample it came from. Every quarter the
slopes are refitted to the outcomes known so far under a normal prior centred on those haircut
slopes, and each is boxed between zero and its haircut slope: the known outcomes can shrink a
note toward zero, they can never push it past its conservative constant or flip its sign.
The intercept is free, so the level follows the loss rate of the outcomes known so far.
"""'''
new = '''decision) enters as a log-odds slope on the note's own scale. The slope starts at the note's
stated odds ratio cut by a fixed haircut for the kind of sample it came from. Every quarter the
slopes are refitted to the outcomes known so far under a normal prior centred on those haircut
slopes, and each is boxed between zero and the note's stated value: the known outcomes can move
a slope inside that box, they can never flip its sign or push it past what the note claims.
The intercept is free, so the level follows the loss rate of the outcomes known so far.
"""'''
assert old in s
s = s.replace(old, new, 1)
old = '''_SLOPES = np.array([value * mult for _, value, mult in _NOTES], dtype=float)
_PRIOR_SD = 0.15                     # per standard deviation of a signal, in log odds
'''
new = '''_FACE = np.array([value for _, value, _ in _NOTES], dtype=float)
_SLOPES = np.array([value * mult for _, value, mult in _NOTES], dtype=float)
_PRIOR_SD = 0.10                     # per standard deviation of a signal, in log odds
'''
assert old in s
s = s.replace(old, new, 1)
old = '''        if y.shape[0] > 0:
            try:
                a, b = _fit(Zk, y, m, _PRIOR_SD, np.minimum(0.0, m), np.maximum(0.0, m))
            except Exception:
                pass
'''
new = '''        if y.shape[0] > 0:
            edge = _FACE * sd                 # the note at face value, per standard deviation
            try:
                a, b = _fit(Zk, y, m, _PRIOR_SD, np.minimum(0.0, edge), np.maximum(0.0, edge))
            except Exception:
                pass
'''
assert old in s
s = s.replace(old, new, 1)
open("cand_final.py", "w", encoding="utf-8", newline=chr(10)).write(s)
t = open("make.py", encoding="utf-8").read()
old3 = '''}


def main():'''
new3 = '''    "e10_map_face_sd10": ("As e5 (box from zero to the note's face value) with prior sd 0.10.",
                          {"mode": "map", "mult": HAIR, "prior_sd": 0.10, "clamp": True}),
}


def main():'''
assert old3 in t
t = t.replace(old3, new3, 1)
open("make.py", "w", encoding="utf-8", newline=chr(10)).write(t)
print("patched")
