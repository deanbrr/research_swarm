s = open("body.py", encoding="utf-8").read()
old = '''        if CFG.get("shuffle"):'''
new = '''        if CFG.get("level_only"):
            # red-team control: every deal of the quarter gets the quarter's mean probability
            p = np.full(n, float(np.mean(p)))
        if CFG.get("shuffle"):'''
assert old in s
s = s.replace(old, new, 1)
open("body.py", "w", encoding="utf-8", newline=chr(10)).write(s)
t = open("make.py", encoding="utf-8").read()
old3 = '''}


def main():'''
new3 = '''    "e9_level": ("Red-team control: e7 with every deal of a quarter given the quarter's mean probability.",
                 {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": "haircut", "level_only": True}),
}


def main():'''
assert old3 in t
t = t.replace(old3, new3, 1)
open("make.py", "w", encoding="utf-8", newline=chr(10)).write(t)
print("patched")
