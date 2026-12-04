s = open("body.py", encoding="utf-8").read()
old = '''            if CFG.get("clamp"):
                edge = bounds * sd            # the note at face value, per SD
                lo = np.minimum(0.0, edge)
                hi = np.maximum(0.0, edge)
'''
new = '''            if CFG.get("clamp"):
                # the box: zero to the note at face value, or zero to the note after its haircut
                edge = (slopes if CFG["clamp"] == "haircut" else bounds) * sd
                lo = np.minimum(0.0, edge)
                hi = np.maximum(0.0, edge)
'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''        p = _sigmoid(a + Zc @ b)
    except Exception:
        _FALLBACKS[0] += 1
        p = np.full(n, float(y.mean()) if y.shape[0] else 0.5)
    rate = float(y.mean()) if y.shape[0] else 0.5
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.01, 0.99)
'''
new2 = '''        p = _sigmoid(a + Zc @ b)
        if CFG.get("shuffle"):
            # red-team control: the same probabilities dealt at random among the quarter's deals
            rng = np.random.default_rng(1000 + int(np.asarray(current["period"])[0]))
            p = p[rng.permutation(n)]
    except Exception:
        _FALLBACKS[0] += 1
        p = np.full(n, float(y.mean()) if y.shape[0] else 0.5)
    rate = float(y.mean()) if y.shape[0] else 0.5
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.01, 0.99)
'''
assert old2 in s
s = s.replace(old2, new2, 1)
open("body.py", "w", encoding="utf-8", newline="\n").write(s)
t = open("make.py", encoding="utf-8").read()
old3 = '''}


def main():'''
new3 = '''    "e7_map_cap": ("Slopes learned from the known outcomes under a prior centred on the haircut note slopes, each boxed between zero and its haircut slope.",
                   {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": "haircut"}),
    "e8_shuffle": ("Red-team control: e7 with its probabilities dealt at random among the deals of each quarter.",
                   {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": "haircut", "shuffle": True}),
}


def main():'''
assert old3 in t
t = t.replace(old3, new3, 1)
open("make.py", "w", encoding="utf-8", newline="\n").write(t)
print("patched")
