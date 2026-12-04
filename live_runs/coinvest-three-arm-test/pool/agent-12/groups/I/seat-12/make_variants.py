"""Write candidate variants from template.py by exact text replacement (one change each)."""
src = open("template.py").read()


def variant(name, reps):
    s = src
    for a, b in reps:
        assert s.count(a) == 1, (name, a, s.count(a))
        s = s.replace(a, b)
    open(name, "w", newline="\n").write(s)
    print("wrote", name)


variant("cand_nosec.py", [("_SECTOR_SD = 0.25", "_SECTOR_SD = 0.0")])
variant("cand_nodfr.py", [('"dfr": (0.35, 0.25),', '"dfr": (0.0, 0.0),')])
variant("cand_poollev.py", [("_POOL_LEVERAGE = False", "_POOL_LEVERAGE = True"), ('"lev_b": (0.203, 0.20),', '"lev_b": (0.0, 0.0),')])
variant("cand_sd2.py", [("_SD_SCALE = 1.0", "_SD_SCALE = 2.0")])
variant("cand_face.py", [
    ('"lsb": (0.458, 0.25),', '"lsb": (0.916, 0.25),'),
    ('"first": (0.0, 0.25),', '"first": (-0.357, 0.25),'),
    ("_POOL_LEVERAGE = False", "_POOL_LEVERAGE = True"), ('"lev_b": (0.203, 0.20),', '"lev_b": (0.0, 0.0),'),
    ('"lgp": (-0.40, 0.25),', '"lgp": (-0.799, 0.25),'),
    ('"dfr": (0.35, 0.25),', '"dfr": (0.470, 0.25),'),
    ('"ldd": (0.0, 0.0),', '"ldd": (0.336, 0.20),'),
    ('"roll": (0.0, 0.0),', '"roll": (-0.223, 0.10),'),
    ("_SECTOR_SD = 0.25", "_SECTOR_SD = 0.0"),
])
