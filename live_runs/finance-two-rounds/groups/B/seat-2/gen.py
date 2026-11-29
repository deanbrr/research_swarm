import sys, pathlib
d = pathlib.Path(sys.argv[1])
t = (d / "template.py").read_text()
(d / "cands").mkdir(exist_ok=True)
for ref in (1, 2):
    for shape in ("rank", "z2", "z3", "tb8"):
        for vol in (0, 1):
            for beta in (0, 1):
                for lag in (0, 1):
                    if lag and not (vol or beta):
                        continue
                    name = f"r{ref}_{shape}_v{vol}_b{beta}_l{lag}.py"
                    s = (t.replace("__REF__", str(ref)).replace("__SHAPE__", shape)
                          .replace("__VOL__", str(bool(vol))).replace("__BETA__", str(bool(beta)))
                          .replace("__LAG__", str(lag)))
                    (d / "cands" / name).write_text(s)
