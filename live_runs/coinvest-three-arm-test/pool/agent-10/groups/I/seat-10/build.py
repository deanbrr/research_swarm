"""Writes candidate files from template.py: one file per configuration."""
import pprint
import sys

Z = 0.25  # prior sd on the log-odds scale
CORE = [("f_noreq", -0.431, Z), ("x_resp", 0.405, Z), ("f_first", 0.0, Z), ("x_quart", 0.263, Z),
        ("x_synd", 0.458, Z), ("x_lev", 0.203, Z), ("x_prem", 0.336, Z), ("x_gp", -0.399, Z)]
VALUES = [(c, 0.0, Z) for c in ["x_lev", "x_prem", "x_growth", "x_margin"]]
PROCESS = [(c, 0.0, Z) for c in ["f_noreq", "x_resp", "x_dtd", "x_room", "x_deck", "x_site", "x_synd", "x_board", "U"]]

VARIANTS = {
    "c02_L_val": {"model": "L", "cues": VALUES},
    "c03_L_proc": {"model": "L", "cues": PROCESS},
    "c04_L_both": {"model": "L", "cues": VALUES + PROCESS},
    "c05_L_core": {"model": "L", "cues": CORE},
    "c06_M_core": {"model": "M", "cues": CORE},
}

EXTRA = {}
try:
    import variants_extra
    EXTRA = variants_extra.build(CORE, VALUES, PROCESS, Z)
except ImportError:
    pass
VARIANTS.update(EXTRA)

src = open("template.py", encoding="utf-8").read()
marker = "CFG = {}  # replaced by build.py"
assert marker in src
want = sys.argv[1:]
for name, cfg in VARIANTS.items():
    if want and name not in want:
        continue
    body = src.replace(marker, "CFG = " + pprint.pformat(cfg, width=110))
    with open(name + ".py", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)
    print("wrote", name + ".py")
