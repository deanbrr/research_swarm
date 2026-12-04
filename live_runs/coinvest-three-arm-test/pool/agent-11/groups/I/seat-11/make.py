"""Compose candidate files: docstring + CFG literal + body.py. Variants differ only in CFG."""
import pprint
import sys

FACE = {k: 1.0 for k in ["n01", "n09", "n02", "n03", "n04", "n05", "n05o", "n07", "n08", "n10", "n11", "n12"]}
# Haircut schedule of the field notes, mid-range of each band:
#   large samples with controls (N01, N07, N11), N03 (controls unstated), N09 (N01's data): 0.825
#   narrower or other population (N05, N04): half that
#   one small sample (N02, N12), uncontrolled comparison (N10), survey (N08): 0.375
HAIR = {"n01": 0.825, "n09": 0.825, "n07": 0.825, "n11": 0.825, "n03": 0.825,
        "n05": 0.4125, "n05o": 0.4125, "n04": 0.4125,
        "n02": 0.375, "n12": 0.375, "n10": 0.375, "n08": 0.375}

VARIANTS = {
    "e1_face": ("Notes at face value: constant log-odds tilts on the running loss rate.",
                {"mode": "fixed", "mult": FACE}),
    "e2_haircut": ("Notes after the haircut schedule: constant log-odds tilts on the running loss rate.",
                   {"mode": "fixed", "mult": HAIR}),
    "e3_equal": ("Equal-weight combination of the one-signal haircut tilts (every slope divided by the number of notes).",
                 {"mode": "fixed", "mult": HAIR, "equal_weight": True}),
    "e4_map": ("Slopes learned from the outcomes known so far under a normal prior centred on the haircut note slopes.",
               {"mode": "map", "mult": HAIR, "prior_sd": 0.15}),
    "e5_map_clamp": ("As e4, each learned slope clamped between zero and its note's face value.",
                     {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": True}),
    "e6_latent_clamp": ("As e5, the slopes learned from the continuous outcome (log multiple) instead of the binary loss.",
                        {"mode": "latent", "mult": HAIR, "prior_sd": 0.15, "clamp": True}),
    "e7_map_cap": ("Slopes learned from the known outcomes under a prior centred on the haircut note slopes, each boxed between zero and its haircut slope.",
                   {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": "haircut"}),
    "e8_shuffle": ("Red-team control: e7 with its probabilities dealt at random among the deals of each quarter.",
                   {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": "haircut", "shuffle": True}),
    "e9_level": ("Red-team control: e7 with every deal of a quarter given the quarter's mean probability.",
                 {"mode": "map", "mult": HAIR, "prior_sd": 0.15, "clamp": "haircut", "level_only": True}),
    "e10_map_face_sd10": ("As e5 (box from zero to the note's face value) with prior sd 0.10.",
                          {"mode": "map", "mult": HAIR, "prior_sd": 0.10, "clamp": True}),
}


def main():
    body = open("body.py", encoding="utf-8").read()
    extra = {}
    for arg in sys.argv[1:]:
        extra[arg] = True
    for name, (doc, cfg) in VARIANTS.items():
        text = '"""%s"""\n\nCFG = %s\n\n%s' % (doc, pprint.pformat(cfg, sort_dicts=True, width=100), body)
        with open("cand_%s.py" % name, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print("wrote cand_%s.py" % name)


if __name__ == "__main__":
    main()
