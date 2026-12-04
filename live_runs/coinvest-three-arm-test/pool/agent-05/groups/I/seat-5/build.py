"""Builds cands/<name>/candidate.py from tmpl.py and a config. Usage: python build.py [name ...]"""
import copy
import os
import pprint
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FACE = {  # the notes at face value (log odds ratios), no credibility weighting
    "resp": 0.405, "no_request": -0.431, "breadth": 0.916, "quartile": 0.263, "first_time": -0.357,
    "leverage": 0.405, "premium": 0.336, "rollover": -0.223, "window": 0.336, "dfr_excess": 0.470, "gp": -0.799,
}
APRIORI = {  # (mean, sd) from each note's design, set before looking at dev scores
    "resp": (0.405, 0.15),        # N01: 2,300 deals, controls
    "no_request": (-0.431, 0.15), # N09: same sample
    "breadth": (0.30, 0.30),      # N02: 64 deals of one investor; sign kept, shrunk hard
    "quartile": (0.263, 0.10),    # N03: 3,100 deals
    "first_time": (0.0, 0.30),    # N04: growth investments, another population; no prior direction
    "lev_n05": (0.405, 0.15),     # N05 in the sectors it was measured in
    "lev_other": (0.20, 0.20),    # N05 outside its sample: unknown whether it carries over
    "premium": (0.336, 0.10),     # N07: 2,700 deals, controls
    "rollover": (-0.10, 0.15),    # N08: a survey; small prior with the note's sign
    "window": (0.10, 0.20),       # N10: nothing held fixed
    "dfr_excess": (0.47, 0.15),   # N11: 2,900 deals, controls
    "gp": (-0.20, 0.30),          # N12: 48 deals; fund-level literature finds no gradient
}
BASE = {"family": "LG", "terms": list(APRIORI), "prior": dict(APRIORI), "base_rate": 0.30, "base_sd": 0.5,
        "s0": 0.36, "s_n0": 10.0, "predictive": True, "clip": 0.01}


def with_(cfg, **kw):
    c = copy.deepcopy(cfg)
    c.update(kw)
    return c


def add_terms(cfg, extra):
    c = copy.deepcopy(cfg)
    for k, v in extra.items():
        if k not in c["terms"]:
            c["terms"].append(k)
        c["prior"][k] = v
    return c


def drop_terms(cfg, names):
    c = copy.deepcopy(cfg)
    c["terms"] = [k for k in c["terms"] if k not in names]
    for k in names:
        c["prior"].pop(k, None)
    return c


def scale_sd(cfg, f):
    c = copy.deepcopy(cfg)
    c["prior"] = {k: (m, s * f) for k, (m, s) in c["prior"].items()}
    return c


SECT = {"sector%d" % s: (0.0, 0.30) for s in range(8)}
MISS = {k: (0.10, 0.20) for k in ["rollover_missing", "growth_missing", "margin_missing", "conc_missing", "tenure_missing"]}
CONDUCT = {k: (0.0, 0.15) for k in ["fee_terms", "site_visits", "board_seats", "data_room", "deck_pages"]}

C = {}
C["c01_face_static"] = {"family": "LG", "terms": list(FACE), "prior": {k: (v, 1e-4) for k, v in FACE.items()},
                        "base_rate": 0.30, "base_sd": 0.5, "s0": 0.36, "s_n0": 10.0, "predictive": False, "clip": 0.01}
C["c02_lg"] = with_(BASE, family="LG")
C["c03_lm"] = with_(BASE, family="LM")
C["c04_avg"] = with_(BASE, family="AVG")
for fam in ("lg", "lm", "avg"):
    b = with_(BASE, family=fam.upper())
    C["c05_%s_sector" % fam] = add_terms(b, SECT)
    C["c06_%s_missflags" % fam] = add_terms(b, MISS)
    C["c07_%s_conduct" % fam] = add_terms(b, CONDUCT)
    z = copy.deepcopy(b)
    z["prior"] = {k: (0.0, 0.30) for k in z["prior"]}
    C["c08_%s_zero_means" % fam] = z
    C["c09_%s_wide" % fam] = scale_sd(b, 2.0)
    C["c10_%s_tight" % fam] = scale_sd(b, 0.5)
    C["c11_%s_pruned" % fam] = drop_terms(b, ["window", "rollover"])
    cl = drop_terms(b, ["lev_n05", "lev_other"])
    cl = add_terms(cl, {"leverage": (0.405, 0.15)})
    C["c12_%s_levcommon" % fam] = cl
    C["c13_%s_sector_pruned" % fam] = drop_terms(add_terms(b, SECT), ["window", "rollover"])


SB = add_terms(with_(BASE, family="AVG"), SECT)   # base after E000008: AVG + sector effects
_z = copy.deepcopy(SB)
_z["prior"] = {k: ((0.0, 0.30) if not k.startswith("sector") else v) for k, v in _z["prior"].items()}
C["c15_avg_sector_zero"] = _z
C["c16_avg_sector_pruned"] = drop_terms(SB, ["window", "rollover"])
C["c17_avg_sector_levcommon"] = add_terms(drop_terms(SB, ["lev_n05", "lev_other"]), {"leverage": (0.405, 0.15)})
_w = copy.deepcopy(SB)
_w["prior"] = {k: ((m, sd * 2.0) if not k.startswith("sector") else (m, sd)) for k, (m, sd) in _w["prior"].items()}
C["c18_avg_sector_wide"] = _w
C["c19_lg_sector"] = add_terms(with_(BASE, family="LG"), SECT)
C["c20_lm_sector"] = add_terms(with_(BASE, family="LM"), SECT)


C["final_avg_sector_pruned"] = drop_terms(SB, ["window", "rollover"])


C["ctl_level_only"] = {"family": "AVG", "terms": [], "prior": {}, "base_rate": 0.30, "base_sd": 0.5,
                       "s0": 0.36, "s_n0": 10.0, "predictive": True, "clip": 0.01}


def main(argv):
    names = argv[1:] or list(C)
    with open(os.path.join(HERE, "tmpl.py"), "r", encoding="utf-8") as f:
        tmpl = f.read()
    for nm in names:
        cfg = C[nm]
        code = tmpl.replace("__CFG__", pprint.pformat(cfg, width=110, sort_dicts=False))
        d = os.path.join(HERE, "cands", nm)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "candidate.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(code)
        print("built", nm)


if __name__ == "__main__":
    main(sys.argv)
