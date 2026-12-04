"""Writes candidate files from cand_template.py: one file per configuration. Usage: build.py [name ...]"""
import os
import pprint
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

BASE = {"rate": 0.30, "rate_sd": 0.4, "predictive": True, "clip": (0.02, 0.98)}

# E2: every usable note as stated; prior sd = half the claimed log-odds ("a rough size").
NOTES_AS_STATED = [
    ("resp", 0.405, 0.20),              # N01: 1.5 per doubling of the response time
    ("resp_missing", -0.431, 0.215),    # N09: 0.65 against a six-day answer
    ("synd", 0.916, 0.46),              # N02: 2.5 per doubling of the syndicate
    ("quartile", 0.788, 0.39),          # N03: 2.2 bottom against top, equal steps
    ("quartile_missing", -0.357, 0.18),  # N04: 0.7 for first-time sponsors
    ("lev", 0.405, 0.20),               # N05: 1.5 per turn, all sectors
    ("relprice", 0.336, 0.17),          # N07: 1.4 per 25% premium
    ("rollover", -0.223, 0.11),         # N08: 0.8 per 10 points
    ("halvings", 0.336, 0.17),          # N10: 1.4 per halving of the window
    ("fundshare", 0.470, 0.235),        # N11: 1.6 per 5 points between 10% and 20%
    ("gp", -0.799, 0.40),               # N12: 0.45 per doubling of the GP commitment
]

# E3: the same notes weighted by their source and by the field notes (deal terms and sponsor record in buyouts).
NOTES_WEIGHTED = [
    ("resp", 0.405, 0.20),              # N01: large multivariate sample: as stated
    ("resp_missing", -0.431, 0.215),    # N09: same sample
    ("synd", 0.30, 0.30),               # N02: 64 deals of one investor: direction only
    ("quartile", 0.30, 0.30),           # N03: field notes "supported but smaller": small linear term ...
    ("q4", 0.30, 0.25),                 # ... plus a bottom-quartile step
    ("quartile_missing", 0.0, 0.25),    # N04: other setting; field notes: centred on no effect
    ("lev_cyc", 0.405, 0.20),           # N05: its sample was sectors 1, 4, 6: as stated there
    ("lev_rest", 0.0, 0.15),            # ... and centred on zero elsewhere
    ("relprice", 0.0, 0.30),            # N07: field notes: nearest evidence has the other sign: centred on zero
    ("rollover", -0.10, 0.10),          # N08: a survey: mostly off
    ("halvings", 0.15, 0.15),           # N10: nothing held fixed: mostly off
    ("fundshare", 0.470, 0.235),        # N11: large multivariate sample; field notes: direction supported
    ("gp", -0.30, 0.30),                # N12: 48 deals: direction only
]

# E8: the notes that survived the check on the public table (years 0-14), with the sizes the check supports.
SURVIVORS = [
    ("resp", 0.405, 0.20),              # N01 as stated (weaker on the table; the data pull it down)
    ("resp_missing", -0.431, 0.215),    # N09 as stated
    ("synd", 0.30, 0.30),               # N02: direction only (64 deals)
    ("quartile", 0.60, 0.30),           # N03: linear over the quartiles, somewhat below the claim; no bottom step
    ("quartile_missing", 0.0, 0.25),    # N04: centred on no effect (field notes); the table leans the other way
    ("lev_cyc", 0.405, 0.20),           # N05 inside sectors 1, 4, 6 only (field notes; confirmed on the table)
    ("relprice", 0.336, 0.17),          # N07 as stated (the field notes' sign reversal failed on the table)
    ("gp", -0.30, 0.30),                # N12: direction only (48 deals)
]

SECTORS = [("sector%d" % i, 0.0, 0.30) for i in range(8)]

CONFIGS = {
    "e1_rate": dict(BASE, terms=[]),
    "e2_stated": dict(BASE, terms=NOTES_AS_STATED),
    "e3_weighted": dict(BASE, terms=NOTES_WEIGHTED),
    # E4: the weighted model's terms and widths, every prior mean set to zero (what do the notes' sizes buy?)
    "e4_zero": dict(BASE, terms=[(k, 0.0, s) for k, _, s in NOTES_WEIGHTED]),
    # E5: the weighted priors, estimated in two stages through the log multiple
    "e5_twostage": dict(BASE, terms=NOTES_WEIGHTED, two_stage=True, ts_slope=2.7, ts_noise_sd=0.65,
                        ts_mean_logmult=0.3, ts_mean_sd=0.3, ts_slope_sd=0.25),
    # E6: weighted priors + sector effects shrunk to zero (un-noted; field notes: no industry effect expected)
    "e6_sector": dict(BASE, terms=NOTES_WEIGHTED + SECTORS),
    # E7: E6 + the sponsor's offers in the previous 8 quarters (un-noted; found on the public table)
    "e7_pace": dict(BASE, terms=NOTES_WEIGHTED + SECTORS + [("pace", 0.0, 0.25)], pace_window=8),
    # E8: what survived the check on the public table, plus sector effects and pace
    "e8_survivors": dict(BASE, terms=SURVIVORS + SECTORS + [("pace", 0.0, 0.25)], pace_window=8),
    # E9: E8 blended with the incumbent's rate
    "e9_blend85": dict(BASE, terms=SURVIVORS + SECTORS + [("pace", 0.0, 0.25)], pace_window=8, blend=0.85),
    # E10: E8 with leverage pooled over all sectors, as N05 states it (red-team of the cyclical-only reading)
    "e10_levpooled": dict(BASE, terms=[(("lev", m, s) if k == "lev_cyc" else (k, m, s)) for k, m, s in SURVIVORS]
                          + SECTORS + [("pace", 0.0, 0.25)], pace_window=8),
    # E11: E8 + the fund-share hinge of N11 with its stated size (red-team of the pruning)
    "e11_fundshare": dict(BASE, terms=SURVIVORS + [("fundshare", 0.470, 0.235)] + SECTORS + [("pace", 0.0, 0.25)], pace_window=8),
}


def main():
    names = sys.argv[1:] or list(CONFIGS)
    with open(os.path.join(HERE, "cand_template.py"), encoding="utf-8") as fh:
        template = fh.read()
    for name in names:
        cfg = CONFIGS[name]
        body = template.replace("__CFG__", pprint.pformat(cfg, width=110, sort_dicts=False))
        out = os.path.join(HERE, "cand_%s.py" % name)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(body)
        print("wrote", out)


if __name__ == "__main__":
    main()
