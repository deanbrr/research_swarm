def build(CORE, VALUES, PROCESS, Z):
    v = {}
    noflag = [c for c in CORE if c[0] not in ("f_noreq", "f_first")]
    v["c07_M_noflags"] = {"model": "M", "cues": noflag}
    v["c08_M_count"] = {"model": "M", "cues": CORE + [("U", 0.0, Z), ("spU", 0.0, Z)]}
    n04 = [(c[0], -0.357, c[2]) if c[0] == "f_first" else c for c in CORE]
    v["c09_M_n04"] = {"model": "M", "cues": n04}
    v["c10_M_drift"] = {"model": "M", "cues": CORE, "drift": 2.0, "drift_flags": ("f_noreq", "f_first")}
    v["c11_M_sector"] = {"model": "M", "cues": CORE, "sector_sd": 0.3}
    v["c12_M_huber"] = {"model": "M", "cues": CORE, "huber": 1.5}
    v["c13_LM_core"] = {"model": "LM", "cues": CORE}
    return v
