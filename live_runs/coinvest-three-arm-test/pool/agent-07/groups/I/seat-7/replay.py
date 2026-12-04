"""Offline replay of a candidate on the PUBLIC table only. Diagnostics, not scores.

walk_forward: the dev protocol (decision years 5-14; history = earlier deals, outcomes 20 quarters late).
block_cv:     leave a block of resolved decision years out and place it after the others plus the five
              pending years, so the candidate meets the test block with about 456 known outcomes
              (the regime of the later splits), every fit repeated inside the fold.
"""
import importlib.util
import sys
import numpy as np

PUBLIC = "<problem>/data/public/train.npz"
OUTCOME = ("loss", "multiple", "add_ons")


def load_table():
    with np.load(PUBLIC, allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    for k in t:
        if k in OUTCOME:
            t[k] = t[k].astype(float)
        elif t[k].dtype.kind == "i":
            t[k] = t[k].astype(np.int64)
        else:
            t[k] = t[k].astype(float)
    return t


def load_candidate(path, overrides=None, name="cand"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if overrides:
        mod.CFG.update(overrides)
    return mod


def baseline_predict(history, current):
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = float(loss[known].mean()) if known.any() else 0.5
    return np.full(current["deal_id"].shape[0], rate)


def run_protocol(predict, table, scored_mask):
    """Call predict quarter by quarter for the quarters holding scored deals. Returns prob per row (NaN elsewhere)."""
    period = table["period"]
    op = table["outcome_period"]
    out = np.full(period.shape[0], np.nan)
    dec_keys = [k for k in table if k not in OUTCOME and k != "outcome_period"]
    for t in np.unique(period[scored_mask]):
        stop = int(np.searchsorted(period, t, side="left"))
        hi = int(np.searchsorted(period, t, side="right"))
        seen = (op[:stop] >= 0) & (op[:stop] <= t)
        hist = {k: np.array(table[k][:stop]) for k in dec_keys}
        for k in OUTCOME:
            hist[k] = np.where(seen, table[k][:stop], np.nan)
        hist["outcome_period"] = np.where(seen, op[:stop], -1)
        cur = {k: np.array(table[k][stop:hi]) for k in dec_keys}
        out[stop:hi] = np.asarray(predict(hist, cur), dtype=float)
    return out


def dev_mask(table):
    return (table["year"] >= 5) & (table["outcome_period"] >= 0)


def reindex_for_block(table, block):
    """Timeline with the resolved years outside `block` first, then the pending years, then `block`."""
    year = table["year"]
    resolved_years = sorted(int(y) for y in np.unique(year[table["outcome_period"] >= 0]))
    pending_years = sorted(int(y) for y in np.unique(year[table["outcome_period"] < 0]))
    order = [y for y in resolved_years if y not in block] + pending_years + sorted(block)
    new_of = {y: i for i, y in enumerate(order)}
    new_year = np.array([new_of[int(y)] for y in year], dtype=np.int64)
    t = {k: np.array(v) for k, v in table.items()}
    t["year"] = new_year
    t["period"] = 4 * new_year + t["quarter"] - 1
    t["outcome_period"] = np.where(table["outcome_period"] >= 0, t["period"] + 20, -1)
    idx = np.argsort(t["period"], kind="mergesort")
    t = {k: v[idx] for k, v in t.items()}
    scored = np.isin(t["year"], [new_of[y] for y in block])
    return t, scored, table["year"][idx]


def summarize(p, base, y, year):
    """Diagnostics of forecasts p against reference forecasts `base` (per deal), outcomes y, clusters year."""
    d = p - base
    gain = (base - y) ** 2 - (p - y) ** 2  # per-deal Brier gain = 2 d (y - r) - d^2
    yrs = np.unique(year)
    g = np.array([gain[year == k].sum() for k in yrs])
    sd_ = np.array([d[year == k].sum() for k in yrs])
    t = float(np.sqrt(len(yrs)) * g.mean() / g.std(ddof=1)) if g.std(ddof=1) > 0 else float("nan")
    b = float(np.sum(d * (y - base)) / np.sum(d * d)) if np.sum(d * d) > 0 else float("nan")
    # cluster-robust se of b
    if np.sum(d * d) > 0:
        e = (y - base) - b * d
        sc = np.array([np.sum(d[year == k] * e[year == k]) for k in yrs])
        se_b = float(np.sqrt(np.sum(sc ** 2) * len(yrs) / (len(yrs) - 1)) / np.sum(d * d))
    else:
        se_b = float("nan")
    return {"n": int(len(y)), "brier_ref": float(np.mean((base - y) ** 2)), "brier": float(np.mean((p - y) ** 2)),
            "gain": float(gain.mean()), "t_year": t, "pos_years": int((g > 0).sum()), "n_years": int(len(yrs)),
            "b": b, "se_b": se_b, "S": float(np.mean(d * d)), "G": g, "sum_d": sd_, "years": yrs}


def walk_forward(predict, table=None):
    table = load_table() if table is None else table
    m = dev_mask(table)
    p = run_protocol(predict, table, m)[m]
    base = run_protocol(baseline_predict, table, m)[m]
    return summarize(p, base, table["loss"][m], table["year"][m]), p, base


def block_cv(predict, table=None, blocks=None):
    table = load_table() if table is None else table
    blocks = blocks or [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]
    P, B, Y, YR = [], [], [], []
    for block in blocks:
        t, scored, orig_year = reindex_for_block(table, block)
        p = run_protocol(predict, t, scored)[scored]
        base = run_protocol(baseline_predict, t, scored)[scored]
        P.append(p); B.append(base); Y.append(t["loss"][scored]); YR.append(orig_year[scored])
    p, base, y, yr = map(np.concatenate, (P, B, Y, YR))
    return summarize(p, base, y, yr), p, base


def line(name, s):
    return (f"{name:34s} n={s['n']:3d} ref={s['brier_ref']:.5f} brier={s['brier']:.5f} gain={s['gain']:+.5f} "
            f"t_year={s['t_year']:+.2f} pos={s['pos_years']}/{s['n_years']} b={s['b']:+.3f} (se {s['se_b']:.3f}) S={s['S']:.5f}")


if __name__ == "__main__":
    cand_path = sys.argv[1]
    table = load_table()
    variants = [
        ("V1 prior, A cues, a=1", {"mode": "prior", "cues": "A", "damp": "none"}),
        ("V2 prior, A cues, loyo damp", {"mode": "prior", "cues": "A", "damp": "loyo"}),
        ("V3a prior, all cues, a=1", {"mode": "prior", "cues": "all", "damp": "none"}),
        ("V3 prior, all cues, loyo damp", {"mode": "prior", "cues": "all", "damp": "loyo"}),
        ("V4 map, all cues, a=1", {"mode": "map", "cues": "all", "damp": "none"}),
        ("V5 map, all cues, loyo damp", {"mode": "map", "cues": "all", "damp": "loyo"}),
        ("V6 ridge0, all cues, loyo damp", {"mode": "ridge0", "cues": "all", "damp": "loyo"}),
        ("V6a ridge0, all cues, a=1", {"mode": "ridge0", "cues": "all", "damp": "none"}),
    ]
    print("Offline replay diagnostics on the public table (NOT evaluator scores). gain = Brier(reference) - Brier(candidate).")
    for label, fn in (("WALK-FORWARD years 5-14", walk_forward), ("BLOCK-CV 5 x 3 years, about 456 known outcomes", block_cv)):
        print("==", label, "==")
        for name, ov in variants:
            mod = load_candidate(cand_path, ov)
            s, p, base = fn(mod.predict, table)
            print(line(name, s))
            if name.startswith("V5"):
                print("    yearly G:", " ".join(f"{g:+.2f}" for g in s["G"]))
                print("    yearly sum d:", " ".join(f"{g:+.2f}" for g in s["sum_d"]))
