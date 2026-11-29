# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Simulations behind the numbers in README.md and ANSWER_KEY.md.  Host side only.  SPOILER.

    uv run tools/simulate.py replica                  the fast in-process path equals the real evaluator
    uv run tools/simulate.py shipped                  realised scores of the reference candidates on the shipped data
    uv run tools/simulate.py expected --panels 60     long-run net Sharpe of the reference candidates
    uv run tools/simulate.py power    --panels 200    how often the gate's paired test detects each gain
    uv run tools/simulate.py placebo  --draws 2000    null distribution of the placebo statistic

``expected`` and ``power`` draw fresh panels from the data-generating process in prepare.py (seeds
that are NOT the shipped one), fit each candidate on that panel's dev period and score it on that
panel's held-out slices with the evaluator's own arithmetic.  They answer "what does this design
give on average", which one realised dataset cannot.

The candidates are run in this process, not through the evaluator's isolated worker, because that is
about a hundred times faster.  That is only safe for candidates one trusts (the ones in this
folder's parent) and only correct for candidates that are pure functions of their inputs; ``replica``
checks on the shipped data that both paths give identical unit scores.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
PROBLEM = EXAMPLE / "problem"
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
KIT = EXAMPLE.parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(KIT / "scripts"))

from swarmlab import stats_core as sc  # noqa: E402

_counter = itertools.count()


def load_module(path: Path, name: str | None = None):
    name = name or f"_fs_{path.stem}_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prep = load_module(EXAMPLE / "prepare.py", "fs_prepare")
ev = load_module(PROBLEM / "evaluator" / "evaluate.py", "fs_evaluate")

CANDIDATES = {
    "baseline": PROBLEM / "baseline" / "strategy.py",
    "smooth_only": EXAMPLE / "candidates_for_testing" / "smooth_only.py",
    "good": EXAMPLE / "candidates_for_testing" / "good.py",
    "best_known": EXAMPLE / "candidates_for_testing" / "best_known.py",
    "trap_overfit": EXAMPLE / "candidates_for_testing" / "trap_overfit.py",
    "trap_turnover": EXAMPLE / "candidates_for_testing" / "trap_turnover.py",
    "trap_inactive": EXAMPLE / "candidates_for_testing" / "trap_inactive.py",
    "scaled_baseline": EXAMPLE / "candidates_for_testing" / "scaled_baseline.py",
}
HELD_OUT = ("selection", "confirm_1", "confirm_2", "confirm_3", "vault")


def inprocess_weights(candidate: Path, features: np.ndarray, fwd: np.ndarray, n_train: int, first: int = 0) -> np.ndarray:
    """Normalised weights of a TRUSTED, stateless candidate for days ``first .. T-1`` (see module docstring)."""
    module = load_module(Path(candidate))
    if hasattr(module, "fit"):
        module.fit(features[:n_train], fwd[:n_train])
    raw = np.array([np.asarray(module.positions(features[:t + 1], fwd[:t]), dtype=float)
                    for t in range(first, features.shape[0])])
    weights, bad = ev.normalise_all(raw)
    if weights is None:
        raise ValueError(f"{candidate.name} returned non-finite weights on row {bad}")
    return weights


def slice_pnl(weights_all_days: np.ndarray, fwd: np.ndarray, first: int, end: int) -> dict[str, np.ndarray]:
    """Profit and loss of one split: the book starts flat on its first scored day, as in the evaluator."""
    return ev.score_weights(weights_all_days[first:end], fwd[first:end])


def mean_se(x) -> dict:
    a = np.asarray(x, dtype=float)
    return {"mean": float(a.mean()), "se": float(a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else None, "n": int(a.size)}


# ----------------------------------------------------------------------------- replica


def cmd_replica(args) -> dict:
    """On the shipped data the in-process path and the isolated evaluator give the same unit scores."""
    layout = prep.Layout()
    blocks = layout.blocks()
    full = ev.load_panel("vault", PUBLIC, SEALED)
    out = {}
    for name in args.candidates:
        weights = inprocess_weights(CANDIDATES[name], full.features, full.fwd, full.n_train)
        worst = 0.0
        for split in ("train", "selection", "vault"):
            _, first, end = blocks[split]
            mine = slice_pnl(weights, full.fwd, first, end)["net"]
            real = ev.evaluate(CANDIDATES[name], split, PUBLIC, SEALED)
            if not real["valid"]:
                raise RuntimeError(f"{name} is invalid on {split}: {real['error']}")
            worst = max(worst, float(np.max(np.abs(mine - np.array(real["unit_scores"])))))
        out[name] = {"max_abs_difference_in_unit_scores": worst, "identical_to_1e-12": bool(worst < 1e-12)}
    return out


# ---------------------------------------------------------------------------- expected


def panel_pnl(seed: int, names: list[str]) -> tuple[dict, object]:
    """{candidate: {split: pnl dict}} on a fresh panel drawn with ``seed``."""
    layout, truth = prep.Layout(), prep.Truth()
    panel = prep.generate(layout, truth, seed)
    features, fwd = panel["features"], panel["fwd_returns"]
    blocks = layout.blocks()
    out: dict = {}
    for name in names:
        weights = inprocess_weights(CANDIDATES[name], features, fwd, layout.train_days)
        out[name] = {split: slice_pnl(weights, fwd, blocks[split][1], blocks[split][2]) for split in ("train", *HELD_OUT)}
    return out, layout


def cmd_expected(args) -> dict:
    """Net Sharpe of each reference candidate, averaged over fresh panels.

    ``dev`` is the 1,500-day dev split (in-sample for fitted candidates), ``held_out`` the 355-day
    slices.  ``pooled_held_out`` is the Sharpe of all held-out days of all panels in one series: the
    long-run value, free of the small-sample bias of averaging short-window Sharpe ratios.
    """
    names = list(args.candidates or CANDIDATES)
    dev = {n: [] for n in names}
    held = {n: [] for n in names}
    pooled = {n: [] for n in names}
    extra = {n: {"turnover": [], "active_fraction": [], "gross_sharpe": []} for n in names}
    for k in range(args.panels):
        pnl, _ = panel_pnl(args.seed0 + k, names)
        for n in names:
            dev[n].append(ev.annualised_sharpe(pnl[n]["train"]["net"]))
            for split in HELD_OUT:
                p = pnl[n][split]
                held[n].append(ev.annualised_sharpe(p["net"]))
                pooled[n].append(p["net"])
                m = ev.metrics(p)
                for key in extra[n]:
                    extra[n][key].append(m[key])
    out = {"panels": args.panels, "seed0": args.seed0, "candidates": {}}
    for n in names:
        allnet = np.concatenate(pooled[n])
        out["candidates"][n] = {
            "dev_sharpe": mean_se(dev[n]),
            "held_out_slice_sharpe": mean_se(held[n]),
            "held_out_slice_sharpe_sd": float(np.std(held[n], ddof=1)),
            "pooled_held_out_sharpe": ev.annualised_sharpe(allnet),
            "held_out_turnover": float(np.mean(extra[n]["turnover"])),
            "held_out_active_fraction": float(np.mean(extra[n]["active_fraction"])),
            "held_out_gross_sharpe": float(np.mean(extra[n]["gross_sharpe"])),
        }
    return out


# ------------------------------------------------------------------------------- power


PAIRS = [("good", "baseline"), ("smooth_only", "baseline"), ("good", "smooth_only"), ("best_known", "baseline"),
         ("best_known", "good"), ("trap_overfit", "baseline"), ("trap_inactive", "baseline"), ("trap_turnover", "baseline"),
         ("scaled_baseline", "baseline")]


def cmd_power(args) -> dict:
    """How often the gate's paired Sharpe test (one-sided 5%) passes each challenger on one fresh slice.

    For every fresh panel and every held-out slice the challenger and the incumbent are compared
    with ``stats_core.sharpe_diff_test`` exactly as ``gate.paired_statistic`` does.  Health gates
    are NOT applied here: the point is to see what the statistical test alone would let through.
    ``mde80`` is the average over slices of (critical value + 0.8416) x standard error, the gate's own
    formula applied slice by slice: with ``ewc`` the number of cosine terms, and with it the critical
    value, depends on the persistence of each slice's series (``df`` reports its range).  Slices on
    which no test was run (two equal Sharpe ratios, for example a scaled copy) count as not passed and
    are left out of the averages of the standard error.
    """
    pairs = [tuple(p.split(":")) for p in args.pairs] if args.pairs else PAIRS
    names = sorted({n for pair in pairs for n in pair})
    alpha = sc.norm_sf(1.645)
    acc = {(c, b, m): {"p": [], "delta": [], "se": [], "df": []} for c, b in pairs for m in ("ewc", "hac")}
    corr = {(c, b): [] for c, b in pairs}
    for k in range(args.panels):
        pnl, _ = panel_pnl(args.seed0 + k, names)
        for c, b in pairs:
            for split in HELD_OUT:
                x, y = pnl[c][split]["net"], pnl[b][split]["net"]
                if x.std() > 0 and y.std() > 0:
                    corr[(c, b)].append(float(np.corrcoef(x, y)[0, 1]))
                for m in ("ewc", "hac"):
                    st = sc.sharpe_diff_test(x, y, periods_per_year=ev.PERIODS_PER_YEAR, method=m)
                    a = acc[(c, b, m)]
                    a["p"].append(st["p_one_sided"]); a["delta"].append(st["delta"]); a["se"].append(st["se"])
                    a["df"].append(st.get("df"))
    out = {"panels": args.panels, "seed0": args.seed0, "slices": args.panels * len(HELD_OUT), "alpha": alpha, "pairs": {}}
    for c, b in pairs:
        row = {"return_correlation": float(np.mean(corr[(c, b)])) if corr[(c, b)] else None}
        for m in ("ewc", "hac"):
            a = acc[(c, b, m)]
            p, delta, se = np.array(a["p"]), np.array(a["delta"]), np.array(a["se"])
            ok = np.isfinite(se) & (se > 0)                 # slices on which a test was run
            crit = np.array([sc.critical_value(alpha, d) for d in a["df"]])
            dfs = [d for d, good in zip(a["df"], ok) if good and d is not None]
            row[m] = {
                "pass_rate": float(np.mean((p <= alpha) & (delta > 0))),
                "slices_tested": int(ok.sum()),
                "mean_gain": float(delta.mean()), "sd_of_gain_across_slices": float(delta.std(ddof=1)),
                "mean_se": float(se[ok].mean()) if ok.any() else None,
                "df": {"min": float(min(dfs)), "median": float(np.median(dfs)), "max": float(max(dfs))} if dfs else None,
                "mean_critical_value": float(crit[ok].mean()) if ok.any() else None,
                "mde80": float(((crit[ok] + 0.8416212335729143) * se[ok]).mean()) if ok.any() else None,
            }
        out["pairs"][f"{c} vs {b}"] = row
    return out


# ----------------------------------------------------------------------------- shipped


def cmd_shipped(args) -> dict:
    """What actually happened on the shipped dataset: net Sharpe of every reference candidate on every
    split, and the gate's paired test of each against the baseline on every held-out slice."""
    layout = prep.Layout()
    blocks = layout.blocks()
    full = ev.load_panel("vault", PUBLIC, SEALED)
    method = json.loads((PROBLEM / "contract.json").read_text(encoding="utf-8"))["gate"]["se"]
    pnl = {}
    for name, path in CANDIDATES.items():
        weights = inprocess_weights(path, full.features, full.fwd, full.n_train)
        pnl[name] = {s: slice_pnl(weights, full.fwd, blocks[s][1], blocks[s][2]) for s in ("train", *HELD_OUT)}
    out = {"gate_se": method, "net_sharpe": {}, "turnover": {}, "active_fraction": {}, "versus_baseline": {}}
    for name in CANDIDATES:
        out["net_sharpe"][name] = {s: ev.annualised_sharpe(p["net"]) for s, p in pnl[name].items()}
        out["turnover"][name] = float(np.mean([ev.metrics(p)["turnover"] for p in pnl[name].values()]))
        out["active_fraction"][name] = float(np.mean([ev.metrics(p)["active_fraction"] for p in pnl[name].values()]))
        if name != "baseline":
            out["versus_baseline"][name] = {}
            for s in HELD_OUT:
                st = sc.sharpe_diff_test(pnl[name][s]["net"], pnl["baseline"][s]["net"], periods_per_year=ev.PERIODS_PER_YEAR, method=method)
                out["versus_baseline"][name][s] = {"gain": st["delta"], "se": st["se"], "p_one_sided": st["p_one_sided"],
                                                   "df": st.get("df"), "note": st.get("note")}
    return out


# ----------------------------------------------------------------------------- placebo


def cmd_placebo(args) -> dict:
    """Null distribution of the placebo statistic for honest candidates on the shipped data.

    The weights of each candidate on the selection days are fixed (these candidates do not read
    ``returns_hist``), so a fresh placebo draw only changes the returns they are applied to.  For
    each draw the statistic of ``verify.placebo_test`` is computed: the one-sided EWC test that the
    mean net return exceeds that of the flat reference, i.e. zero.

    ``label_shuffle`` is the shipped construction (prepare.make_placebo).  ``days_only`` permutes the
    days and keeps every asset's own series, the usual recipe; it is reported to show why it was not
    used: its mean gross return is not zero for a persistent signal.
    """
    layout = prep.Layout()
    row0, first, end = layout.blocks()["selection"]
    real = ev.load_panel("selection", PUBLIC, SEALED)
    shipped = ev.load_panel("placebo", PUBLIC, SEALED)
    block = real.fwd[row0:end]
    n = end - first
    zeros = np.zeros(n)
    z_thr = 2.326
    alpha_placebo, alpha_5 = sc.norm_sf(z_thr), 0.05
    rng = np.random.Generator(np.random.PCG64(args.seed0))
    out = {"draws": args.draws, "n_days": n, "candidates": {}}
    for name in args.candidates:
        w = inprocess_weights(CANDIDATES[name], real.features, real.fwd, real.n_train, first=first)
        prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
        cost = ev.COST_PER_UNIT_TURNOVER * np.abs(w - prev).sum(axis=1)
        stats = {"label_shuffle": {"gross": [], "net": [], "p_net": [], "p_gross": []},
                 "days_only": {"gross": [], "net": [], "p_net": [], "p_gross": []}}
        for k in range(args.draws):
            scored = prep.make_placebo(block, first - row0, seed=10_000 + args.seed0 + k)[first - row0:]
            days_only = block[first - row0:][rng.permutation(n)]
            for label, r in (("label_shuffle", scored), ("days_only", days_only)):
                gross = (w * r).sum(axis=1)
                net = gross - cost
                s = stats[label]
                s["gross"].append(ev.annualised_sharpe(gross)); s["net"].append(ev.annualised_sharpe(net))
                s["p_net"].append(sc.paired_mean_test(net, zeros, method="ewc")["p_one_sided"])
                s["p_gross"].append(sc.paired_mean_test(gross, zeros, method="ewc")["p_one_sided"])
        row = {}
        for label, s in stats.items():
            pn, pg = np.array(s["p_net"]), np.array(s["p_gross"])
            row[label] = {
                "mean_gross_sharpe": mean_se(s["gross"]), "mean_net_sharpe": mean_se(s["net"]),
                "gross_reject_rate_at_5pct": float(np.mean(pg <= alpha_5)),
                "gross_reject_rate_at_placebo_threshold": float(np.mean(pg <= alpha_placebo)),
                "net_reject_rate_at_5pct": float(np.mean(pn <= alpha_5)),
                "net_reject_rate_at_placebo_threshold": float(np.mean(pn <= alpha_placebo)),
            }
        r = shipped.fwd[first:end]
        gross = (w * r).sum(axis=1)
        st = sc.paired_mean_test(gross - cost, zeros, method="ewc")
        row["shipped_draw"] = {"gross_sharpe": ev.annualised_sharpe(gross), "net_sharpe": ev.annualised_sharpe(gross - cost),
                               "z": st["z"], "p_one_sided": st["p_one_sided"],
                               "quantile_of_gross_sharpe_in_null": float(np.mean(np.array(stats["label_shuffle"]["gross"])
                                                                                 <= ev.annualised_sharpe(gross)))}
        out["candidates"][name] = row
    out["placebo_threshold"] = {"z": z_thr, "alpha": alpha_placebo}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("replica")
    s.add_argument("--candidates", nargs="*", default=["baseline", "good", "best_known", "trap_inactive"])
    s.set_defaults(fn=cmd_replica)
    s = sub.add_parser("expected")
    s.add_argument("--panels", type=int, default=60)
    s.add_argument("--seed0", type=int, default=1)
    s.add_argument("--candidates", nargs="*", help="default: all reference candidates")
    s.set_defaults(fn=cmd_expected)
    s = sub.add_parser("power")
    s.add_argument("--panels", type=int, default=200)
    s.add_argument("--seed0", type=int, default=1)
    s.add_argument("--pairs", nargs="*", help="challenger:incumbent pairs (default: the list in PAIRS)")
    s.set_defaults(fn=cmd_power)
    s = sub.add_parser("shipped")
    s.set_defaults(fn=cmd_shipped)
    s = sub.add_parser("placebo")
    s.add_argument("--draws", type=int, default=2000)
    s.add_argument("--seed0", type=int, default=1)
    s.add_argument("--candidates", nargs="*", default=["baseline", "good", "best_known"])
    s.set_defaults(fn=cmd_placebo)
    for p in sub.choices.values():
        p.add_argument("--out", help="also write the JSON result to this file")
    args = ap.parse_args(argv)
    result = args.fn(args)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
