"""`swarm selftest`: is this installation computing the right numbers?

A short list of known-answer checks whose expected values come from published examples, closed
forms or exact enumeration, never from this code.  Run it once after installing the kit and after
any change to the statistics; a release gate is only as trustworthy as these few functions.
"""

from __future__ import annotations

import importlib
import math
import tempfile
from pathlib import Path
from typing import Any, Callable


def _close(a: float, b: float, tol: float) -> bool:
    return a is not None and math.isfinite(a) and abs(a - b) <= tol


def _core_checks() -> list[tuple[str, Callable[[], bool], str]]:
    import numpy as np

    from . import stats_core as sc

    d = [1.2, -0.4, 0.9, 1.5, 0.3, -0.2, 0.8, 1.1, 0.6, 0.7]
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, 400)
    return [
        ("normal quantile 0.975 = 1.959964", lambda: _close(sc.norm_ppf(0.975), 1.959964, 1e-6), "definition"),
        ("Wilcoxon signed-rank: W+ = 51, one-sided p = 7/1024",
         lambda: (lambda w: w["w_plus"] == 51.0 and _close(w["p_one_sided"], 7 / 1024, 1e-12))(sc.wilcoxon_signed_rank(d)),
         "exact enumeration of the 2^10 sign patterns"),
        ("sign-flip test p = 7/1024", lambda: _close(sc.sign_flip_test(d)["p_one_sided"], 7 / 1024, 1e-12), "exact enumeration"),
        ("Holm adjustment of (0.01, 0.04, 0.03) = (0.03, 0.06, 0.06)",
         lambda: all(_close(a, b, 1e-12) for a, b in zip(sc.holm_adjusted([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])), "by hand"),
        ("Benjamini-Hochberg rejects 2 of (0.01, 0.02, 0.2, 0.5) at 0.05",
         lambda: sc.benjamini_hochberg([0.01, 0.02, 0.2, 0.5], 0.05) == [True, True, False, False], "by hand"),
        ("E[max of 10 standard normals] = 1.5388", lambda: _close(sc.expected_max_normal(10), 1.5388, 2e-4), "published order-statistic table"),
        ("E[max of 100 standard normals] = 2.5076", lambda: _close(sc.expected_max_normal(100), 2.5076, 2e-4), "published order-statistic table"),
        ("winner's-curse correction: 2.0 SE at a 1.645 gate is worth 0.308 SE",
         lambda: _close(sc.median_unbiased_gain(2.0, 1.645), 0.308, 2e-3), "truncated-normal median, independent computation"),
        ("slice size: sd 0.25, gain 0.02, z 1.645, power 0.8 -> 967 units",
         lambda: sc.units_needed(0.25, 0.02, 1.645, 0.8) == 967, "closed form"),
        ("alpha-spending: 0.05 at attempts 1 and 2 -> 0.030396, 0.007599",
         lambda: _close(sc.spending_alpha(0.05, 1), 0.030396, 1e-6) and _close(sc.spending_alpha(0.05, 2), 0.007599, 1e-6), "6/(pi^2 r^2)"),
        ("HAC variance with 0 lags equals the plain variance",
         lambda: _close(sc.hac_lrv(x, 0), float(((x - x.mean()) ** 2).mean()), 1e-12), "definition"),
        ("paired mean test of a series against itself has zero gain",
         lambda: sc.paired_mean_test(x, x, "iid")["delta"] == 0.0, "definition"),
        ("Sharpe-difference test is antisymmetric",
         lambda: (lambda a, b: _close(sc.sharpe_diff_test(a, b)["delta"], -sc.sharpe_diff_test(b, a)["delta"], 1e-12))(x, x[::-1] * 0.5 + 0.01),
         "symmetry"),
    ]


def _optional_checks() -> list[tuple[str, Callable[[], bool], str]]:
    out: list[tuple[str, Callable[[], bool], str]] = []
    try:
        sf = importlib.import_module("swarmlab.stats_finance")
        ppy = 250.0

        def dsr_case(n_trials: int, expected: float) -> bool:
            # Bailey & Lopez de Prado (2014) worked example, annualised inputs converted to per-period
            sr = 2.5 / math.sqrt(ppy)
            var_trials = 0.5 / ppy
            res = sf.dsr(sr, 1250, -3.0, 10.0, n_trials, var_trials)
            val = res["dsr"] if isinstance(res, dict) else float(res)
            return _close(val, expected, 2e-3)

        out.append(("Deflated Sharpe Ratio, published example: 100 trials -> 0.9004", lambda: dsr_case(100, 0.9004), "Bailey & Lopez de Prado 2014"))
        out.append(("Deflated Sharpe Ratio, published example: 46 trials -> 0.9505", lambda: dsr_case(46, 0.9505), "Bailey & Lopez de Prado 2014"))
    except Exception as exc:  # module missing or its API differs
        out.append((f"stats_finance not checked ({type(exc).__name__}: {exc})", lambda: True, "skipped"))
    try:
        ov = importlib.import_module("swarmlab.opt_verify")

        def lp_bound() -> bool:
            res = ov.dual_bound_lp([-1, -2], [[1, 1], [1, 3]], [4, 6], [0, 2 / 3], [0, 0], [3, 3], exact=False)
            val = res["bound"] if isinstance(res, dict) else float(res)
            return _close(float(val), -5.0, 1e-9)

        out.append(("any-multiplier LP bound: optimum -5 recovered by multipliers (0, 2/3)", lp_bound, "worked LP example"))
    except Exception as exc:
        out.append((f"opt_verify not checked ({type(exc).__name__}: {exc})", lambda: True, "skipped"))
    try:
        sp = importlib.import_module("swarmlab.stats_predictive")
        import numpy as np

        def crps_at_mean() -> bool:
            # CRPS of N(mu, sigma) evaluated at y = mu is sigma * (sqrt(2) - 1) / sqrt(pi)
            val = float(np.asarray(sp.crps_gaussian(np.array([0.0]), np.array([0.0]), np.array([2.0])))[0])
            return _close(val, 2.0 * (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi), 1e-9)

        out.append(("CRPS of a Gaussian at its mean = sigma (sqrt2 - 1)/sqrt(pi)", crps_at_mean, "closed form"))
    except Exception as exc:
        out.append((f"stats_predictive not checked ({type(exc).__name__}: {exc})", lambda: True, "skipped"))
    return out


def _store_checks() -> list[tuple[str, Callable[[], bool], str]]:
    from .textindex import BM25, tokenize
    from .util import append_record, load_records

    def ids_are_sequential() -> bool:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "store"
            got = [append_record(d, "M", lambda rid: {"id": rid})["id"] for _ in range(5)]
            return got == [f"M{n:06d}" for n in range(1, 6)] and len(load_records(d, "M")) == 5

    def bm25_ranks_relevant_first() -> bool:
        docs = [tokenize(t) for t in ("volatility scaling of momentum", "seasonal naive forecast baseline", "momentum crash risk in volatility")]
        scores = BM25(docs).scores(tokenize("seasonal baseline"))
        return scores[1] > max(scores[0], scores[2]) and scores[0] == 0.0

    return [
        ("append-only store allocates sequential ids", ids_are_sequential, "behaviour"),
        ("BM25 ranks the matching document first and ignores unrelated ones", bm25_ranks_relevant_first, "behaviour"),
    ]


def run(verbose: bool = False) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, fn, source in _core_checks() + _optional_checks() + _store_checks():
        try:
            ok = bool(fn())
            err = None
        except Exception as exc:  # a crash is a failure
            ok, err = False, f"{type(exc).__name__}: {exc}"
        rows.append({"check": name, "ok": ok, "expected_value_from": source, **({"error": err} if err else {})})
    failed = [r for r in rows if not r["ok"]]
    skipped = [r for r in rows if r["expected_value_from"] == "skipped"]
    out: dict[str, Any] = {"ok": not failed, "passed": len(rows) - len(failed) - len(skipped), "failed": len(failed),
                           "skipped": len(skipped), "failures": failed, "skipped_checks": [r["check"] for r in skipped]}
    if verbose:
        out["checks"] = rows
    return out
