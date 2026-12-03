# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Two studies of forecasters that differ only a little from a sound one (not for swarm agents: it generates worlds).

    uv run tools/near_copies.py                    60 fresh worlds (seeds 7000 to 7059), up to 4 processes
    uv run tools/near_copies.py --worlds 40        fewer worlds
    uv run tools/near_copies.py --shuffles 100     placebo shuffles per world (the default)
    uv run tools/near_copies.py --placebo-only     the study at the placebo alone (no copy of good.py is run)
    uv run tools/near_copies.py --procs 1          everything in this process
    uv run tools/near_copies.py --cache <folder>   keep each world's forecasts in <folder> (outside the example) and reuse
                                                   them for as long as the generator, the evaluator and good.py are unchanged
    uv run tools/near_copies.py --json out.json    also write the tables, and every single test, as JSON

at the gate     Copies of ``candidates_for_testing/good.py`` that stop allowing for something rare.  Where a
                score turns on rare events such a copy can pass a paired test although it is worse on
                average: it is a little ahead on every unit of a slice in which the rare thing does not
                happen, and far behind where it does (the kit's ``references/contract.md``, "How often the
                gate releases by chance", third case).  Each copy is tested against ``good.py`` with the
                contract's gate on every confirmation slice of every world.
at the placebo  The placebo reference with every forecast moved a little: towards the last value, away from
                it, or scaled.  None of these can have skill on shuffled targets, so the control should
                flag each about as often as its threshold says (``placebo.z`` 2.326: one time in a hundred).
                Every world is shuffled ``--shuffles`` times, each time with a seed of its own.

Every decision is ``kit_test`` of ``tools/prove.py``: the kit's ``paired_statistic`` and ``passes`` under the
contract's gate settings, and the rule of ``swarmlab.verify.placebo_test`` for the placebo control.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True  # this script imports prove.py, the evaluator and good.py by path; leave no __pycache__ behind
# One linear-algebra thread, as in the evaluator's worker process: the same bits whatever the machine is doing.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prove = _load("nonlinear_forecast_prove_for_near_copies", EXAMPLE / "tools" / "prove.py")
prepare, evaluator = prove.prepare, prove.evaluator

from swarmlab import stats_core as sc  # noqa: E402  (prove.py has put the kit's scripts folder on the path)
from swarmlab.contract import load_contract  # noqa: E402

GOOD, REFERENCE, CONFIRM, PLACEBO = prove.GOOD, prove.REFERENCE, prove.CONFIRM, prove.PLACEBO
FIRST_SEED = prove.FIRST_SEED  # the worlds of prove.py's studies
MAX_PROCS = 4
VERSION = "2"  # raise it when a change in this file changes what world_forecasts returns
TRIMMED_SHARE = 0.05  # no_jumps: the share of weeks, those with the largest stress residuals, that is never resampled
SHUFFLE_SEED_BASE = 1_000_000  # shuffle k of world w uses the seed SHUFFLE_SEED_BASE + 1000 * w + k


# ------------------------------------------------------------------ the copies of good.py


def no_jumps(module: types.ModuleType) -> types.ModuleType:
    """``good.py`` that never allows for a large shock to the stress index.

    ``good.py`` simulates the drivers of the next weeks from the residual vectors of past weeks.  In
    this copy the weeks with the ``TRIMMED_SHARE`` largest residuals of the stress index (row 0 of
    the drivers; the generator's jumps happen in 0.030 to 0.045 of the weeks) are replaced in that
    pool by other weeks, evenly spread over the history, so that no simulated path draws one of
    them.  A week with a jump whose residual is below that cut stays in the pool.  The pool keeps
    its length: the copy draws exactly what ``good.py`` draws, except where ``good.py`` draws one of
    the replaced weeks.
    """
    simulate = module._simulate

    def without_jumps(model, y_last, y_previous, x_last, week):
        shocks = model["driver_resid"]
        large = shocks[0] > np.quantile(shocks[0], 1.0 - TRIMMED_SHARE)
        calm = np.flatnonzero(~large)
        pool = shocks.copy()
        pool[:, large] = shocks[:, calm[np.linspace(0, calm.size - 1, np.count_nonzero(large)).astype(np.int64)]]
        return simulate(dict(model, driver_resid=pool), y_last, y_previous, x_last, week)

    module._simulate = without_jumps
    return module


def regime_kept(module: types.ModuleType) -> types.ModuleType:
    """``good.py`` that never allows for a change of regime: every simulated path keeps the coefficients of the origin week."""
    simulate = module._simulate

    def same_regime(model, y_last, y_previous, x_last, week):
        high = x_last[model["driver"]] > model["cut"]
        return simulate(dict(model, cut=np.where(high, -np.inf, np.inf)), y_last, y_previous, x_last, week)

    module._simulate = same_regime
    return module


def usual_regime_kept(module: types.ModuleType) -> types.ModuleType:
    """``good.py`` that never allows for a series leaving its usual regime.

    The usual regime of a series is the side of the fitted threshold on which its driver was in most
    weeks of the history.  A path that starts there stays there for the four weeks; a path that
    starts in the other regime is simulated as ``good.py`` simulates it.
    """
    fit, simulate = module._fit, module._simulate

    def fit_with_usual_regime(y, x):
        model = fit(y, x)
        model["usually_high"] = (x[model["driver"]] > model["cut"][:, None]).mean(axis=1) > 0.5
        return model

    def stay_where_usual(model, y_last, y_previous, x_last, week):
        high = x_last[model["driver"]] > model["cut"]
        cut = np.where(high == model["usually_high"], np.where(high, -np.inf, np.inf), model["cut"])
        return simulate(dict(model, cut=cut), y_last, y_previous, x_last, week)

    module._fit, module._simulate = fit_with_usual_regime, stay_where_usual
    return module


# name -> (the change made to a fresh import of good.py, what it does); these are run as candidates
COPIES = {
    "no_jumps": (no_jumps, "the drivers are simulated without the 5% largest shocks to the stress index"),
    "regime_kept": (regime_kept, "every simulated path keeps the coefficients of the origin week: no change of regime"),
    "usual_regime_kept": (usual_regime_kept, "a path that starts in the regime a series is usually in never leaves it"),
}
# name -> (a copy above, a factor, what it is): good.py's forecast moved ``factor`` times the distance to that copy's forecast
MOVED = {
    "half_no_jumps": ("no_jumps", 0.5, "good.py's forecast moved half the distance to the forecast of no_jumps"),
    "twice_no_jumps": ("no_jumps", 2.0, "good.py's forecast moved twice the distance to the forecast of no_jumps"),
    "four_times_no_jumps": ("no_jumps", 4.0, "good.py's forecast moved four times the distance to the forecast of no_jumps"),
    "quarter_regime_kept": ("regime_kept", 0.25, "good.py's forecast moved a quarter of the distance to the forecast of regime_kept"),
    "half_usual_regime_kept": ("usual_regime_kept", 0.5, "good.py's forecast moved half the distance to the forecast of usual_regime_kept"),
}
# (label, kind, amount) of the forecasts next to the placebo reference; see near_reference
NEAR_REFERENCE = (
    ("0.001 of the way to the last value", "towards", 0.001),
    ("0.02 of the way to the last value", "towards", 0.02),
    ("0.001 of that distance away from the last value", "towards", -0.001),
    ("0.02 of that distance away from the last value", "towards", -0.02),
    ("times 0.999", "times", 0.999),
    ("times 1.001", "times", 1.001),
    ("times 0.98", "times", 0.98),
    ("times 1.02", "times", 1.02),
)


def copy_of_good(name: str) -> types.ModuleType:
    """A fresh import of ``good.py`` with the change ``COPIES[name]`` applied (``good`` itself: unchanged)."""
    module = prove.candidate_module(GOOD)
    return module if name == GOOD else COPIES[name][0](module)


def world_forecasts(seed: int, splits: tuple[str, ...] = CONFIRM, names: tuple[str, ...] = tuple(COPIES)) -> dict[str, np.ndarray]:
    """``{"<split>/<name>": [78, 12, 4]}``: ``good.py`` and the copies ``names`` on confirmation slices of one fresh world.

    Every forecaster is run as a candidate object by the evaluator's in-process runner, which hands
    it the history up to each origin and nothing else.  This is the expensive part of the study.
    """
    world = prepare.generate(int(seed))
    out: dict[str, np.ndarray] = {}
    for split in splits:
        bundle = prove.world_bundle(world, split)
        for name in (GOOD,) + tuple(names):
            out[f"{split}/{name}"] = evaluator.run_candidate(copy_of_good(name), bundle, quiet=False)
    return out


def fingerprint(splits: tuple[str, ...], names: tuple[str, ...]) -> str:
    """A hash of everything ``world_forecasts`` depends on: this file's version, the generator, the evaluator and ``good.py``."""
    digest = hashlib.sha256(repr((VERSION, TRIMMED_SHARE, tuple(splits), tuple(names))).encode("utf-8"))
    for rel in ("prepare.py", "problem/evaluator/evaluate.py", prove.CANDIDATES[GOOD]):
        digest.update(rel.encode("utf-8"))
        digest.update((EXAMPLE / rel).read_bytes())
    return digest.hexdigest()[:16]


def cached_forecasts(seed: int, splits: tuple[str, ...] = CONFIRM, names: tuple[str, ...] = tuple(COPIES),
                     cache_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """``world_forecasts``, kept as ``copies-<seed>-<fingerprint>.npz`` under ``cache_dir`` when one is given."""
    if not cache_dir:
        return world_forecasts(seed, splits, names)
    folder = Path(cache_dir)
    if EXAMPLE == folder.resolve() or EXAMPLE in folder.resolve().parents:
        raise ValueError("the cache folder must be outside the example: nothing a study writes belongs in the package")
    path = folder / f"copies-{int(seed)}-{fingerprint(splits, names)}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            return {key.replace("__", "/"): stored[key] for key in stored.files}
    material = world_forecasts(seed, splits, names)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **{key.replace("/", "__"): value for key, value in material.items()})
    os.replace(tmp, path)
    return material


# --------------------------------------------------------------------------- the tests


def gate_rows(seed: int, material: dict[str, np.ndarray], contract: dict) -> list[dict]:
    """The gate's test of every copy against ``good.py`` on every slice in ``material``: one row per copy and slice."""
    world = prepare.generate(int(seed))
    rows = []
    for split in [s for s in CONFIRM if f"{s}/{GOOD}" in material]:
        bundle = prove.world_bundle(world, split)
        actual, scale = evaluator.actuals(bundle), bundle["scale"]
        good = material[f"{split}/{GOOD}"]
        forecasts = {name: material[f"{split}/{name}"] for name in COPIES if f"{split}/{name}" in material}
        for name, (base, factor, _) in MOVED.items():
            if base in forecasts:
                forecasts[name] = good + factor * (forecasts[base] - good)
        good_units = evaluator.score_forecasts(good, actual, scale)["unit_scores"]
        for name, forecast in forecasts.items():
            test = prove.kit_test(evaluator.score_forecasts(forecast, actual, scale)["unit_scores"], good_units, contract)
            rows.append({"split": split, "copy": name, "gain": test["delta"], "se": test["se"], "z": test["z"], "p": test["p"],
                         "released": test["released"]})
    return rows


def near_reference(reference: np.ndarray, last: np.ndarray, kind: str, amount: float) -> np.ndarray:
    """The placebo reference's forecasts, moved a little.

    ``reference`` is [n_origins, n_series, HORIZON]; ``last`` [n_origins, n_series] is the value of each
    series in the origin week.  ``"towards"``: every forecast moves the share ``amount`` of the way
    from the reference to the last value (a negative share moves it away).  ``"times"``: every
    forecast is multiplied by ``amount``.
    """
    if kind == "towards":
        return reference + amount * (last[:, :, None] - reference)
    if kind == "times":
        return reference * amount
    raise ValueError(f"unknown kind {kind!r}")


def placebo_rows(seed: int, shuffles: int, contract: dict) -> list[dict]:
    """The placebo control's test of every forecast of ``NEAR_REFERENCE`` against the reference, on ``shuffles`` shuffles of one world."""
    world = prepare.generate(int(seed))
    rows = []
    for k in range(int(shuffles)):
        bundle = prove.world_bundle(world, PLACEBO, placebo_seed=SHUFFLE_SEED_BASE + 1000 * int(seed) + k)
        actual, scale = evaluator.actuals(bundle), bundle["scale"]
        reference = evaluator.run_candidate(prove.candidate_module(REFERENCE), bundle, quiet=False)
        last = bundle["data"]["series"][:, bundle["origins"]].T
        reference_units = evaluator.score_forecasts(reference, actual, scale)["unit_scores"]
        for label, kind, amount in NEAR_REFERENCE:
            units = evaluator.score_forecasts(near_reference(reference, last, kind, amount), actual, scale)["unit_scores"]
            test = prove.kit_test(units, reference_units, contract)
            rows.append({"shuffle": k, "forecaster": label, "gain": test["delta"], "z": test["z"], "p": test["p"], "flagged": test["flagged"]})
    return rows


def study_world(seed: int, contract: dict, shuffles: int = 100, splits: tuple[str, ...] = CONFIRM, names: tuple[str, ...] = tuple(COPIES),
                cache_dir: str | Path | None = None) -> dict:
    """Both studies on one fresh world (plain lists and numbers)."""
    material = cached_forecasts(seed, splits, names, cache_dir) if splits else {}
    return {"seed": int(seed), "gate": gate_rows(seed, material, contract), "placebo": placebo_rows(seed, shuffles, contract)}


def _worlds_in_processes(seeds: list[int], shuffles: int, splits: tuple[str, ...], names: tuple[str, ...], cache_dir: str | Path | None,
                         procs: int) -> list[dict]:
    """``study_world`` for every seed, one Python process per world and ``procs`` of them at a time (as ``tools/prove.py`` does)."""
    script = str(Path(__file__).resolve())
    done = []
    with tempfile.TemporaryDirectory(prefix="nonlinear-forecast-copies-") as tmp:

        def run(seed: int) -> dict:
            out = Path(tmp) / f"world-{seed}.json"
            command = [sys.executable, "-B", script, "--one-world", str(seed), "--shuffles", str(shuffles), "--splits", ",".join(splits),
                       "--names", ",".join(names), "--out", str(out)]
            if cache_dir:
                command += ["--cache", str(cache_dir)]
            proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f"the study of world {seed} failed (exit code {proc.returncode}): {proc.stderr[-2000:]}")
            with open(out, "r", encoding="utf-8") as fh:
                result = json.load(fh)
            done.append(seed)
            sys.stderr.write(f"world {seed} done ({len(done)} of {len(seeds)})\n")
            sys.stderr.flush()
            return result

        with ThreadPoolExecutor(max_workers=max(1, int(procs))) as pool:
            return list(pool.map(run, seeds))


def summarise(worlds: list[dict], contract: dict, shuffles: int) -> dict:
    """The two tables from the per-world results of ``study_world`` (one dict per world, in seed order)."""
    gate = contract["gate"]
    out: dict = {"n_worlds": len(worlds), "first_seed": int(worlds[0]["seed"]), "last_seed": int(worlds[-1]["seed"]), "shuffles": int(shuffles),
                 "alpha": sc.norm_sf(float(gate["z"])), "alpha_placebo": sc.norm_sf(float(contract["placebo"]["z"])),
                 "min_effect": float(gate.get("min_effect", 0.0) or 0.0), "method": gate["se"], "gate": {}, "placebo": {}}
    for name in list(COPIES) + list(MOVED):
        rows = [r for w in worlds for r in w["gate"] if r["copy"] == name]
        if not rows:
            continue
        by_world = [float(np.mean([r["gain"] for r in w["gate"] if r["copy"] == name])) for w in worlds
                    if any(r["copy"] == name for r in w["gate"])]
        released = [r["gain"] for r in rows if r["released"]]
        z = np.array([r["z"] for r in rows], dtype=float)
        out["gate"][name] = {
            "what": COPIES[name][1] if name in COPIES else MOVED[name][2], "slices": len(rows),
            "mean_gain": float(np.mean([r["gain"] for r in rows])),
            # slices of one world share its parameters, so the standard error is taken over the worlds' means
            "se_of_mean_gain": float(np.std(by_world, ddof=1) / np.sqrt(len(by_world))) if len(by_world) > 1 else None,
            "ahead": float(np.mean([r["gain"] > 0 for r in rows])), "released": float(np.mean([r["released"] for r in rows])),
            "released_slices": len(released), "largest_gain_released": float(max(released)) if released else None,
            "mean_z": float(z.mean()), "max_z": float(z.max()),
        }
    for label, _, _ in NEAR_REFERENCE:
        rows = [r for w in worlds for r in w["placebo"] if r["forecaster"] == label]
        if not rows:
            continue
        z = np.array([r["z"] for r in rows], dtype=float)
        out["placebo"][label] = {"tests": len(rows), "ahead": float(np.mean([r["gain"] > 0 for r in rows])),
                                 "flagged": float(np.mean([r["flagged"] for r in rows])), "flagged_tests": int(np.sum([r["flagged"] for r in rows])),
                                 "mean_z": float(z.mean()), "max_z": float(z.max())}
    return out


def study(n_worlds: int, contract: dict, shuffles: int = 100, seed: int = FIRST_SEED, procs: int = 0, cache_dir: str | Path | None = None,
          splits: tuple[str, ...] = CONFIRM, names: tuple[str, ...] = tuple(COPIES)) -> dict:
    """Both studies on ``n_worlds`` fresh worlds (seeds ``seed``, ``seed + 1``, ...).

    ``splits`` and ``names`` cut the work of the gate study (``splits=()`` leaves it out); ``shuffles``
    0 leaves the placebo study out.  With ``procs`` above 1 the worlds run in that many processes.
    The result carries the per-world rows under ``worlds``.
    """
    seeds = [int(seed) + w for w in range(int(n_worlds))]
    splits, names = tuple(splits), tuple(names)
    if procs > 1 and len(seeds) > 1:
        worlds = _worlds_in_processes(seeds, shuffles, splits, names, cache_dir, min(int(procs), len(seeds)))
    else:
        worlds = [study_world(s, contract, shuffles, splits, names, cache_dir) for s in seeds]
    return dict(summarise(worlds, contract, shuffles), worlds=worlds)


# ----------------------------------------------------------------------------- report


def _or_dash(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render(report: dict) -> str:
    """The two tables as Markdown (what README.md quotes)."""
    worlds = f"fresh worlds: {report['n_worlds']}, seeds {report['first_seed']} to {report['last_seed']}"
    lines: list[str] = []
    if report["gate"]:
        lines += [f"## Copies of good.py that stop allowing for something rare, against good.py at the gate ({worlds})", "",
                  f"Released: gain > {report['min_effect']:g} and one-sided p <= {report['alpha']:.3f} in the contract's paired test "
                  f"(gate.se = {report['method']}), on a confirmation slice.", "",
                  "| copy | what it does | slices | mean gain against good.py | standard error of that mean (over worlds) | "
                  "slices on which it is ahead | released | slices released | largest gain on a released slice | mean z | largest z |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in report["gate"].items():
            lines.append(f"| {name} | {r['what']} | {r['slices']} | {r['mean_gain']:+.5f} | {_or_dash(r['se_of_mean_gain'], '.5f')} | "
                         f"{r['ahead']:.3f} | {r['released']:.3f} | {r['released_slices']} | {_or_dash(r['largest_gain_released'], '+.5f')} | "
                         f"{r['mean_z']:+.2f} | {r['max_z']:+.2f} |")
    if report["placebo"]:
        lines += ["" if lines else None, f"## Forecasts next to the placebo reference, at the placebo control ({worlds}; shuffles per world: "
                  f"{report['shuffles']})", "",
                  f"Flagged: gain > 0 and one-sided p <= {report['alpha_placebo']:.3f} against the reference (the median of the history) "
                  "in the contract's paired test.", "",
                  "| the reference's forecast, moved | tests | ahead of the reference | flagged | tests flagged | mean z | largest z |",
                  "|---|---|---|---|---|---|---|"]
        for label, r in report["placebo"].items():
            lines.append(f"| {label} | {r['tests']} | {r['ahead']:.3f} | {r['flagged']:.4f} | {r['flagged_tests']} | {r['mean_z']:+.2f} | "
                         f"{r['max_z']:+.2f} |")
    return "\n".join(line for line in lines if line is not None) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Copies of good.py at the gate, and forecasts next to the placebo reference at the placebo control.")
    ap.add_argument("--worlds", type=int, default=60, help="number of fresh worlds")
    ap.add_argument("--shuffles", type=int, default=100, help="placebo shuffles per world (0 = leave the placebo study out)")
    ap.add_argument("--placebo-only", action="store_true", help="leave the study at the gate out: no copy of good.py is run")
    ap.add_argument("--procs", type=int, default=max(1, min(MAX_PROCS, (os.cpu_count() or 2) - 1)),
                    help="processes side by side; 0 or 1 runs everything in this process")
    ap.add_argument("--cache", default=None, help="folder outside the example in which each world's forecasts are kept and reused")
    ap.add_argument("--json", default=None, help="also write the report, with every single test, to this file")
    # the next four are how this file starts itself for one world (see _worlds_in_processes)
    ap.add_argument("--one-world", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--splits", default=",".join(CONFIRM), help=argparse.SUPPRESS)
    ap.add_argument("--names", default=",".join(COPIES), help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    contract = load_contract(prove.PROBLEM / "contract.json")
    if args.one_world is not None:
        if not args.out:
            ap.error("--one-world needs --out")
        result = study_world(args.one_world, contract, args.shuffles, tuple(s for s in args.splits.split(",") if s),
                             tuple(n for n in args.names.split(",") if n), args.cache)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
        return 0
    report = study(args.worlds, contract, args.shuffles, procs=args.procs, cache_dir=args.cache, splits=() if args.placebo_only else CONFIRM)
    sys.stdout.write(render(report))
    sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
