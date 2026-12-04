"""A look that was NOT in the pre-registration: the same finalists where history is short.

The pre-registered read-outs score the finalists on confirmation slices, where 1,000 to 2,500 outcomes are already
known and the data settle most of what a model needs.  This scores them on the dev split of fresh worlds: decision
years 5 to 14, walk-forward, from 17 known outcomes at the first quarter to about 370 at the last.  Every finalist
learns from history alone (the two that define ``fit`` do nothing in it), so these are out-of-sample scores.

    uv run --no-project --python 3.12 --with numpy --with scipy python -B dev_readout.py --worlds 96 --jobs 16
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import score_pool as sp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=96)
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    sp.prove()
    from swarmlab.evaluator import candidate_entry
    from swarmlab.paths import RunPaths

    main_report = json.loads((HERE / "readouts.json").read_text(encoding="utf-8"))
    pool = sp.EXPERIMENT / "pool"
    files = {sp.BASE: str(sp.EXAMPLE / "problem" / "baseline" / "candidate.py"),
             sp.GOOD: str(sp.EXAMPLE / "candidates_for_testing" / "good.py")}
    for name, info in main_report["agents"].items():
        if info.get("finalist"):
            files[name] = str(candidate_entry(RunPaths(pool / name), info["finalist"]))
    agents = [n for n in files if n.startswith("agent-")]
    blends = {arm: [sp.agent_name(i) for i in members if sp.agent_name(i) in files] for arm, members in sp.ARMS.items()}
    blends["all twelve"] = list(agents)

    store = HERE / "worlds_dev"
    store.mkdir(exist_ok=True)
    seeds = [args.seed + w for w in range(args.worlds)]
    todo = [s for s in seeds if not sp.world_file(store, s).is_file()]
    started = time.perf_counter()
    if todo:
        n = max(1, min(args.jobs, len(todo)))
        procs = []
        for j in range(n):
            spec = store / f"spec-{j}.json"
            spec.write_text(json.dumps({"seeds": todo[j::n], "files": files, "blends": blends, "dir": str(store), "splits": ["train"]}),
                            encoding="utf-8")
            procs.append(subprocess.Popen([sys.executable, "-B", str(HERE / "score_pool.py"), "--world-worker", str(spec)]))
        while any(p.poll() is None for p in procs):
            time.sleep(10)
            print(f"{time.perf_counter() - started:6.0f} s  worlds written: {sum(sp.world_file(store, s).is_file() for s in seeds)} of {len(seeds)}", flush=True)
        if any(p.returncode for p in procs):
            raise SystemExit(f"a world process failed: {[p.returncode for p in procs]}")

    names = [sp.GOOD] + agents + [sp.ORACLE, sp.ORACLE_NO_SPONSOR] + [f"blend {k}" for k in blends]
    gain = {n: [] for n in names}
    errors = {n: 0 for n in names}
    deals = []
    for s in seeds:
        with open(sp.world_file(store, s), "rb") as fh:
            cell = pickle.load(fh)["splits"]["train"]
        deals.append(cell["n"])
        base = cell["units"][sp.BASE].mean()
        for n in names:
            if n in cell["units"]:
                gain[n].append(float(cell["units"][n].mean() - base))
            else:
                gain[n].append(float("nan"))
                errors[n] += 1

    def mean_se(values):
        v = np.array([x for x in values if not math.isnan(x)], dtype=float)
        return (float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size)), int(v.size)) if v.size > 1 else (None, None, int(v.size))

    def paired(a, b):
        d = np.array([x - y for x, y in zip(gain[a], gain[b]) if not (math.isnan(x) or math.isnan(y))], dtype=float)
        return float(d.mean()), float(d.std(ddof=1) / math.sqrt(d.size))

    out: dict = {"worlds": len(seeds), "mean_scored_deals": float(np.mean(deals)), "gain": {}, "arms": {}, "tests": {}, "paired": {}}
    for n in names:
        m, se, k = mean_se(gain[n])
        out["gain"][n] = {"mean": m, "se": se, "worlds": k, "failed": errors[n]}
    arm_values = {arm: [out["gain"][sp.agent_name(i)]["mean"] or 0.0 for i in members] for arm, members in sp.ARMS.items()}
    for arm in sp.ARMS:
        out["arms"][arm] = {"gains": arm_values[arm], "mean": float(np.mean(arm_values[arm])), "blend": out["gain"].get(f"blend {arm}")}
    for a, b in (("F", "H"), ("F", "N"), ("H", "N")):
        out["tests"][f"{a} vs {b}"] = sp.permutation_p(arm_values[a], arm_values[b])
        m, se = paired(f"blend {a}", f"blend {b}")
        out["paired"][f"blend {a} minus blend {b}"] = {"mean": m, "se": se}
    (HERE / "dev_readout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"\nshort history: dev split of {len(seeds)} fresh worlds, {out['mean_scored_deals']:.0f} scored deals a world, walk-forward")
    for n in names:
        g = out["gain"][n]
        tag = sp.arm_of(n) or ""
        print(f"  {n:<34}{tag:<3}{g['mean']:+.4f}  (se {g['se']:.4f})" + (f"   failed in {g['failed']} worlds" if g["failed"] else ""))
    for arm, a in out["arms"].items():
        print(f"arm {arm}: " + "  ".join(f"{g:+.4f}" for g in a["gains"]) + f"   mean {a['mean']:+.4f}   blend {a['blend']['mean']:+.4f}")
    for pair, t in out["tests"].items():
        print(f"   {pair}: difference {t['difference']:+.4f}, exact p {t['p_two_sided']:.3f}, {'SEPARATED' if t['separated'] else 'not separated'}")
    for pair, d in out["paired"].items():
        print(f"   {pair}: {d['mean']:+.4f} (se {d['se']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
