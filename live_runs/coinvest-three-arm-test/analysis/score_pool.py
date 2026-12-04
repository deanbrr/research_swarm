"""Maintainer-side read-outs of the three-arm test on coinvest-screen (see ../PREREGISTRATION.md).

Run from anywhere inside the repository:

    uv run --no-project --python 3.12 --with numpy --with scipy python -B score_pool.py --worlds 96 --jobs 16

It scores every agent's finalist with the package's own generator and evaluator (``tools/prove.py``,
``prepare.py``): on the shipped data, and on the selection split and the three confirmation slices of
freshly generated worlds.  Nothing here goes through a run's host: these are the maintainer's numbers,
the kind the answer key is made of, and no run is certified from them.

Each fresh world's scores are kept in ``worlds/`` beside this file (about 0.8 MB a world; not in the
repository) and reused when they are there.  A world takes about three minutes of one processor, so 96
worlds on 16 processes take about twenty minutes.  ``--only-shipped`` skips them.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]


def _example() -> Path:
    """The coinvest-screen package of the repository this record sits in (found by walking up from this file)."""
    for folder in Path(__file__).resolve().parents:
        found = folder / "swarm-research" / "examples" / "coinvest-screen"
        if (found / "tools" / "prove.py").is_file():
            return found
    raise SystemExit("the coinvest-screen example was not found above this file: run it from inside the repository")


EXAMPLE = _example()
ARMS = {"F": (1, 4, 7, 10), "H": (2, 5, 8, 11), "N": (3, 6, 9, 12)}
ARM_NAMES = {"F": "far field", "H": "home field", "N": "no assignment"}
FRESH_SPLITS = ("selection", "confirm_1", "confirm_2", "confirm_3")
CONFIRM = ("confirm_1", "confirm_2", "confirm_3")
SHIPPED_HELD_OUT = ("selection", "confirm_1", "confirm_2", "confirm_3", "vault")
BASE, GOOD, ORACLE, ORACLE_NO_SPONSOR = "incumbent", "good.py", "oracle", "oracle without sponsor effects"
LOGIT_CLIP = 1e-4

_PROVE = None


def prove():
    """The package's proof tool as a module (it loads the generator, the evaluator and the kit's statistics)."""
    global _PROVE
    if _PROVE is None:
        spec = importlib.util.spec_from_file_location("coinvest_prove_for_arms", str(EXAMPLE / "tools" / "prove.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PROVE = module
    return _PROVE


def agent_name(i: int) -> str:
    return f"agent-{i:02d}"


def arm_of(name: str) -> str | None:
    for arm, members in ARMS.items():
        if name in {agent_name(i) for i in members}:
            return arm
    return None


def run_file(path: str, bundle: dict) -> dict:
    """One evaluation of a candidate file in this process, started the way the evaluator's worker starts it."""
    p = prove()
    random.seed(0)
    np.random.seed(0)
    started = time.perf_counter()
    try:
        candidate = p.evaluator.load_candidate(path, quiet=True)
        result = p.in_process(candidate, bundle)
    except p.evaluator.EvaluationError as exc:
        result = {"valid": False, "error": str(exc)}
    except Exception as exc:  # a candidate must not stop the study
        result = {"valid": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    result["seconds"] = time.perf_counter() - started
    return result


def regressors(table: dict, truth: dict, ids: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The planted terms in their natural units, two empty fields, and the true sponsor effect, for the deals ``ids``."""
    pr = prove().prepare
    t = {k: np.asarray(v)[ids] for k, v in table.items()}
    resp = t["response_days"].astype(float)
    asked = ~np.isnan(resp)
    quartile = t["sponsor_prior_quartile"].astype(float)
    rated = ~np.isnan(quartile)
    cyclical = np.isin(t["sector"], pr.CYCLICAL_SECTORS)
    roll = t["management_rollover"].astype(float)
    has_roll = ~np.isnan(roll)
    cols = [
        ("response time, per doubling", np.where(asked, np.log2(np.where(asked, resp, pr.RESPONSE_REF) / pr.RESPONSE_REF), 0.0)),
        ("no request made", (~asked).astype(float)),
        ("prior quartile, per step", np.where(rated, np.where(rated, quartile, 2.5) - 2.5, 0.0)),
        ("first-time sponsor", (~rated).astype(float)),
        ("deal share of fund, per 5 points above 10%",
         np.clip(t["deal_to_fund_ratio"] - pr.DEAL_TO_FUND_KNEE, 0.0, pr.DEAL_TO_FUND_CAP - pr.DEAL_TO_FUND_KNEE) / pr.DEAL_TO_FUND_STEP),
        ("leverage per turn, cyclical sectors", (t["leverage"] - pr.LEVERAGE_REF) * cyclical),
        ("leverage per turn, other sectors", (t["leverage"] - pr.LEVERAGE_REF) * (~cyclical)),
        ("entry premium, per 25%", np.log(t["entry_multiple"] / t["sector_median_multiple"]) / math.log(1.25)),
        ("syndicate breadth, per doubling", np.log2(t["syndicate_breadth"] / pr.SYNDICATE_REF)),
        ("GP commitment, per doubling", np.log2(t["gp_commitment"] / pr.GP_REF)),
        ("days to decide, per halving (empty)", -np.log2(t["days_to_decide"] / pr.DECIDE_BASE)),
        ("management rollover, per 10 points (empty)", np.where(has_roll, (np.where(has_roll, roll, 35.0) - 35.0) / 10.0, 0.0)),
        ("true sponsor effect, per unit", np.asarray(truth["sponsor_effect"], dtype=float)[ids]),
    ]
    return [c[0] for c in cols], np.column_stack([c[1] for c in cols]).astype(float)


def planted_coefficients() -> list[float]:
    pr = prove().prepare
    return [pr.B_RESPONSE, pr.B_NO_REQUEST, pr.B_QUARTILE, pr.B_FIRST_TIME, pr.B_DEAL_TO_FUND, pr.B_LEVERAGE + pr.B_LEVERAGE_CYCLICAL,
            pr.B_LEVERAGE, pr.B_PREMIUM, pr.B_SYNDICATE, pr.B_GP, 0.0, 0.0, 1.0]


def world_job(job: dict) -> dict:
    """Everything the read-outs need from one fresh world: probabilities and unit scores of every candidate file."""
    p = prove()
    seed, files, blends = job["seed"], job["files"], job["blends"]
    world = p.prepare.generate(seed)
    table, truth = world["table"], world["truth"]
    oracle = {ORACLE: p.prepare.oracle_probability(world, sponsor_known=True, year_known=False),
              ORACLE_NO_SPONSOR: p.prepare.oracle_probability(world, sponsor_known=False, year_known=False)}
    out: dict = {"seed": seed, "splits": {}}
    for split in (job.get("splits") or FRESH_SPLITS):
        bundle = p.world_bundle(world, split)
        ids = np.asarray(bundle["table"]["deal_id"][bundle["scored"]], dtype=np.int64)
        cell: dict = {"n": int(ids.size), "units": {}, "prob": {}, "errors": {}, "seconds": {}, "unhealthy": {},
                      "unit_ids": [f"d{int(d):06d}" for d in ids], "unit_clusters": p.clusters_of(bundle)}
        for name, path in files.items():
            res = run_file(path, bundle)
            cell["seconds"][name] = res["seconds"]
            if not res.get("valid"):
                cell["errors"][name] = str(res.get("error"))[:200]
                continue
            cell["units"][name] = np.asarray(res["unit_scores"], dtype=float)
            cell["prob"][name] = np.asarray(res["prob"], dtype=float)
            m = res["metrics"]
            if m["coverage"] < 1.0 or m["bad_probability_share"] > 0.0:
                cell["unhealthy"][name] = {"coverage": m["coverage"], "bad_probability_share": m["bad_probability_share"]}
        for name, prob in oracle.items():
            cell["units"][name] = np.asarray(p.score_rows(bundle, prob[ids])["unit_scores"], dtype=float)
            cell["prob"][name] = prob[ids]
        for label, members in blends.items():
            have = [cell["prob"][m] for m in members if m in cell["prob"]]
            if len(have) >= 2:
                mean = np.nanmean(np.vstack(have), axis=0)
                cell["units"][f"blend {label}"] = np.asarray(p.score_rows(bundle, mean)["unit_scores"], dtype=float)
                cell["prob"][f"blend {label}"] = mean
        if split in CONFIRM:
            cell["x_names"], cell["x"] = regressors(table, truth, ids)
        out["splits"][split] = cell
    return out


def world_file(store: Path, seed: int) -> Path:
    return Path(store) / f"world-{int(seed)}.pkl"


def world_worker(spec_path: str) -> int:
    """A separate process of this script: score the candidate files on the worlds of one spec, one result file per world."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    store = Path(spec["dir"])
    for seed in spec["seeds"]:
        target = world_file(store, seed)
        if target.is_file():
            continue
        result = world_job({"seed": int(seed), "files": spec["files"], "blends": spec["blends"], "splits": spec.get("splits")})
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, target)
    return 0


def shipped_bundles() -> dict:
    p = prove()
    return {split: p.evaluator.load_split(p.PUBLIC, p.SEALED, split) for split in ("train",) + SHIPPED_HELD_OUT}


def permutation_p(a: list[float], b: list[float]) -> dict:
    """Exact two-sided permutation test of the difference in means between two small groups."""
    pool = np.array(list(a) + list(b), dtype=float)
    n, k = pool.size, len(a)
    observed = float(np.mean(a) - np.mean(b))
    count = total = 0
    for chosen in itertools.combinations(range(n), k):
        mask = np.zeros(n, dtype=bool)
        mask[list(chosen)] = True
        diff = float(pool[mask].mean() - pool[~mask].mean())
        total += 1
        if abs(diff) >= abs(observed) - 1e-15:
            count += 1
    return {"difference": observed, "p_two_sided": count / total, "arrangements": total,
            "separated": bool(min(a) > max(b) or min(b) > max(a))}


def logit(prob: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(prob, dtype=float), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(q / (1.0 - q))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == "--world-worker":
        return world_worker(argv[1])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worlds-dir", default=str(EXPERIMENT / "analysis" / "worlds"),
                    help="where each fresh world's scores are kept (one file per world; existing files are reused)")
    ap.add_argument("--pool", default=str(EXPERIMENT / "pool"))
    ap.add_argument("--out", default=str(EXPERIMENT / "analysis" / "readouts.json"))
    ap.add_argument("--worlds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--only-shipped", action="store_true", help="skip the fresh worlds (a quick check of the pipeline)")
    args = ap.parse_args(argv)

    p = prove()
    from swarmlab import diversity, ladder  # the kit's own measures (prove.py has put the kit on the path)
    from swarmlab.evaluator import candidate_entry
    from swarmlab.ledger import Ledger
    from swarmlab.paths import RunPaths

    contract = p.load_contract(str(p.PROBLEM / "contract.json"))
    pool = Path(args.pool)
    report: dict = {"worlds": 0, "seed": args.seed, "agents": {}, "notes": []}

    # ---- who brought what
    files: dict[str, str] = {BASE: str(EXAMPLE / "problem" / "baseline" / "candidate.py"),
                             GOOD: str(EXAMPLE / "candidates_for_testing" / "good.py")}
    for i in range(1, 13):
        name = agent_name(i)
        run = RunPaths(pool / name)
        rows = [f for f in ladder._finalists(run) if f["cand_id"]]
        evals = Ledger(run).evals()
        mine = [e for e in evals if e.get("purpose") == "explore"]
        info: dict = {"arm": arm_of(name), "finalist": None,
                      "dev_evaluations": sum(1 for e in mine if e.get("split") == "train"),
                      "selection_looks": sum(1 for e in mine if e.get("split") == "selection"),
                      "distinct_candidates": len({e.get("cand_id") for e in mine})}
        if rows:
            best = max(rows, key=lambda f: f["selection_score"])
            path = Path(candidate_entry(run, best["cand_id"]))  # the snapshot the run scored, under the name the agent gave it
            violations = p.lint_candidate(path, contract["candidate"].get("policy"))
            info.update(finalist=best["cand_id"], selection_score_in_run=best["selection_score"], lint_clean=not violations,
                        bytes=path.stat().st_size)
            if violations:
                report["notes"].append(f"{name}: the finalist does not pass the lint here and was not run")
            else:
                files[name] = str(path)
        report["agents"][name] = info
    agents = [n for n in files if n.startswith("agent-")]
    blends = {arm: [agent_name(i) for i in members if agent_name(i) in files] for arm, members in ARMS.items()}
    blends["all twelve"] = list(agents)

    # ---- the shipped data: parity with the runs, exact scores, alikeness on the dev split
    bundles = shipped_bundles()
    shipped: dict = {}
    dev_units: dict[str, dict[str, float]] = {}
    for name, path in files.items():
        row: dict = {}
        for split, bundle in bundles.items():
            res = run_file(path, bundle)
            if not res.get("valid"):
                row[split] = {"valid": False, "error": str(res.get("error"))[:200]}
                continue
            row[split] = {"valid": True, "score": res["score"], "seconds": res["seconds"], "unit_ids": res["unit_ids"],
                          "unit_scores": res["unit_scores"], "unit_clusters": res["unit_clusters"],
                          "coverage": res["metrics"]["coverage"], "bad": res["metrics"]["bad_probability_share"]}
            if split == "train":
                dev_units[name] = dict(zip(res["unit_ids"], res["unit_scores"]))
        shipped[name] = row
    report["shipped"] = {}
    for name, row in shipped.items():
        cell: dict = {s: (row[s]["score"] if row[s]["valid"] else None) for s in row}
        cell["seconds_selection"] = row["selection"].get("seconds")
        if name != BASE and all(row[s]["valid"] for s in SHIPPED_HELD_OUT):
            def joined(r: dict) -> dict:
                return {k: [v for s in SHIPPED_HELD_OUT for v in r[s][k]] for k in ("unit_ids", "unit_scores", "unit_clusters")}
            test = p.paired(joined(row), joined(shipped[BASE]), contract)
            cell["held_out_gain"] = {"gain": test["delta"], "se": test["se"], "z": test["z"], "p": test["p"], "df": test["df"]}
            cell["healthy"] = all(row[s]["coverage"] >= 1.0 and row[s]["bad"] <= 0.0 for s in SHIPPED_HELD_OUT)
        if name in report["agents"] and row["selection"]["valid"]:
            in_run = report["agents"][name].get("selection_score_in_run")
            cell["matches_the_run"] = bool(in_run is not None and abs(in_run - row["selection"]["score"]) <= 1e-9)
        report["shipped"][name] = cell

    resid = {}
    for name in agents:
        state, ids, r = diversity.residual(dev_units[name], dev_units[BASE]) if name in dev_units else ("invalid", [], np.zeros(0))
        resid[name] = (state, ids, r)
    alike: dict[str, float | None] = {}
    pairs = []
    for a, b in itertools.combinations(agents, 2):
        if resid[a][0] == "ok" and resid[b][0] == "ok":
            c, _ = diversity.correlation(resid[a][1], resid[a][2], resid[b][1], resid[b][2])
        else:
            c = None
        alike[f"{a}|{b}"] = c
        pairs.append((a, b, c))
    report["alikeness_dev"] = {
        "pairs": alike,
        "states": {n: resid[n][0] for n in agents},
        "lines_all": diversity.lines_of(agents, pairs),
        "lines_by_arm": {arm: diversity.lines_of(members, [x for x in pairs if x[0] in members and x[1] in members])
                         for arm, members in blends.items() if arm in ARMS},
    }

    def pair_summary(values: dict[str, float | None]) -> dict:
        within = {arm: [] for arm in ARMS}
        between: list[float] = []
        for key, c in values.items():
            if c is None:
                continue
            a, b = key.split("|")
            if arm_of(a) == arm_of(b):
                within[arm_of(a)].append(c)
            else:
                between.append(c)
        return {"within": {arm: (float(np.mean(v)) if v else None) for arm, v in within.items()},
                "within_min": {arm: (float(np.min(v)) if v else None) for arm, v in within.items()},
                "between": float(np.mean(between)) if between else None}

    report["alikeness_dev"]["summary"] = pair_summary(alike)

    if args.only_shipped:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("agents", "shipped")}, indent=1)[:6000])
        return 0

    # ---- fresh worlds: one file per world, written by separate processes of this script (the way the package's own
    # study runs), so that nothing depends on passing results between processes and a stopped run can carry on
    store = Path(args.worlds_dir)
    store.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed + w for w in range(args.worlds)]
    todo = [s for s in seeds if not world_file(store, s).is_file()]
    started = time.perf_counter()
    if todo:
        n = max(1, min(int(args.jobs), len(todo)))
        procs = []
        for j in range(n):
            spec = store / f"spec-{j}.json"
            spec.write_text(json.dumps({"seeds": todo[j::n], "files": files, "blends": blends, "dir": str(store)}), encoding="utf-8")
            procs.append(subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--world-worker", str(spec)]))
        while any(p.poll() is None for p in procs):
            time.sleep(10)
            print(f"{time.perf_counter() - started:6.0f} s  worlds written: {sum(world_file(store, s).is_file() for s in seeds)} of {len(seeds)}", flush=True)
        codes = [p.returncode for p in procs]
        if any(codes):
            raise SystemExit(f"a world process failed: exit codes {codes}")
    worlds = []
    for s in seeds:
        with open(world_file(store, s), "rb") as fh:
            worlds.append(pickle.load(fh))
    report["worlds"] = len(worlds)
    report["fresh_seconds"] = time.perf_counter() - started
    print(f"loaded {len(worlds)} worlds", flush=True)

    names = list(files) + [ORACLE, ORACLE_NO_SPONSOR] + [f"blend {k}" for k in blends]
    gain = {n: [] for n in names if n != BASE}          # per world: mean over the three slices of score minus the incumbent's
    failures = {n: 0 for n in names}
    unhealthy = {n: 0 for n in names}
    seconds = {n: [] for n in files}
    best_of = {k: [] for k in blends}                   # per world: the member with the best selection score, on the slices
    oracle_pick = {k: [] for k in blends}
    verdicts = {k: {"apart": 0, "unclear": 0, "level": 0, "not measured": 0} for k in blends}
    for w in worlds:
        sp = w["splits"]
        for n in files:
            for s in FRESH_SPLITS:
                seconds[n].append(sp[s]["seconds"][n])
                failures[n] += int(n in sp[s]["errors"])
                unhealthy[n] += int(n in sp[s]["unhealthy"])
        per_slice = {n: [] for n in gain}
        for s in CONFIRM:
            base = sp[s]["units"][BASE].mean()
            for n in gain:
                if n in sp[s]["units"]:
                    per_slice[n].append(float(sp[s]["units"][n].mean() - base))
        for n in gain:
            gain[n].append(float(np.mean(per_slice[n])) if len(per_slice[n]) == len(CONFIRM) else float("nan"))
        for label, members in blends.items():
            sel = {m: float(sp["selection"]["units"][m].mean()) for m in members if m in sp["selection"]["units"]}
            ok = [m for m in sel if not math.isnan(gain[m][-1])]
            if ok:
                chosen = max(ok, key=lambda m: sel[m])
                best_of[label].append(gain[chosen][-1])
                oracle_pick[label].append(max(gain[m][-1] for m in ok))
            series = [{"unit_ids": sp["confirm_3"]["unit_ids"], "unit_scores": [float(v) for v in sp["confirm_3"]["units"][m]],
                       "unit_clusters": sp["confirm_3"]["unit_clusters"]} for m in members if m in sp["confirm_3"]["units"]]
            spread = ladder.pool_spread(contract, series) if len(series) >= 2 else {"measured": False}
            verdicts[label][spread.get("verdict") if spread.get("measured") else "not measured"] += 1

    def mean_se(values: list[float]) -> dict:
        v = np.array([x for x in values if not math.isnan(x)], dtype=float)
        if v.size == 0:
            return {"mean": None, "se": None, "worlds": 0}
        return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else None, "worlds": int(v.size)}

    report["true_gain"] = {n: dict(mean_se(gain[n]), failed_evaluations=failures.get(n, 0), unhealthy_evaluations=unhealthy.get(n, 0))
                           for n in gain}
    report["seconds_per_evaluation"] = {n: float(np.median(seconds[n])) for n in files}
    good_gain, oracle_gain = report["true_gain"][GOOD]["mean"], report["true_gain"][ORACLE]["mean"]
    for n in agents:
        g = report["true_gain"][n]["mean"]
        report["agents"][n]["true_gain"] = g
        report["agents"][n]["share_of_good"] = None if g is None else g / good_gain
        report["agents"][n]["share_of_oracle"] = None if g is None else g / oracle_gain

    arm_values = {arm: [(report["agents"][agent_name(i)].get("true_gain") or 0.0) for i in members] for arm, members in ARMS.items()}
    report["arms"] = {arm: {"gains": arm_values[arm], "mean": float(np.mean(arm_values[arm])),
                            "best_of_four_by_selection": mean_se(best_of[arm]), "best_of_four_in_hindsight": mean_se(oracle_pick[arm]),
                            "blend": report["true_gain"].get(f"blend {arm}"), "spread_verdicts_confirm_3": verdicts[arm]}
                      for arm in ARMS}
    report["all_twelve"] = {"best_by_selection": mean_se(best_of["all twelve"]), "best_in_hindsight": mean_se(oracle_pick["all twelve"]),
                            "blend": report["true_gain"].get("blend all twelve"), "spread_verdicts_confirm_3": verdicts["all twelve"]}
    report["arm_tests"] = {f"{a} vs {b}": permutation_p(arm_values[a], arm_values[b]) for a, b in (("F", "H"), ("F", "N"), ("H", "N"))}

    # paired differences between arms' merged outcomes, world by world (descriptive)
    def paired_worlds(x: list[float], y: list[float]) -> dict:
        d = np.array([a - b for a, b in zip(x, y) if not (math.isnan(a) or math.isnan(b))], dtype=float)
        return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(d.size)), "worlds": int(d.size)} if d.size > 1 else {}

    report["merged_differences"] = {}
    for a, b in (("F", "H"), ("F", "N"), ("H", "N")):
        report["merged_differences"][f"{a} minus {b}"] = {
            "best_of_four_by_selection": paired_worlds(best_of[a], best_of[b]),
            "blend": paired_worlds(gain[f"blend {a}"], gain[f"blend {b}"]) if f"blend {a}" in gain and f"blend {b}" in gain else {},
        }

    # ---- what each finalist's log-odds carry: one regression per candidate over all fresh confirmation deals
    x_names = worlds[0]["splits"]["confirm_1"]["x_names"]
    report["carried"] = {"terms": x_names, "planted": planted_coefficients(), "by_candidate": {}}
    logodds_corr: dict[str, float | None] = {}
    stacked: dict[str, np.ndarray] = {}
    for n in [GOOD, ORACLE] + agents:
        ys, xs = [], []
        for w in worlds:
            for s in CONFIRM:
                cell = w["splits"][s]
                if n not in cell["prob"] or not np.all(np.isfinite(cell["prob"][n])):
                    ys = None
                    break
                y = logit(cell["prob"][n])
                ys.append(y - y.mean())
                xs.append(cell["x"] - cell["x"].mean(axis=0))
            if ys is None:
                break
        if ys is None:
            report["carried"]["by_candidate"][n] = None
            continue
        y, x = np.concatenate(ys), np.vstack(xs)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        fitted = x @ coef
        r2 = 1.0 - float(((y - fitted) ** 2).sum() / max((y ** 2).sum(), 1e-300))
        report["carried"]["by_candidate"][n] = {"coefficients": [float(c) for c in coef], "r2": r2, "sd_logodds": float(y.std())}
        stacked[n] = y
    for a, b in itertools.combinations(agents, 2):
        if a in stacked and b in stacked and stacked[a].std() > 1e-12 and stacked[b].std() > 1e-12:
            logodds_corr[f"{a}|{b}"] = float(np.corrcoef(stacked[a], stacked[b])[0, 1])
        else:
            logodds_corr[f"{a}|{b}"] = None
    report["logodds_correlation"] = {"pairs": logodds_corr, "summary": pair_summary(logodds_corr)}

    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.out}: {len(worlds)} fresh worlds in {report['fresh_seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
