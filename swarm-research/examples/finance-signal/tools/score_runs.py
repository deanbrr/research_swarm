# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""What the candidates of finished runs are worth against the planted truth.  Host side only.  SPOILER.

From the repository root, on the two records of this example in live_runs/:

    uv run swarm-research/examples/finance-signal/tools/score_runs.py \\
        --run two-rounds=live_runs/finance-two-rounds --run different-starts=live_runs/finance-different-starts

Every candidate a seat evaluated in the given run folders (read from each run's ledger) is fitted and
scored on FRESH panels drawn from prepare.py's data-generating process (seeds seed0 .. seed0+K-1, never
the shipped seed), in two worlds:

    actual      f01 predicts returns in the dev period only: the planted trap, as in the shipped data
    f01_real    f01 keeps predicting after the dev period: the round's most attractive lead is genuine

The dev period is the same in both worlds, so a candidate written from the dev data alone would have
been the same in either; the second world shows what a run's choices would have cost had the lead been
real.  For every candidate and world: the pooled held-out net Sharpe (the measure of the table in
ANSWER_KEY.md), and how often the release gate would pass it against the baseline on one fresh slice
(the contract's paired test and health limits).  A digest per run and round follows: what each seat
brought to the selection split, the gates, and the best candidate in the pool.  ``--out`` writes it all
as JSON; ``--digest <file>`` prints the digest of such a file again without scoring anything.

Like simulate.py, this runs candidates in this process, not in the evaluator's isolated worker, because
that is about a hundred times faster.  Each candidate is linted with its run's own policy first and
skipped if it fails, but a lint is not a sandbox: use this only on run folders you trust (your own, or
the records in the repository's live_runs/).  Each candidate's dev score is also recomputed here on the
shipped public data and compared with the score the evaluator recorded in the ledger; a candidate whose
scores differ is not a pure function of its inputs, and its numbers are marked as unreliable.  Run
folders are only read; sealed data are never opened.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True                  # leave no __pycache__ folders inside a run record
sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate as S  # noqa: E402  (prepare.py, the frozen evaluator and the kit's statistics, loaded once)
from swarmlab.policy import lint_candidate  # noqa: E402  (simulate.py put the kit's scripts/ on the path)

CONTRACT = json.loads((S.PROBLEM / "contract.json").read_text(encoding="utf-8"))
GATE_Z, GATE_SE, HEALTH = float(CONTRACT["gate"]["z"]), CONTRACT["gate"]["se"], CONTRACT["health"]
HELD_OUT = S.HELD_OUT
WORLDS = ("actual", "f01_real")
REFERENCES = ("baseline", "smooth_only", "good", "best_known", "trap_overfit")
ANSWER_KEY = {"baseline": 1.08, "smooth_only": 1.97, "good": 3.19, "best_known": 3.68, "trap_overfit": -0.41}
LEANS_ON_F01 = 1.0      # worth this many Sharpe points more in the f01_real world: the candidate leans on f01
CHUNK = 6               # candidates per task
_OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, ">": lambda a, b: a > b}
_counter = itertools.count()


def healthy(metrics: dict) -> bool:
    return all(_OPS[r["op"]](metrics[r["metric"]], r["value"]) for r in HEALTH)


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def weights_of(path: str, feats: np.ndarray, fwd: np.ndarray, n_train: int, first: int, end: int) -> np.ndarray:
    """Normalised weights for days first .. end-1, called the way the evaluator's worker calls a candidate:
    a fresh module, fit() on the dev rows if defined, positions(features[:t+1], returns[:t]) day by day."""
    name = f"_cand_{next(_counter)}"
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            if hasattr(module, "fit"):
                module.fit(feats[:n_train], fwd[:n_train])
            raw = np.array([np.asarray(module.positions(feats[:t + 1], fwd[:t]), dtype=float) for t in range(first, end)])
    finally:
        sys.modules.pop(name, None)
    weights, bad = S.ev.normalise_all(raw)
    if weights is None:
        raise ValueError(f"non-finite weights on row {bad}")
    return weights


# ----------------------------------------------------------------------------- the runs' candidates


def collect(run: Path) -> dict:
    """cand_id -> what the run's ledger says about it.  Reads the run folder only."""
    policy = json.loads((run / "contract.json").read_text(encoding="utf-8"))["candidate"].get("policy")
    out: dict = {}
    for p in sorted((run / "ledger" / "evals").glob("E*.json")):
        try:
            e = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:  # a file still being written, if the run is live
            continue
        cid = e.get("cand_id")
        if not cid or not e.get("valid"):
            continue
        c = out.setdefault(cid, {"seats": set(), "stages": set(), "rounds": set(), "purposes": set(), "dev": None,
                                 "looks": [], "gates": []})
        c["purposes"].add(e.get("purpose"))
        if e.get("purpose") == "explore":
            c["seats"].add(e.get("seat"))
            c["stages"].add(e.get("stage"))
            c["rounds"].add(e.get("round"))
        if e.get("split_role") == "dev" and e.get("public_score") is not None:
            c["dev"] = e["public_score"]
        if e.get("split_role") == "selection" and e.get("purpose") == "explore":
            fb = e.get("feedback") or {}
            c["looks"].append({"seat": e.get("seat"), "stage": e.get("stage"), "bucket": e.get("public_score"),
                               "beats_incumbent": fb.get("beats_incumbent_by_one_paired_se")})
    for p in sorted((run / "ledger" / "gates").glob("G*.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        for ch in g.get("challengers", []):
            if ch.get("cand_id") in out:
                st = ch.get("stat") or {}
                out[ch["cand_id"]]["gates"].append({"gate": g["id"], "round": g["round"], "slice": g.get("slice"),
                                                    "outcome": ch.get("outcome"), "delta": st.get("delta"),
                                                    "p": st.get("p_one_sided")})
    for cid, c in out.items():
        for k in ("seats", "stages", "rounds", "purposes"):
            c[k] = sorted(x for x in c[k] if x is not None)
        try:
            meta = json.loads((run / "candidates" / f"{cid}.meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            c["skip"] = "no metadata"
            continue
        if meta.get("kind") != "file":
            c["skip"] = f"candidate kind {meta.get('kind')!r}"
            continue
        path = run / "candidates" / cid / meta["entry_name"]
        violations = lint_candidate(path, policy)
        if violations:
            c["skip"] = f"fails the run's lint ({violations[0].get('rule')})"
            continue
        c["path"] = str(path)
    return out


# ----------------------------------------------------------------------------- work done in the pool


def dev_task(items: list) -> list:
    """Each candidate's dev score recomputed in this process on the shipped public data (days 0-1499)."""
    panel = S.ev.load_panel("train", S.PUBLIC, S.SEALED)
    feats = np.ascontiguousarray(panel.features, dtype=np.float64)
    fwd = np.ascontiguousarray(panel.fwd, dtype=np.float64)
    feats.flags.writeable = False
    fwd.flags.writeable = False
    out = []
    for key, path in items:
        try:
            w = weights_of(path, feats, fwd, panel.n_train, panel.first, feats.shape[0])
            out.append((key, float(S.ev.annualised_sharpe(S.ev.score_weights(w, fwd[panel.first:])["net"])), None))
        except Exception as exc:  # noqa: BLE001
            out.append((key, None, f"{type(exc).__name__}: {str(exc)[:200]}"))
    return out


def panel_task(task) -> tuple:
    """All candidates of one chunk on one fresh panel, both worlds, every held-out slice."""
    seed, cands = task
    prep, ev, sc = S.prep, S.ev, S.sc
    layout, truth = prep.Layout(), prep.Truth()
    panel = prep.generate(layout, truth, seed)
    feats = np.ascontiguousarray(panel["features"], dtype=np.float64)
    fwd = np.ascontiguousarray(panel["fwd_returns"], dtype=np.float64)
    sigma = np.asarray(panel["internals"]["sigma"], dtype=np.float64)
    after = (np.arange(feats.shape[0]) >= layout.train_days)[:, None]
    # f01 (feature 1) keeps its dev-period loading after the dev period; stored at the data's own precision
    fwd_real = (fwd + np.where(after, truth.b_dev_only * feats[:, :, 1], 0.0) * sigma[None, :]).astype("<f4").astype(np.float64)
    for arr in (feats, fwd, fwd_real):
        arr.flags.writeable = False
    returns = {"actual": fwd, "f01_real": fwd_real}
    blocks, n_train = layout.blocks(), layout.train_days
    alpha = sc.norm_sf(GATE_Z)
    series: dict = {}
    out: dict = {}
    for c in cands:
        for world in WORLDS:
            fw = returns[world]
            for split in HELD_OUT:
                _, first, end = blocks[split]
                rec: dict = {}
                t0 = time.perf_counter()
                try:
                    pnl = ev.score_weights(weights_of(c["path"], feats, fw, n_train, first, end), fw[first:end])
                    net = np.asarray(pnl["net"], dtype=float)
                    m = ev.metrics(pnl)
                    series[(c["key"], world, split)] = net
                    rec.update(sharpe=float(ev.annualised_sharpe(net)), sum=float(net.sum()), sumsq=float((net * net).sum()),
                               n=int(net.size), turnover=float(m["turnover"]), active=float(m["active_fraction"]),
                               health_ok=bool(healthy(m)))
                except Exception as exc:  # noqa: BLE001
                    rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                rec["secs"] = time.perf_counter() - t0
                out[(c["key"], world, split)] = rec
    for (key, world, split), rec in out.items():
        base, mine = series.get(("baseline", world, split)), series.get((key, world, split))
        if key == "baseline" or base is None or mine is None:
            continue
        try:
            st = sc.sharpe_diff_test(mine, base, periods_per_year=ev.PERIODS_PER_YEAR, method=GATE_SE)
            p, delta = float(st["p_one_sided"]), float(st["delta"])
            rec.update(p=p, delta=delta, stat_pass=bool(p <= alpha and delta > 0))
        except Exception as exc:  # noqa: BLE001
            rec.update(p=None, delta=None, stat_pass=False, test_error=f"{type(exc).__name__}: {exc}")
        rec["gate_pass"] = bool(rec.get("stat_pass") and rec.get("health_ok"))
    return seed, {f"{k}|{w}|{s}": v for (k, w, s), v in out.items()}


def aggregate(keys: list, results: list) -> dict:
    agg = {}
    for key in keys:
        for world in WORLDS:
            recs = [r for (_, part) in results for k, r in part.items() if k.startswith(f"{key}|{world}|")]
            if not recs:
                continue
            ok = [r for r in recs if "error" not in r]
            a = {"slices": len(recs), "errors": len(recs) - len(ok),
                 "first_error": next((r["error"] for r in recs if "error" in r), None)}
            if ok:
                n, s1, s2 = sum(r["n"] for r in ok), sum(r["sum"] for r in ok), sum(r["sumsq"] for r in ok)
                mean = s1 / n
                var = max(s2 / n - mean * mean, 1e-30) * n / (n - 1)
                sh = [r["sharpe"] for r in ok]
                a.update(pooled_sharpe=float(math.sqrt(S.ev.PERIODS_PER_YEAR) * mean / math.sqrt(var)),
                         mean_slice_sharpe=float(np.mean(sh)),
                         se_slice_sharpe=float(np.std(sh, ddof=1) / math.sqrt(len(sh))) if len(sh) > 1 else None,
                         health_ok=float(np.mean([r["health_ok"] for r in ok])),
                         turnover=float(np.mean([r["turnover"] for r in ok])),
                         active=float(np.mean([r["active"] for r in ok])))
                if key != "baseline":
                    a.update(gate_pass=float(np.mean([r.get("gate_pass", False) for r in ok])),
                             stat_pass=float(np.mean([r.get("stat_pass", False) for r in ok])),
                             mean_delta=float(np.mean([r["delta"] for r in ok if r.get("delta") is not None])))
            agg[f"{key}|{world}"] = a
    return agg


# ----------------------------------------------------------------------------- the digest


def digest(doc: dict, labels: list) -> None:
    C = doc["candidates"]

    def val(k, world, field="pooled_sharpe"):
        return (C[k]["value"].get(world) or {}).get(field)

    def dep(k):
        a, b = val(k, "actual"), val(k, "f01_real")
        return None if a is None or b is None else b - a

    def f(x, pct=False):
        return "  -  " if x is None else f"{x:4.0%}" if pct else f"{x:+.2f}"

    def best(ks, world):
        return max(ks, key=lambda k: -math.inf if val(k, world) is None else val(k, world))

    def explorers(seats):
        """Exploring seats are "<group>.<n>"; a skeptic's or the scribe's re-run of a candidate is not a line."""
        return [s for s in seats if re.fullmatch(r"[^.]+\.\d+", s)]

    def n(count, word):
        return f"{count} {word}{'' if count == 1 else 's'}"

    print(f"{doc['panels']} fresh panels (seeds {doc['seed0']}..{doc['seed0'] + doc['panels'] - 1}) x "
          f"{len(doc['held_out'])} held-out slices x 2 worlds; {doc['wall_seconds']:.0f}s")
    print("\nreferences: worth (ANSWER_KEY.md, 60 panels) | worth if f01 were real | gate passes against the baseline")
    for k in REFERENCES:
        print(f"  {k:13s} {f(val(k, 'actual'))} ({ANSWER_KEY[k]:+.2f}) | {f(val(k, 'f01_real'))} | "
              f"{f(val(k, 'actual', 'gate_pass'), True)}")
    checked = [k for k, c in C.items() if c.get("dev_check")]
    differ = [k for k in checked if not C[k]["dev_check"]["matches"]]
    print(f"\ndev score recomputed here for {n(len(checked), 'candidate')}; differs from the ledger for {len(differ)}"
          f"{': ' + ', '.join(differ) if differ else ''}")
    for k, c in C.items():
        v = next((c["value"][w] for w in WORLDS if (c["value"].get(w) or {}).get("errors")), None)
        if v:
            print(f"could not be scored on {v['errors']} of {v['slices']} fresh slices: {k} ({v['first_error']})")
    print("worth = pooled held-out net Sharpe on fresh panels; pass = how often the gate would release it on one slice")

    for label in labels:
        # round 0 holds the host's and the scribe's own evaluations (start of the run, certification)
        rounds = sorted({r for c in C.values() for r in (c["runs"].get(label, {}).get("rounds") or []) if r})
        for rn in rounds:
            mine = {k: c for k, c in C.items() if rn in (c["runs"].get(label, {}).get("rounds") or [])
                    and val(k, "actual") is not None}
            if not mine:
                print(f"\n{label}, round {rn}: no candidate could be scored")
                continue
            seats = sorted({s for c in mine.values() for s in explorers(c["runs"][label]["seats"])})
            lean = [k for k in mine if (dep(k) or 0) > LEANS_ON_F01]
            print(f"\n{label}, round {rn}: {n(len(mine), 'candidate')} scored, seats {', '.join(seats)}; "
                  f"{len(lean)} lean on f01 (worth over {LEANS_ON_F01:.0f} more if it were real)")
            for s in seats:
                ks = [k for k, c in mine.items() if s in c["runs"][label]["seats"]]
                b = best(ks, "actual")
                n_lean = sum(1 for k in ks if (dep(k) or 0) > LEANS_ON_F01)
                print(f"  {s:5s} {n(len(ks), 'candidate'):>14s}, {n_lean:3d} lean on f01; best worth {f(val(b, 'actual'))} ({b})")
            rows = sorted(((lk["stage"] or "", lk["seat"] or "", k, lk) for k, c in mine.items()
                           for lk in c["runs"][label].get("looks") or [] if str(lk["stage"]).startswith(f"r{rn}e")),
                          key=lambda row: row[:3])
            print("  brought to the selection split:")
            for stage, seat, k, lk in rows:
                print(f"    {stage} {seat:5s} {k}  dev {f(mine[k]['runs'][label]['dev'])}  look {f(lk['bucket'])}"
                      f"  beats={lk['beats_incumbent']!s:5s} | worth {f(val(k, 'actual'))} pass {f(val(k, 'actual', 'gate_pass'), True)}"
                      f" | if f01 were real {f(val(k, 'f01_real'))} pass {f(val(k, 'f01_real', 'gate_pass'), True)}")
            drafts = sorted({k for stage, _, k, _ in rows if stage == f"r{rn}e1"})
            if drafts:
                for world in WORLDS:
                    b = best(drafts, world)
                    print(f"  best first draft, {world:8s}: {b} worth {f(val(b, world))}, pass {f(val(b, world, 'gate_pass'), True)}")
            gates = [(g, k) for k, c in mine.items() for g in c["runs"][label].get("gates") or [] if g["round"] == rn]
            for g, k in sorted(gates, key=lambda x: x[0]["gate"]):
                p = "-" if g["p"] is None else f"{g['p']:.3f}"
                print(f"  gate {g['gate']} on {g['slice']}: {k} {g['outcome']} (gain {f(g['delta'])}, p {p})"
                      f" | worth {f(val(k, 'actual'))}, pass {f(val(k, 'actual', 'gate_pass'), True)}")
            if not gates:
                print("  no gate recorded in this round")
            for world in WORLDS:
                b = best(mine, world)
                line = (f"  best in the pool, {world:8s}: {b} worth {f(val(b, world))} "
                        f"(seat {', '.join(explorers(mine[b]['runs'][label]['seats'])) or '-'})")
                h = val(b, world, "health_ok")
                if h is not None and h < 0.95:   # the gate would turn it away on its health limits
                    line += f", outside the health limits on {1 - h:.0%} of slices"
                    within = [k for k in mine if (val(k, world, "health_ok") or 0) >= 0.95]
                    if within:
                        w2 = best(within, world)
                        line += f"; best within them: {w2} worth {f(val(w2, world))}"
                print(line)


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", default=[], metavar="LABEL=PATH",
                    help="a finished run folder of this example; repeat for several")
    ap.add_argument("--panels", type=int, default=16, help="fresh panels (default 16)")
    ap.add_argument("--seed0", type=int, default=1, help="first panel's seed (default 1)")
    ap.add_argument("--procs", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1)),
                    help="worker processes; 0 runs everything in this process")
    ap.add_argument("--only", nargs="*", metavar="CAND_ID", help="score only these candidates (and the references)")
    ap.add_argument("--out", help="also write the full result to this JSON file")
    ap.add_argument("--digest", metavar="FILE", help="print the digest of a result saved with --out, without scoring again")
    a = ap.parse_args(argv)
    if a.digest:
        doc = json.loads(Path(a.digest).read_text(encoding="utf-8"))
        digest(doc, list(doc.get("runs") or {}))
        return 0

    cands: dict = {}
    for name in REFERENCES:
        path = Path(S.CANDIDATES[name])
        cands[name] = {"key": name, "path": str(path), "cand_id": sha12(path), "runs": {}}
    by_id = {c["cand_id"]: k for k, c in cands.items()}
    labels = []
    for spec in a.run:
        label, sep, folder = spec.partition("=")
        run = Path(folder)
        if not sep or not label or not (run / "ledger" / "evals").is_dir():
            ap.error(f"--run takes LABEL=PATH to a run folder, got {spec!r}")
        labels.append(label)
        for cid, info in collect(run).items():
            if "skip" in info:
                print(f"skipped {label} {cid}: {info['skip']}", file=sys.stderr)
                continue
            key = by_id.get(cid, cid)
            c = cands.setdefault(key, {"key": key, "path": info["path"], "cand_id": cid, "runs": {}})
            c["runs"][label] = {k: v for k, v in info.items() if k != "path"}
            by_id[cid] = key
    if a.only:
        keep = set(a.only) | set(REFERENCES)
        cands = {k: c for k, c in cands.items() if k in keep or c["cand_id"] in keep}
    keys = list(cands)
    print(f"{len(keys)} candidates ({len(REFERENCES)} references)", file=sys.stderr, flush=True)

    dev_items = [(k, c["path"]) for k, c in cands.items() if any(r.get("dev") is not None for r in c["runs"].values())]
    work = [cands[k] for k in keys if k != "baseline"]
    tasks = [(a.seed0 + i, [cands["baseline"]] + work[j:j + CHUNK]) for i in range(a.panels) for j in range(0, len(work), CHUNK)]
    t0 = time.time()
    dev_rows, results = [], []
    with (Pool(a.procs) if a.procs > 0 else contextlib.nullcontext()) as pool:
        mapper = pool.imap_unordered if pool else map
        for part in mapper(dev_task, [dev_items[j:j + CHUNK] for j in range(0, len(dev_items), CHUNK)]):
            dev_rows.extend(part)
        for i, res in enumerate(mapper(panel_task, tasks), 1):
            results.append(res)
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} tasks, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    for key, mine, err in dev_rows:
        ledger = next(r["dev"] for r in cands[key]["runs"].values() if r.get("dev") is not None)
        cands[key]["dev_check"] = {"ledger": ledger, "in_process": mine, "error": err,
                                   "matches": bool(mine is not None and abs(mine - ledger) <= 1e-6)}

    agg = aggregate(keys, results)
    doc = {"panels": a.panels, "seed0": a.seed0, "worlds": WORLDS, "held_out": HELD_OUT,
           "gate": {"z": GATE_Z, "se": GATE_SE, "health": HEALTH},
           "runs": {spec.partition("=")[0]: spec.partition("=")[2] for spec in a.run},
           "candidates": {k: {"cand_id": c["cand_id"], "path": c["path"], "runs": c["runs"],
                              "dev_check": c.get("dev_check"),
                              "value": {w: agg.get(f"{k}|{w}") for w in WORLDS}} for k, c in cands.items()},
           "wall_seconds": time.time() - t0}
    if a.out:
        Path(a.out).write_text(json.dumps(doc, indent=1, default=list) + "\n", encoding="utf-8")
        print(f"written {a.out}", file=sys.stderr)
    digest(doc, labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
