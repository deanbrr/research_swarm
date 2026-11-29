# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Evaluator of the finance-signal example: a point-in-time backtest of a daily long/short signal.

    {python} evaluate.py --candidate strategy.py --split train --out result.json --public DIR --sealed DIR

What is scored
--------------
For every scored day t of the split the candidate is asked, with the data known at the close of day t,
for one weight per asset.  The evaluator then

1. makes the weights dollar neutral (subtracts their mean) and, if their gross exposure sum|w| exceeds
   1, divides them by it (``normalise_weights``).  Gross exposure below 1 is left as it is;
2. books the gross return            g_t = sum_i w[t, i] * fwd_returns[t, i]
   (``fwd_returns[t]`` is the return from the close of day t to the close of day t+1);
3. charges proportional costs        c_t = COST_PER_UNIT_TURNOVER * sum_i |w[t, i] - w[t-1, i]|
   with w[-1] = 0: every split starts from a flat book and pays to enter.  Weight drift between
   rebalances is ignored;
4. reports the net return            u_t = g_t - c_t   as the unit score of day t.

score = annualised Sharpe ratio of the unit scores over ALL scored days, flat days included:
        mean(u) / std(u, ddof=1) * sqrt(252), and 0 when the standard deviation is 0.

Point-in-time guarantee
-----------------------
The candidate runs in a separate process (worker.py) that is sent ``features[0..t]`` and
``fwd_returns[0..t-1]`` before it is asked for the weights of day t, and nothing later, ever.  The
returns it is scored on do not exist in that process.  On the dev split ("train") the optional
``fit`` has seen the whole dev period, so dev scores of fitted candidates are in-sample by
construction; on every other split ``fit`` still receives only the dev period.

Untrusted code
--------------
A candidate that fails to import, raises, exits, dies, hangs, or returns the wrong shape or non-finite
numbers yields ``{"valid": false, "error": ...}``.  Huge finite numbers are simply normalised, and
printing or reading standard input changes nothing.  On held-out splits the error is one of a fixed
list of sentences and the candidate's output streams are discarded, so a candidate cannot use an error
message to carry held-out data back to its author.

No ``from __future__ import annotations`` here: with it, the dataclasses below would make this file
fail to import through ``importlib`` unless the caller first registers it in ``sys.modules``.
"""

import argparse
import json
import math
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PERIODS_PER_YEAR = 252.0
COST_PER_UNIT_TURNOVER = 0.0010   # 10 basis points per unit of sum|change in weight|
ACTIVE_GROSS = 0.5                # a day counts as active when sum|w| >= this (the cap is 1)
CANDIDATE_BUDGET_S = 120.0        # wall-clock budget for fit() plus every positions() call of one evaluation
DEV_SPLIT = "train"
HELD_OUT_CHAIN = ("selection", "confirm_1", "confirm_2", "confirm_3", "vault")
PLACEBO_SPLIT = "placebo"
WORKER = Path(__file__).resolve().parent / "worker.py"

HEADER = struct.Struct("<BIII")
OP_FIT, OP_HISTORY, OP_STEP = 1, 2, 3
STATUS_OK, STATUS_FAIL = 0, 1
FAIL_CLASS = {1: "import", 2: "fit", 3: "positions", 4: "output", 5: "protocol"}

# What a caller is told on a held-out split: the class of failure and nothing the candidate wrote.
REASONS = {
    "import": "the candidate could not be loaded: it failed on import or defines no positions(features_hist, returns_hist)",
    "fit": "fit() raised an exception",
    "positions": "positions() raised an exception",
    "output": "positions() did not return one finite weight per asset",
    "timeout": "the candidate exceeded its time budget",
    "died": "the candidate process ended before it had answered every day",
    "protocol": "the evaluator and its candidate host disagreed about the protocol",
    "missing": "the candidate file does not exist",
}


# ------------------------------------------------------------------------------- data


@dataclass
class Panel:
    """Everything up to the last scored day of one split, as one contiguous panel."""

    features: np.ndarray  # [rows, N, F]; row t = known at the close of day t
    fwd: np.ndarray       # [rows, N];    row t = return from the close of day t to the close of day t+1
    first: int            # first scored day
    n_train: int          # days of the dev file: what fit() receives

    @property
    def end(self) -> int:
        return int(self.features.shape[0])


def split_files(split: str, public_dir: str | Path, sealed_dir: str | Path) -> list[Path]:
    """The data files that make up the history of ``split``, oldest first.

    The split name selects from a fixed list; it is never used to build a path from arbitrary text.
    """
    public, sealed = Path(public_dir), Path(sealed_dir)
    train = public / f"{DEV_SPLIT}.npz"
    if split == DEV_SPLIT:
        return [train]
    if split == PLACEBO_SPLIT:
        return [train, sealed / f"{PLACEBO_SPLIT}.npz"]
    if split in HELD_OUT_CHAIN:
        upto = HELD_OUT_CHAIN.index(split) + 1
        return [train] + [sealed / f"{name}.npz" for name in HELD_OUT_CHAIN[:upto]]
    raise ValueError(f"unknown split {split!r}; known: {[DEV_SPLIT, *HELD_OUT_CHAIN, PLACEBO_SPLIT]}")


def load_panel(split: str, public_dir: str | Path, sealed_dir: str | Path) -> Panel:
    """Read and chain the files of a split, checking that they form one gap-free panel."""
    feats, rets, first, n_train, expect = [], [], 0, 0, 0
    for k, path in enumerate(split_files(split, public_dir, sealed_dir)):
        if not path.exists():
            raise FileNotFoundError(f"data file missing: {path.name} (run prepare.py)")
        with np.load(path, allow_pickle=False) as z:
            f = np.asarray(z["features"], dtype=np.float64)
            r = np.asarray(z["fwd_returns"], dtype=np.float64)
            days = np.asarray(z["day_index"], dtype=np.int64)
            scored_from = int(np.asarray(z["scored_from"]).reshape(-1)[0])
        if f.ndim != 3 or r.shape != f.shape[:2] or days.shape != (f.shape[0],):
            raise ValueError(f"{path.name}: arrays have inconsistent shapes")
        if not np.array_equal(days, np.arange(expect, expect + f.shape[0])):
            raise ValueError(f"{path.name}: days do not continue the panel at day {expect}")
        if feats and f.shape[1:] != feats[0].shape[1:]:
            raise ValueError(f"{path.name}: number of assets or features differs from the dev file")
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(r))):
            raise ValueError(f"{path.name}: non-finite values in the data")
        if not expect <= scored_from < expect + f.shape[0]:
            raise ValueError(f"{path.name}: first scored day lies outside the file")
        if k == 0:
            n_train = f.shape[0]
        feats.append(f)
        rets.append(r)
        first, expect = scored_from, expect + f.shape[0]
    return Panel(np.concatenate(feats), np.concatenate(rets), first, n_train)


# ------------------------------------------------------------------------- arithmetic


def normalise_weights(raw: np.ndarray) -> np.ndarray:
    """Dollar-neutral weights with gross exposure at most 1.

        d = raw - mean(raw);    w = d / sum|d|  if sum|d| > 1  else  d

    Weights whose spread is below 1e-12 of their largest magnitude are treated as "no position"
    (they are equal up to rounding; subtracting the mean would otherwise turn rounding noise into a
    book).  The arithmetic is carried out on raw / max|raw| so that huge finite inputs cannot overflow.
    Raises ValueError for anything that is not a 1-d vector of finite numbers.
    """
    w = np.asarray(raw, dtype=np.float64)
    if w.ndim != 1 or w.size < 2 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be a 1-d vector of at least two finite numbers")
    m = float(np.max(np.abs(w)))
    if m == 0.0:
        return np.zeros_like(w)
    u = w / m
    d = u - u.mean()
    d = d - d.mean()  # second pass removes the rounding residue of the first
    if float(np.max(np.abs(d))) < 1e-12:
        return np.zeros_like(w)
    g = float(np.abs(d).sum())  # gross exposure in units of m: the true gross is m * g
    return d / g if g > 1.0 / m else d * m


def normalise_all(raw: np.ndarray) -> tuple[np.ndarray | None, int | None]:
    """``normalise_weights`` for every day.  Returns (weights, None), or (None, first row that is not finite)."""
    raw = np.asarray(raw, dtype=np.float64)
    weights = np.empty_like(raw)
    for k in range(raw.shape[0]):
        if not np.all(np.isfinite(raw[k])):
            return None, k
        weights[k] = normalise_weights(raw[k])
    return weights, None


def score_weights(weights: np.ndarray, fwd: np.ndarray, cost: float = COST_PER_UNIT_TURNOVER) -> dict[str, np.ndarray]:
    """Daily profit and loss of already normalised weights.

    ``weights[k]`` is held over the day whose return is ``fwd[k]``.  Per day:
    gross = sum_i w*r;  turnover = sum_i |w[k] - w[k-1]| with w[-1] = 0;  net = gross - cost * turnover.
    """
    weights = np.asarray(weights, dtype=np.float64)
    fwd = np.asarray(fwd, dtype=np.float64)
    if weights.shape != fwd.shape or weights.ndim != 2:
        raise ValueError("weights and returns must be [days, assets] arrays of the same shape")
    gross = (weights * fwd).sum(axis=1)
    previous = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    turnover = np.abs(weights - previous).sum(axis=1)
    return {"gross": gross, "turnover": turnover, "net": gross - cost * turnover,
            "exposure": np.abs(weights).sum(axis=1)}


def annualised_sharpe(x: np.ndarray, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """mean / sample standard deviation (ddof=1) * sqrt(periods per year); 0.0 if the series is constant."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return 0.0
    sd = float(x.std(ddof=1))
    if sd == 0.0:
        return 0.0
    return float(x.mean() / sd * math.sqrt(periods_per_year))


def max_drawdown(net: np.ndarray) -> float:
    """Largest peak-to-trough fall of the cumulative (summed, not compounded) net return, as a fraction of capital."""
    curve = np.concatenate([[0.0], np.cumsum(np.asarray(net, dtype=np.float64))])
    return float(np.max(np.maximum.accumulate(curve) - curve))


def metrics(pnl: dict[str, np.ndarray]) -> dict[str, float]:
    """The quantities the health gates and the report read.

    turnover        mean over days of sum|w[t] - w[t-1]| (the entry trade of the first day included)
    gross_exposure  mean over days of sum|w[t]|
    active_fraction share of days with sum|w[t]| >= ACTIVE_GROSS
    max_drawdown    see ``max_drawdown``
    hit_rate        share of days with a positive net return among days with a non-zero net return
    """
    net, gross, turnover, exposure = pnl["net"], pnl["gross"], pnl["turnover"], pnl["exposure"]
    moved = net != 0.0
    return {
        "turnover": float(turnover.mean()),
        "gross_exposure": float(exposure.mean()),
        "active_fraction": float(np.mean(exposure >= ACTIVE_GROSS - 1e-9)),
        "max_drawdown": max_drawdown(net),
        "hit_rate": float(np.mean(net[moved] > 0.0)) if moved.any() else 0.0,
        "gross_sharpe": annualised_sharpe(gross),
        "annual_return": float(net.mean() * PERIODS_PER_YEAR),
        "annual_volatility": float(net.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)) if net.size > 1 else 0.0,
        "annual_cost": float((gross - net).mean() * PERIODS_PER_YEAR),
        "n_days": float(net.size),
    }


def diagnostics(pnl: dict[str, np.ndarray]) -> dict:
    """Extra detail for the dev split only: where the score comes from and how fragile it is."""
    net, gross, turnover = pnl["net"], pnl["gross"], pnl["turnover"]
    mean_turnover = float(turnover.mean())
    total = float(net.sum())
    top5 = float(np.sort(net)[-5:].sum()) if net.size >= 5 else total
    thirds = [annualised_sharpe(part) for part in np.array_split(net, 3)] if net.size >= 6 else []
    return {
        "net_sharpe": annualised_sharpe(net),
        "gross_sharpe": annualised_sharpe(gross),
        "mean_daily_gross_bp": float(gross.mean() * 1e4),
        "mean_daily_cost_bp": float((gross - net).mean() * 1e4),
        "mean_daily_net_bp": float(net.mean() * 1e4),
        # the cost per unit turnover at which the mean net return would be zero
        "breakeven_cost_bp": float(gross.mean() / mean_turnover * 1e4) if mean_turnover > 0 else None,
        "net_sharpe_at_cost_multiple": {str(k): annualised_sharpe(gross - k * COST_PER_UNIT_TURNOVER * turnover)
                                        for k in (0, 1, 2, 3)},
        "net_sharpe_by_third": thirds,
        "share_of_net_return_from_best_5_days": (top5 / total) if total > 0 else None,
        "cost_per_unit_turnover": COST_PER_UNIT_TURNOVER,
    }


# -------------------------------------------------------------------- candidate host


@dataclass
class Failure:
    kind: str                # a key of REASONS
    detail: str = ""         # candidate-controlled text: shown on the dev split only
    day: int | None = None   # scored day on which positions() failed


class _Closed(Exception):
    """The candidate host closed its pipe."""


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = stream.readinto(view[got:])
        if not k:
            raise _Closed()
        got += k
    return bytes(buf)


def run_candidate(candidate: str | Path, features: np.ndarray, fwd: np.ndarray, first: int, n_train: int,
                  budget_s: float = CANDIDATE_BUDGET_S, quiet: bool = True) -> tuple[np.ndarray | None, Failure | None, float]:
    """Ask the candidate for its weights on days ``first .. len(features) - 1``.

    Returns (raw weights [days, N] exactly as the candidate returned them, failure, seconds used).
    Before day t is requested the host process has been sent ``features[:t + 1]`` and ``fwd[:t]`` and
    nothing else; ``fit`` is called once with ``features[:n_train], fwd[:n_train]``.
    ``quiet`` discards the candidate's standard output and error (held-out splits).
    """
    features = np.ascontiguousarray(features, dtype="<f8")
    fwd = np.ascontiguousarray(fwd, dtype="<f8")
    rows, n_assets, n_features = features.shape
    cmd = [sys.executable, str(WORKER), str(candidate), str(n_assets), str(n_features), str(rows)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL if quiet else None)
    expired = threading.Event()

    def expire() -> None:
        expired.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(budget_s, expire)
    timer.daemon = True
    started = time.monotonic()
    timer.start()

    def exchange(op: int, f: np.ndarray, r: np.ndarray, reply_floats: int) -> np.ndarray | Failure | None:
        proc.stdin.write(HEADER.pack(op, f.shape[0], r.shape[0], 0))
        proc.stdin.write(f.tobytes())
        proc.stdin.write(r.tobytes())
        proc.stdin.flush()
        status = _read_exact(proc.stdout, 1)[0]
        if status == STATUS_OK:
            if reply_floats:
                return np.frombuffer(_read_exact(proc.stdout, 8 * reply_floats), dtype="<f8").astype(np.float64)
            return None
        klass = _read_exact(proc.stdout, 1)[0]
        (length,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
        text = _read_exact(proc.stdout, min(length, 1 << 16)).decode("utf-8", "replace")
        return Failure(FAIL_CLASS.get(klass, "protocol"), text)

    weights = np.zeros((rows - first, n_assets), dtype=np.float64)
    failure: Failure | None = None
    day: int | None = None
    try:
        out = exchange(OP_FIT, features[:n_train], fwd[:n_train], 0)
        if isinstance(out, Failure):
            failure = out
        if failure is None and first > 0:
            out = exchange(OP_HISTORY, features[:first], fwd[:first - 1], 0)
            if isinstance(out, Failure):
                failure = out
        if failure is None:
            for t in range(first, rows):
                day = t
                out = exchange(OP_STEP, features[t:t + 1], fwd[max(t - 1, 0):t], n_assets)
                if isinstance(out, Failure):
                    out.day = t
                    failure = out
                    break
                weights[t - first] = out
    except (_Closed, OSError):  # the host is gone: killed by the timer, or it died
        failure = Failure("timeout" if expired.is_set() else "died", day=day)
    finally:
        timer.cancel()
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return (None if failure else weights), failure, time.monotonic() - started


# --------------------------------------------------------------------------- evaluate


def _invalid(failure: Failure, open_split: bool, budget_s: float) -> dict:
    """The result for a rejected candidate.  Candidate-controlled text appears on the dev split only."""
    reason = REASONS.get(failure.kind, REASONS["protocol"])
    if failure.kind == "timeout":
        reason += f" of {budget_s:g} seconds"
    out: dict = {"valid": False, "error": reason}
    if open_split:
        where = f" (day {failure.day})" if failure.day is not None else ""
        lines = [ln.strip() for ln in failure.detail.splitlines() if ln.strip()]
        last = lines[-1][:300] if lines else ""  # a traceback ends with "ExceptionType: message"
        out["error"] = reason + where + (": " + last if last else "")
        out["diagnostics"] = {"failure": failure.kind, "day": failure.day, "traceback_tail": failure.detail[-3000:]}
    return out


def evaluate(candidate: str | Path, split: str, public_dir: str | Path, sealed_dir: str | Path,
             budget_s: float = CANDIDATE_BUDGET_S) -> dict:
    """Score one candidate on one split.  Returns the result object of the evaluator contract."""
    open_split = split == DEV_SPLIT
    panel = load_panel(split, public_dir, sealed_dir)
    if not Path(candidate).is_file():
        return _invalid(Failure("missing"), open_split, budget_s)
    raw, failure, seconds = run_candidate(candidate, panel.features, panel.fwd, panel.first, panel.n_train,
                                          budget_s, quiet=not open_split)
    if failure is not None:
        return _invalid(failure, open_split, budget_s)
    weights, bad_row = normalise_all(raw)
    if weights is None:
        return _invalid(Failure("output", "positions() returned NaN or infinite weights", panel.first + bad_row),
                        open_split, budget_s)
    pnl = score_weights(weights, panel.fwd[panel.first:], COST_PER_UNIT_TURNOVER)
    result: dict = {
        "valid": True, "error": None,
        "score": annualised_sharpe(pnl["net"]),
        "unit_ids": [f"d{t:05d}" for t in range(panel.first, panel.end)],
        "unit_scores": [float(x) for x in pnl["net"]],
        "metrics": metrics(pnl),
        "diagnostics": {},
    }
    if open_split:
        result["diagnostics"] = diagnostics(pnl)
        result["diagnostics"]["candidate_seconds"] = round(seconds, 2)
    return result


def _finite(obj):
    """Replace non-finite floats by None so that the result is always strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="finance-signal evaluator")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--sealed", required=True)
    ap.add_argument("--budget", type=float, default=CANDIDATE_BUDGET_S, help="candidate time budget in seconds")
    args = ap.parse_args(argv)
    try:
        result = evaluate(args.candidate, args.split, args.public, args.sealed, args.budget)
    except Exception as exc:  # the evaluator's own failure (bad data files, unknown split): say so, never crash silently
        result = {"valid": False, "error": f"evaluator error: {type(exc).__name__}: {exc}"[:600]}
    Path(args.out).write_text(json.dumps(_finite(result), allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
