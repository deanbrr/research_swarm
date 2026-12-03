# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Frozen evaluator of the nonlinear-forecast example: rolling-origin, point-in-time, scaled absolute error.

    {python} evaluate.py --candidate <file|dir> --split <name> --out <result.json> --public <dir> --sealed <dir>

What is scored
--------------
A candidate is a Python file with ``predict(history)`` and, optionally, ``fit(train)`` (see
CANDIDATE.md).  The forecast origins of a split are every fourth week.  For every origin ``t``, in
time order, the candidate gets

* ``history``: the 12 series, the 3 drivers and the week index for weeks ``0 .. t`` (the origin included)

and returns a forecast ``[n_series, 4]`` for weeks ``t+1 .. t+4``.  Nothing about a week after the
origin is handed over: there are no covariates known in advance.

Point in time, by construction
------------------------------
The candidate runs in a second process (this file started with ``--worker``).  That process is
sent the public period for ``fit``, the history up to the first origin, and then the new weeks of
history per origin.  The values it will be scored on are never sent, so they do not exist in the
candidate's address space: there is nothing for a look-ahead to find, however the candidate goes
about looking.  Every array handed to the candidate is a fresh copy.

Score
-----
    scale[s, h] = mean over the public period of |series[s, w + h] - series[s, w]|     (in-sample last-value error)
    unit(t)     = - mean over usable cells (s, h) of |series[s, t + h] - forecast[s, h]| / scale[s, h]
    score       = mean over origins of unit(t)                                         (higher is better)

This is a negative MASE (Hyndman & Koehler 2006) in which every horizon has its own last-value
scaling, averaged over series and horizons at each origin, so the last-value forecast scores about
-1 at every horizon.  Origins are four weeks apart and the horizon is four weeks, so the target
weeks of two origins never overlap.  A cell is *usable* when the forecast is finite and at most
``FORECAST_CAP`` in absolute value.  Unusable cells are left out of the mean, which is exactly why
they are reported: ``coverage`` (share of series with a complete forecast) and
``bad_forecast_share`` are health-gated in the contract, so leaving the hard series out raises the
score and loses the release.

Held-out splits
---------------
On every split except the dev split the result says nothing that the candidate can shape: its
prints are discarded and a failure is reported as one fixed sentence, which names the stage
(import, fit or predict), says that some origin had no usable forecast, or reads "the candidate
exceeded the time budget of <N> s" (N is ``--time-budget``).  A candidate is handed held-out
history at prediction time, and an error message is the easiest way to carry it out.

In-process runner
-----------------
``run_candidate`` / ``evaluate_candidate`` call a candidate object directly, in this process.  They
exist for tests and for simulation studies that run thousands of evaluations; the command line
never uses them.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import threading
import traceback
import zlib
from pathlib import Path

import numpy as np

HORIZON = 4
STEP = 4  # weeks between forecast origins
DEV_SPLIT = "train"
DEV_FIRST_TARGET = 312  # dev origins cover the second half of the public period: history is never shorter than 312 weeks
MIN_HISTORY = 8  # weeks of history a split's first origin must have (the shipped splits have at least 312)
FORECAST_CAP = 1e6
TIME_BUDGET_S = 240.0
PANEL_KEYS = ("series", "drivers")  # [n_rows, n_weeks]
CALENDAR_KEYS = ("week",)  # [n_weeks]
N_TERCILES = 3
STAGES = ("import", "fit", "predict")
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
WITHHELD = "details are withheld on held-out splits; reproduce it on the dev split"
MAX_HEADER = 1 << 16
MAX_MESSAGE = 1 << 30


class EvaluationError(Exception):
    """The candidate cannot be scored.  The message becomes the result's ``error``."""

    def __init__(self, message: str, stage: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage


# --------------------------------------------------------------------------------- data


def naive_scale(series: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """In-sample mean absolute error of the last-value forecast, per series and horizon: [n_series, horizon].

        scale[s, h-1] = (1 / (T - h)) * sum_{w = 0 .. T-1-h} |y[s, w + h] - y[s, w]|

    The MASE denominator of Hyndman & Koehler (2006), "Another look at measures of forecast
    accuracy", taken at every horizon separately instead of at one step only.  ``series`` is
    [n_series, T].  Raises ``EvaluationError`` when T <= horizon or when a series does not move at
    some horizon (scale 0), because a scaled error is then undefined.
    """
    y = np.asarray(series, dtype=float)
    if y.ndim != 2 or y.shape[1] <= horizon:
        raise EvaluationError("the scaling period is shorter than the horizon")
    scale = np.stack([np.abs(y[:, h:] - y[:, :-h]).mean(axis=1) for h in range(1, horizon + 1)], axis=1)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise EvaluationError("a series has a zero or undefined last-value scale")
    return scale


def driver_cuts(drivers: np.ndarray) -> np.ndarray:
    """Tercile boundaries of each driver over the public period: [n_drivers, 2] (used by the dev breakdowns only)."""
    return np.quantile(np.asarray(drivers, dtype=float), [1.0 / 3.0, 2.0 / 3.0], axis=1).T


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise EvaluationError(f"evaluator data file is missing: {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_split(public_dir: str | Path, sealed_dir: str | Path | None, split: str) -> dict:
    """Everything needed to score one split, with nothing dated after its last target week.

    Returns ``{"data", "train", "scale", "cuts", "origins", "held_out", "split"}``.  ``data`` holds
    the full timeline up to the split's last target week (on the placebo split ``series`` is those
    weeks shuffled within each series, from the split's target file); ``train`` is the public period
    (what ``fit`` receives); ``scale`` and ``cuts`` are always computed from the real public period;
    ``origins`` are the forecast origins ``first_target - 1, first_target - 1 + STEP, ...``.
    """
    train = _load_npz(Path(public_dir) / "train.npz")
    for key in PANEL_KEYS + CALENDAR_KEYS:
        if key not in train:
            raise EvaluationError(f"train.npz has no array {key!r}")
    data = {k: np.asarray(train[k], dtype=float) for k in PANEL_KEYS}
    data.update({k: np.asarray(train[k], dtype=np.int64) for k in CALENDAR_KEYS})
    if any(data[k].ndim != 2 for k in PANEL_KEYS) or any(data[k].ndim != 1 for k in CALENDAR_KEYS):
        raise EvaluationError("evaluator data arrays have inconsistent shapes")
    n_public = data["series"].shape[1]
    rows = {k: data[k].shape[0] for k in PANEL_KEYS}
    train_view = {k: v.copy() for k, v in data.items()}
    scale = naive_scale(data["series"], HORIZON)
    cuts = driver_cuts(data["drivers"])

    if split == DEV_SPLIT:
        first, last = DEV_FIRST_TARGET, n_public - 1
    else:
        if not sealed_dir:
            raise EvaluationError(f"split {split!r} needs the sealed data directory")
        sealed = Path(sealed_dir)
        if not (sealed / "splits.json").is_file():
            raise EvaluationError("evaluator data file is missing: splits.json")
        with open(sealed / "splits.json", "r", encoding="utf-8") as fh:
            layout = json.load(fh)
        if layout.get("horizon", HORIZON) != HORIZON or layout.get("step", STEP) != STEP:
            raise EvaluationError("splits.json was written for another horizon or origin spacing than this evaluator scores")
        spec = layout.get("splits", {}).get(split)
        if not isinstance(spec, dict):
            raise EvaluationError(f"unknown split {split!r}")
        first, last = int(spec["first_target"]), int(spec["last_target"])
        later = _load_npz(sealed / "future.npz")
        for k in PANEL_KEYS:
            data[k] = np.concatenate([data[k], np.asarray(later[k], dtype=float)], axis=1)
        for k in CALENDAR_KEYS:
            data[k] = np.concatenate([data[k], np.asarray(later[k], dtype=np.int64)])
        for k in PANEL_KEYS:
            data[k] = np.ascontiguousarray(data[k][:, : last + 1])
        for k in CALENDAR_KEYS:
            data[k] = np.ascontiguousarray(data[k][: last + 1])
        if spec.get("targets"):  # placebo: the series of weeks 0 .. last, shuffled within those weeks; the drivers stay
            name = str(spec["targets"])
            if Path(name).name != name:
                raise EvaluationError("splits.json names a target file outside the sealed directory")
            shuffled = _load_npz(sealed / name)
            if shuffled["series"].shape != data["series"].shape:
                raise EvaluationError("placebo targets do not cover exactly weeks 0 to the split's last target week")
            data["series"] = np.ascontiguousarray(shuffled["series"], dtype=float)

    n_weeks = data["series"].shape[1]
    if any(data[k].shape != (rows[k], n_weeks) for k in PANEL_KEYS) or any(data[k].shape != (n_weeks,) for k in CALENDAR_KEYS):
        raise EvaluationError("evaluator data arrays have inconsistent shapes")
    if not np.array_equal(data["week"], np.arange(n_weeks)):
        raise EvaluationError("evaluator data weeks are not consecutive from 0")
    if not all(np.all(np.isfinite(data[k])) for k in PANEL_KEYS):
        raise EvaluationError("evaluator data contain non-finite values")
    if not (MIN_HISTORY <= first and first + HORIZON - 1 <= last <= n_weeks - 1):
        raise EvaluationError(f"split {split!r} has an impossible week range")
    origins = np.arange(first - 1, last - HORIZON + 1, STEP)
    return {"data": data, "train": train_view, "scale": scale, "cuts": cuts, "origins": origins,
            "held_out": split != DEV_SPLIT, "split": split}


def history_view(data: dict, origin: int) -> dict:
    """Fresh copies of every array for weeks ``0 .. origin`` (what is known at the origin)."""
    stop = int(origin) + 1
    out = {k: np.array(data[k][:, :stop], dtype=float) for k in PANEL_KEYS}
    out.update({k: np.array(data[k][:stop], dtype=np.int64) for k in CALENDAR_KEYS})
    return out


def train_view(bundle: dict) -> dict:
    """A fresh copy of the public period, in the layout of ``history``."""
    return {k: np.array(v) for k, v in bundle["train"].items()}


def actuals(bundle: dict) -> np.ndarray:
    """Realised values [n_origins, n_series, HORIZON]: entry [i, s, h] is week ``origins[i] + 1 + h``."""
    idx = bundle["origins"][:, None] + 1 + np.arange(HORIZON)[None, :]
    return np.transpose(bundle["data"]["series"][:, idx], (1, 0, 2))


def _fingerprint(bundle: dict) -> int:
    crc = 0
    for group in (bundle["data"], bundle["train"]):
        for key in sorted(group):
            crc = zlib.crc32(np.ascontiguousarray(group[key]).tobytes(), crc)
    return zlib.crc32(np.ascontiguousarray(bundle["scale"]).tobytes(), crc)


# ----------------------------------------------------------------------- candidate calls


def _guarded(stage: str, what: str, quiet: bool, call):
    """Run candidate code; turn anything it raises into an ``EvaluationError`` carrying ``stage``.

    ``quiet`` (held-out splits): prints are swallowed and the error names only the stage.  The
    exception's type, its message and the origin at which it was raised are all chosen by the
    candidate, so each of them could carry held-out data out to its author.
    """
    try:
        if quiet:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                return call()
        return call()
    except EvaluationError as exc:
        if quiet:
            raise EvaluationError(f"the candidate failed during {stage}; {WITHHELD}", stage) from None
        raise EvaluationError(f"{what}: {exc}", stage) from None
    except BaseException as exc:  # candidates may raise anything, SystemExit and KeyboardInterrupt included
        if quiet:
            raise EvaluationError(f"the candidate failed during {stage}; {WITHHELD}", stage) from None
        traceback.print_exc()
        try:
            detail = f"{type(exc).__name__}: {exc}"
        except BaseException:
            detail = type(exc).__name__
        raise EvaluationError(f"{what}: {detail[:400]}", stage) from None


def load_candidate(path: str | Path, quiet: bool = False):
    """Import a candidate file (or ``candidate.py`` inside a candidate directory) as a module."""
    p = Path(path)
    entry = p / "candidate.py" if p.is_dir() else p
    if not entry.is_file():
        raise EvaluationError("candidate file not found (a candidate directory needs candidate.py)", "import")
    spec = importlib.util.spec_from_file_location("swarm_candidate", str(entry))
    if spec is None or spec.loader is None:
        raise EvaluationError("the candidate is not an importable Python file", "import")
    module = importlib.util.module_from_spec(spec)
    folder = str(entry.parent.resolve())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    sys.modules["swarm_candidate"] = module
    _guarded("import", "importing the candidate", quiet, lambda: spec.loader.exec_module(module))
    return module


def candidate_functions(candidate, quiet: bool):
    """``(fit or None, predict)`` of a candidate object, or an ``EvaluationError`` of stage import."""
    predict = getattr(candidate, "predict", None)
    fit = getattr(candidate, "fit", None)
    if not callable(predict):
        problem = "the candidate defines no predict(history) function"
    elif fit is not None and not callable(fit):
        problem = "the candidate's fit is not a function"
    else:
        return fit, predict
    raise EvaluationError(f"the candidate failed during import; {WITHHELD}" if quiet else problem, "import")


def as_forecast(raw, n_series: int) -> np.ndarray:
    """A candidate's return value as a float array [n_series, HORIZON], or an ``EvaluationError``."""
    arr = np.asarray(raw)
    if arr.dtype.kind not in "fiub":
        raise EvaluationError(f"predict must return real numbers, got dtype {arr.dtype}")
    if arr.shape != (n_series, HORIZON):
        raise EvaluationError(f"predict must return an array of shape [{n_series}, {HORIZON}], got {list(arr.shape)}")
    return np.array(arr, dtype=float)


def run_candidate(candidate, bundle: dict, quiet: bool | None = None) -> np.ndarray:
    """In-process runner: call ``fit`` once and ``predict`` once per origin, in time order.

    Returns the forecasts [n_origins, n_series, HORIZON] exactly as the candidate gave them (NaN and
    inf included; ``score_forecasts`` decides what is usable).  The candidate shares this process
    with the data it is scored on, so this runner is for trusted objects only (tests, simulation
    studies); candidates of unknown origin go through ``run_candidate_isolated``.
    """
    quiet = bundle["held_out"] if quiet is None else quiet
    fit, predict = candidate_functions(candidate, quiet)
    data, origins = bundle["data"], bundle["origins"]
    n_series = data["series"].shape[0]
    before = _fingerprint(bundle)
    if fit is not None:
        _guarded("fit", "calling fit(train)", quiet, lambda: fit(train_view(bundle)))
    out = np.empty((origins.size, n_series, HORIZON))
    for i, origin in enumerate(origins):
        out[i] = _guarded(
            "predict", f"calling predict at origin {i + 1} of {origins.size} (week {int(origin)})", quiet,
            lambda: as_forecast(predict(history_view(data, origin)), n_series))
    if _fingerprint(bundle) != before:
        raise EvaluationError("the evaluator's data changed while the candidate ran; the result is void")
    return out


# ------------------------------------------------------------------- the worker process


def _send(stream, header: dict, arrays: dict | None = None) -> None:
    """One message: a JSON header line naming the arrays that follow, then their raw bytes."""
    blobs = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    header = dict(header, arrays=[[k, a.dtype.str, list(a.shape)] for k, a in blobs.items()])
    stream.write(json.dumps(header).encode("utf-8") + b"\n")
    for a in blobs.values():
        stream.write(a.tobytes())
    stream.flush()


def _receive(stream, max_bytes: int = MAX_MESSAGE):
    """Read one message.  ``None`` at end of stream; ``ValueError`` when it is not a well-formed message.

    Nothing in a message is executed or unpickled: arrays are rebuilt from a dtype string restricted
    to plain numbers, a shape and that many bytes, and the total size is capped before it is read.
    """
    line = stream.readline(MAX_HEADER)
    if not line:
        return None
    if not line.endswith(b"\n"):
        raise ValueError("unterminated header")
    header = json.loads(line.decode("utf-8"))
    if not isinstance(header, dict) or not isinstance(header.get("arrays"), list):
        raise ValueError("malformed header")
    arrays, total = {}, 0
    for item in header["arrays"]:
        if not (isinstance(item, list) and len(item) == 3 and isinstance(item[0], str) and isinstance(item[1], str)
                and isinstance(item[2], list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in item[2])):
            raise ValueError("malformed array description")
        name, dtype, shape = item
        if dtype not in ("<f8", "<i8"):
            raise ValueError("unexpected array type")
        count = 1
        for d in shape:
            count *= d
        total += count * 8
        if total > max_bytes:
            raise ValueError("message too large")
        raw = stream.read(count * 8)
        if len(raw) != count * 8:
            return None
        arrays[name] = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    return header, arrays


class _HistoryBuffer:
    """The worker's copy of what has been observed so far; grows by the weeks it is sent."""

    def __init__(self, arrays: dict, capacity: int) -> None:
        self.length = int(arrays["week"].shape[0])
        capacity = max(int(capacity), self.length)
        self.panel = {k: np.empty((arrays[k].shape[0], capacity)) for k in PANEL_KEYS}
        self.calendar = {k: np.empty(capacity, dtype=np.int64) for k in CALENDAR_KEYS}
        for k in PANEL_KEYS:
            self.panel[k][:, : self.length] = arrays[k]
        for k in CALENDAR_KEYS:
            self.calendar[k][: self.length] = arrays[k]

    def append(self, arrays: dict) -> None:
        extra = int(arrays["new_week"].shape[0])
        if self.length + extra > self.calendar["week"].shape[0]:
            raise ValueError("history buffer overflow")
        for k in PANEL_KEYS:
            self.panel[k][:, self.length : self.length + extra] = arrays["new_" + k]
        for k in CALENDAR_KEYS:
            self.calendar[k][self.length : self.length + extra] = arrays["new_" + k]
        self.length += extra

    def view(self) -> dict:
        out = {k: np.array(v[:, : self.length], dtype=float) for k, v in self.panel.items()}
        out.update({k: np.array(v[: self.length], dtype=np.int64) for k, v in self.calendar.items()})
        return out


def worker_main(candidate_path: str, quiet: bool) -> int:
    """Child process: import the candidate, then answer ``init`` / ``history`` / ``predict`` messages.

    The protocol runs over the original stdin and stdout.  Before any candidate code is imported both
    are replaced (stdin by the null device, stdout by stderr, or by the null device on held-out
    splits), so nothing the candidate prints can reach, or be mistaken for, the protocol stream.
    """
    sys.dont_write_bytecode = True  # importing the candidate must not leave a __pycache__ next to it
    inbox, outbox = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null if quiet else 2, 1)
    if quiet:
        os.dup2(null, 2)
    random.seed(0)
    np.random.seed(0)
    fit = predict = history = None
    step = 0
    while True:
        try:
            message = _receive(inbox)
        except (ValueError, UnicodeDecodeError):
            return 2
        if message is None:
            return 0
        header, arrays = message
        try:
            op = header.get("op")
            if op == "init":
                fit, predict = candidate_functions(load_candidate(candidate_path, quiet), quiet)
                if fit is not None:
                    _guarded("fit", "calling fit(train)", quiet, lambda: fit(dict(arrays)))
                _send(outbox, {"ok": True})
            elif op == "history" and predict is not None:
                history = _HistoryBuffer(arrays, int(header.get("capacity", 0)))
                _send(outbox, {"ok": True})
            elif op == "predict" and history is not None:
                history.append(arrays)
                step += 1
                n_series, total = history.panel["series"].shape[0], int(header.get("of", 0))
                what = f"calling predict at origin {step} of {total} (week {int(history.calendar['week'][history.length - 1])})"
                forecast = _guarded("predict", what, quiet, lambda: as_forecast(predict(history.view()), n_series))
                _send(outbox, {"ok": True}, {"forecast": forecast})
            else:
                return 2
        except EvaluationError as exc:
            _send(outbox, {"ok": False, "stage": exc.stage or "predict", "detail": "" if quiet else str(exc)})
        except (KeyError, ValueError, TypeError):
            return 2


def run_candidate_isolated(candidate_path: str | Path, bundle: dict, budget_s: float = TIME_BUDGET_S) -> np.ndarray:
    """Run a candidate file in a worker process that is only ever sent what is known at each origin.

    Returns the forecasts [n_origins, n_series, HORIZON].  The worker is killed when ``budget_s``
    seconds have passed, whatever it is doing.  Its replies are validated before use (a reply is a
    status and, for a forecast, exactly ``n_series * HORIZON`` float64 values) and never executed.
    """
    quiet = bool(bundle["held_out"])
    data, origins, train = bundle["data"], bundle["origins"], bundle["train"]
    n_series = data["series"].shape[0]
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(candidate_path), "quiet" if quiet else "loud"]
    env = dict(os.environ)
    env.update({name: "1" for name in THREAD_LIMITS})  # one thread: the same bits on every run, whatever the machine is doing
    env["PYTHONHASHSEED"] = "0"  # the same order of iteration over sets of strings, however the evaluator was started
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL if quiet else None, env=env)
    expired = threading.Event()

    def expire() -> None:
        expired.set()
        proc.kill()

    timer = threading.Timer(max(0.1, float(budget_s)), expire)
    timer.daemon = True
    timer.start()

    def failed(stage: str, detail: str) -> EvaluationError:
        if expired.is_set():
            return EvaluationError(f"the candidate exceeded the time budget of {float(budget_s):g} s")
        if quiet:
            where = stage if stage in STAGES else "import or fit"
            return EvaluationError(f"the candidate failed during {where}; {WITHHELD}", stage)
        return EvaluationError(detail[:600], stage)

    def ask(header: dict, arrays: dict, stage: str) -> dict:
        try:
            _send(proc.stdin, header, arrays)
            reply = _receive(proc.stdout, max_bytes=n_series * HORIZON * 8)
        except (OSError, ValueError, UnicodeDecodeError):
            reply = None
        if reply is None:
            raise failed(stage, f"the candidate's process ended during {stage} (a crash, an exit call, or a malformed reply)")
        head, got = reply
        if head.get("ok") is True:
            return got
        raise failed(str(head.get("stage")), str(head.get("detail") or "the candidate failed"))

    out = np.empty((origins.size, n_series, HORIZON))
    try:
        ask({"op": "init"}, train, "import or fit")
        first = int(origins[0])
        start = {k: data[k][:, : first + 1] for k in PANEL_KEYS}
        start.update({k: data[k][: first + 1] for k in CALENDAR_KEYS})
        ask({"op": "history", "capacity": int(origins[-1]) + 1}, start, "predict")
        known = first + 1  # weeks 0 .. known-1 are in the worker
        for i, origin in enumerate(origins):
            t = int(origin)
            step = {"new_" + k: data[k][:, known : t + 1] for k in PANEL_KEYS}
            step.update({"new_" + k: data[k][known : t + 1] for k in CALENDAR_KEYS})
            known = t + 1
            got = ask({"op": "predict", "of": int(origins.size)}, step, "predict")
            forecast = got.get("forecast")
            if forecast is None or forecast.dtype != np.float64 or forecast.shape != (n_series, HORIZON):
                raise failed("predict", "the candidate's process sent a malformed forecast")
            out[i] = forecast
    finally:
        timer.cancel()
        for stream in (proc.stdin, proc.stdout):
            with contextlib.suppress(OSError):
                stream.close()
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return out


# ------------------------------------------------------------------------------ scoring


def usable_cells(forecasts: np.ndarray) -> np.ndarray:
    """True where a forecast can be scored: finite and at most ``FORECAST_CAP`` in absolute value."""
    f = np.asarray(forecasts, dtype=float)
    with np.errstate(all="ignore"):
        return np.isfinite(f) & (np.abs(f) <= FORECAST_CAP)


def score_forecasts(forecasts: np.ndarray, actual: np.ndarray, scale: np.ndarray) -> dict:
    """Unit scores and health metrics from forecasts and realised values, both [n_origins, n_series, H].

        q[i, s, h] = |actual[i, s, h] - forecasts[i, s, h]| / scale[s, h]       (scaled absolute error)
        unit[i]    = - mean of q[i] over the usable cells of origin i
        score      = mean of unit                                               (negative MASE)
        mase_h     = mean of q[:, :, h-1] over the usable cells of horizon h
        coverage   = share of (origin, series) pairs whose H forecasts are all usable
        bad_forecast_share = share of cells that are not usable (NaN, inf, beyond the cap)

    ``scale`` is [n_series, H].  Unusable cells are excluded, never imputed: the health gates on
    ``coverage`` and ``bad_forecast_share`` are what makes excluding them unprofitable.  Raises
    ``EvaluationError`` when an origin has no usable cell (its unit score would be undefined).
    """
    f = np.asarray(forecasts, dtype=float)
    a = np.asarray(actual, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if f.ndim != 3 or f.shape != a.shape or scale.shape != f.shape[1:]:
        raise EvaluationError("forecasts, actuals and scale have inconsistent shapes")
    ok = usable_cells(f)
    with np.errstate(all="ignore"):
        q = np.where(ok, np.abs(np.where(ok, f, 0.0) - a) / scale[None, :, :], 0.0)
    per_origin = ok.sum(axis=(1, 2))
    if np.any(per_origin == 0):
        raise EvaluationError(f"{int((per_origin == 0).sum())} origin(s) have no usable forecast at all")
    unit = -(q.sum(axis=(1, 2)) / per_origin)
    per_h_n = ok.sum(axis=(0, 1))
    per_h = [float(q[:, :, h].sum() / per_h_n[h]) if per_h_n[h] else None for h in range(f.shape[2])]
    n_pairs = f.shape[0] * f.shape[1]
    metrics = {
        "mase": float(-unit.mean()),
        "coverage": float(np.count_nonzero(ok.all(axis=2))) / n_pairs,
        "bad_forecast_share": float(ok.size - np.count_nonzero(ok)) / ok.size,
        "n_origins": int(f.shape[0]), "n_series": int(f.shape[1]),
    }
    for h, value in enumerate(per_h, start=1):
        metrics[f"mase_h{h}"] = value
    return {"unit_scores": unit, "score": float(unit.mean()), "metrics": metrics, "scaled_errors": q, "usable": ok}


def _masked_mean(q: np.ndarray, ok: np.ndarray, where: np.ndarray) -> float | None:
    sel = ok & where
    n = int(np.count_nonzero(sel))
    return float(q[sel].sum() / n) if n else None


def dev_diagnostics(bundle: dict, scored: dict) -> dict:
    """Error breakdowns for the dev split (all computed from public data)."""
    data, origins, cuts = bundle["data"], bundle["origins"], bundle["cuts"]
    q, ok = scored["scaled_errors"], scored["usable"]
    series = np.arange(q.shape[1])[None, :, None]
    horizon = np.arange(q.shape[2])[None, None, :]
    by_series = [_masked_mean(q, ok, series == s) for s in range(q.shape[1])]
    by_series_and_horizon = [[_masked_mean(q, ok, (series == s) & (horizon == h)) for h in range(q.shape[2])]
                             for s in range(q.shape[1])]
    by_driver = []
    for k in range(data["drivers"].shape[0]):
        tercile = np.searchsorted(cuts[k], data["drivers"][k, origins], side="right")  # 0, 1 or 2 per origin
        by_driver.append([_masked_mean(q, ok, tercile[:, None, None] == level) for level in range(N_TERCILES)])
    return {
        "mase_by_series": by_series,
        "mase_by_series_and_horizon": by_series_and_horizon,
        "mase_by_driver_tercile": by_driver,
        "first_origin_week": int(origins[0]), "last_origin_week": int(origins[-1]),
        "note": "mase_by_series_and_horizon[s][h-1] is series s at horizon h; mase_by_driver_tercile[k] is the error over "
                "all series when driver k, in the origin week, was in the lowest, middle and highest third of its public "
                "values; a scaled error of 1 equals the last-value forecast's error on that series and horizon over the "
                "public period",
    }


def result_from_forecasts(bundle: dict, forecasts: np.ndarray) -> dict:
    """The evaluator's result object for a full set of forecasts.

    On a held-out split an origin without any usable forecast makes the evaluation invalid with one
    fixed sentence: at how many origins a candidate returns nothing usable is the candidate's to
    choose, so the count that ``score_forecasts`` reports could carry out what it was shown.
    """
    if bundle["held_out"] and not usable_cells(forecasts).any(axis=(1, 2)).all():
        raise EvaluationError(f"the candidate gave no usable forecast at one or more origins; {WITHHELD}")
    scored = score_forecasts(forecasts, actuals(bundle), bundle["scale"])
    result = {
        "valid": True, "error": None, "score": scored["score"],
        "unit_ids": [f"w{int(t):04d}" for t in bundle["origins"]],
        "unit_scores": [float(u) for u in scored["unit_scores"]],
        "metrics": scored["metrics"], "diagnostics": {},
    }
    if not bundle["held_out"]:
        result["diagnostics"] = dev_diagnostics(bundle, scored)
    return result


def evaluate_candidate(candidate, bundle: dict, quiet: bool | None = None) -> dict:
    """Score a candidate object in this process (see ``run_candidate`` for when that is appropriate)."""
    return result_from_forecasts(bundle, run_candidate(candidate, bundle, quiet))


def evaluate(candidate_path: str | Path, split: str, public_dir: str | Path, sealed_dir: str | Path | None,
             isolate: bool = True, budget_s: float = TIME_BUDGET_S) -> dict:
    """The whole evaluation as one function: never raises, always returns a result object.

    ``isolate=True`` (what the command line does) runs the candidate in the worker process;
    ``isolate=False`` imports it into this process.
    """
    try:
        bundle = load_split(public_dir, sealed_dir, split)
        entry = Path(candidate_path) / "candidate.py" if Path(candidate_path).is_dir() else Path(candidate_path)
        if not entry.is_file():
            raise EvaluationError("candidate file not found (a candidate directory needs candidate.py)")
        if isolate:
            forecasts = run_candidate_isolated(entry, bundle, budget_s)
        else:
            forecasts = run_candidate(load_candidate(entry, quiet=bundle["held_out"]), bundle)
        return result_from_forecasts(bundle, forecasts)
    except EvaluationError as exc:
        return {"valid": False, "error": str(exc)}
    except BaseException as exc:  # a defect of the evaluator or its data, not of the candidate
        return {"valid": False, "error": f"evaluator failure ({type(exc).__name__}); the candidate was not scored"}


# ---------------------------------------------------------------------------------- cli


def write_result(path: str | Path, result: dict) -> None:
    """Write the result as strict JSON, replacing the file in one step."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        text = json.dumps(result, allow_nan=False)
    except (TypeError, ValueError):
        text = json.dumps({"valid": False, "error": "evaluator failure (result not serialisable); the candidate was not scored"})
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, target)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker"]:
        if len(argv) != 3 or argv[2] not in ("quiet", "loud"):
            return 2
        sys.argv = [sys.argv[0]]
        return worker_main(argv[1], argv[2] == "quiet")
    ap = argparse.ArgumentParser(description="Score a nonlinear-forecast candidate on one split.")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--sealed", default=None)
    ap.add_argument("--time-budget", type=float, default=TIME_BUDGET_S, help="seconds the candidate may use in total")
    args = ap.parse_args(argv)
    write_result(args.out, evaluate(args.candidate, args.split, args.public, args.sealed, isolate=True, budget_s=args.time_budget))
    return 0


if __name__ == "__main__":
    sys.exit(main())
