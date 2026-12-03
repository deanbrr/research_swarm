# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Frozen evaluator of the trade-check example: one call per trading day, six probabilities per ticket.

    {python} evaluate.py --candidate <file|dir> --split <name> --out <result.json> --public <dir> --sealed <dir>

What is scored
--------------
A candidate is a Python file with ``check(day)`` and, optionally, ``fit(train)`` (see CANDIDATE.md).
For every trading day of the split, in time order, the candidate gets

* the day's market and the previous day's market,
* the book as it stood at the start of the day (every earlier ticket in its corrected form),
* the desk limits, and
* the day's tickets in booking order, without their labels,

and returns an array ``[n_tickets, 6]``: for each ticket the probabilities of clean, price, side,
size, duplicate and stale.  This program never prices anything.  It compares probabilities with labels.

Point in time, by construction
------------------------------
The candidate runs in a second process (this file started with ``--worker``).  That process is sent
the public period with its labels for ``fit`` and then, day by day, exactly the four things listed
above.  The labels it is scored on are never sent, and neither is any later day, so they do not exist
in the candidate's address space.  Every array handed to the candidate is a fresh copy.

Score
-----
    usable row   finite, no negative entry, entries sum to 1 within ROW_TOLERANCE
    ticket score = - sum over the six classes of (probability - truth)^2     (minus the Brier score, 0 to -2)
                   WORST_SCORE (-2) for a row that is not usable
    unit(day)    = mean ticket score of the day's tickets
    score        = mean over days of unit(day)                                (higher is better)

A row that is not usable is never left out: it is scored as the worst answer there is, and it is
counted.  ``coverage`` (share of tickets with a usable row) and ``bad_output_share`` (share of days
with at least one unusable row) are health-gated in the contract, so a checker that gives no answer
for the tickets it finds hard loses the release even where it would win the comparison.

Held-out splits
---------------
On every split except the dev split the result says nothing that the candidate can shape: its prints
are discarded and a failure is reported as one fixed sentence naming the stage (import, fit or check).
A candidate is handed held-out tickets, and an error message is the easiest way to carry them out.

In-process runner
-----------------
``run_candidate`` / ``evaluate_candidate`` call a candidate object directly, in this process.  They
exist for tests and for simulation studies that run thousands of evaluations; the command line never
uses them.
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

CLASSES = ("clean", "price", "side", "size", "duplicate", "stale")
N_CLASSES = len(CLASSES)
DEV_SPLIT = "train"
ROW_TOLERANCE = 1e-6
WORST_SCORE = -2.0
ALARM = 0.5  # the threshold of the dev diagnostics
TIME_BUDGET_S = 180.0
MARKET_KEYS = ("spot", "carry", "atm_vol", "skew", "curv")  # per day: [n_underlyings] (atm_vol: [n_underlyings, n_pillars])
TICKET_KEYS = ("seq", "ref", "desk", "counterparty", "underlying", "product", "side", "quantity", "strike",
               "expiry_days", "premium", "purpose")  # what a candidate is shown of a ticket
BOOK_KEYS = ("desk", "counterparty", "underlying", "product", "side", "quantity", "strike", "expiry_days", "premium")
FLOAT_KEYS = ("quantity", "strike", "premium")
TABLE_KEYS = (("market_day", "tenor_days", "limits") + MARKET_KEYS + ("ticket_day", "ticket_label")
              + tuple("ticket_" + k for k in TICKET_KEYS) + ("book_first_day", "book_expiry_day")
              + tuple("book_" + k for k in BOOK_KEYS if k != "expiry_days"))
STAGES = ("import", "fit", "check")
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
WITHHELD = "details are withheld on held-out splits; reproduce it on the dev split"
CALIBRATION_EDGES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0)
MAX_HEADER = 1 << 16
MAX_MESSAGE = 1 << 30


class EvaluationError(Exception):
    """The candidate cannot be scored.  The message becomes the result's ``error``."""

    def __init__(self, message: str, stage: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage


# --------------------------------------------------------------------------------- data


def _is_float(key: str) -> bool:
    return key in MARKET_KEYS or key == "limits" or key.split("_", 1)[-1] in FLOAT_KEYS


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise EvaluationError(f"evaluator data file is missing: {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _as_tables(raw: dict) -> dict[str, np.ndarray]:
    """The arrays of a data file in the evaluator's types: float64 for prices and sizes, int64 for the rest."""
    for key in TABLE_KEYS:
        if key not in raw:
            raise EvaluationError(f"a data file has no array {key!r}")
    return {k: np.ascontiguousarray(raw[k], dtype=(np.float64 if _is_float(k) else np.int64)) for k in TABLE_KEYS}


def _check_tables(t: dict) -> None:
    """Refuse data the scoring would be meaningless on (wrong shapes, gaps, unsorted tickets, bad labels)."""
    n_market, n_tickets, n_book = t["market_day"].shape[0], t["ticket_day"].shape[0], t["book_first_day"].shape[0]
    n_und = t["spot"].shape[1] if t["spot"].ndim == 2 else -1
    shapes_ok = (t["market_day"].ndim == 1 and n_und > 0 and t["tenor_days"].ndim == 1 and t["limits"].ndim == 2
                 and t["limits"].shape[1] == n_und
                 and all(t[k].shape == (n_market, n_und) for k in MARKET_KEYS if k != "atm_vol")
                 and t["atm_vol"].shape == (n_market, n_und, t["tenor_days"].shape[0])
                 and all(t[k].shape == (n_tickets,) for k in TABLE_KEYS if k.startswith("ticket_"))
                 and all(t[k].shape == (n_book,) for k in TABLE_KEYS if k.startswith("book_")))
    if not shapes_ok:
        raise EvaluationError("evaluator data arrays have inconsistent shapes")
    if n_market < 2 or not np.array_equal(t["market_day"], np.arange(n_market)):
        raise EvaluationError("evaluator data: market days are not consecutive from 0")
    if not all(np.all(np.isfinite(t[k])) for k in TABLE_KEYS if _is_float(k)):
        raise EvaluationError("evaluator data contain non-finite values")
    day, seq = t["ticket_day"], t["ticket_seq"]
    if n_tickets == 0 or day.min() < 1 or np.any(np.diff(day) < 0):
        raise EvaluationError("evaluator data: tickets are not in day order from day 1")
    first_of_day = np.concatenate([[True], np.diff(day) > 0])
    if np.any(seq[first_of_day] != 1) or np.any(np.diff(seq)[~first_of_day[1:]] != 1):
        raise EvaluationError("evaluator data: tickets are not numbered 1, 2, ... within each day")
    if t["ticket_label"].min() < 0 or t["ticket_label"].max() >= N_CLASSES:
        raise EvaluationError("evaluator data: a label is not one of the six classes")
    if np.any(t["book_expiry_day"] <= t["book_first_day"]):
        raise EvaluationError("evaluator data: a book row expires before it is open")


def load_split(public_dir: str | Path, sealed_dir: str | Path | None, split: str) -> dict:
    """Everything needed to score one split, read from the data files (see ``split_bundle``)."""
    train = _as_tables(_load_npz(Path(public_dir) / "train.npz"))
    if split == DEV_SPLIT:
        return split_bundle(train, None, split)
    if not sealed_dir:
        raise EvaluationError(f"split {split!r} needs the sealed data directory")
    sealed = Path(sealed_dir)
    if not (sealed / "splits.json").is_file():
        raise EvaluationError("evaluator data file is missing: splits.json")
    with open(sealed / "splits.json", "r", encoding="utf-8") as fh:
        spec = json.load(fh).get("splits", {}).get(split)
    if not isinstance(spec, dict):
        raise EvaluationError(f"unknown split {split!r}")
    later = _as_tables(_load_npz(sealed / "future.npz"))
    labels = None
    if spec.get("labels"):  # placebo: labels drawn at random for this period's tickets, from the label file
        name = str(spec["labels"])
        if Path(name).name != name:
            raise EvaluationError("splits.json names a label file outside the sealed directory")
        labels = np.asarray(_load_npz(sealed / name).get("ticket_label", np.zeros(0)), dtype=np.int64)
    return split_bundle(train, later, split, int(spec["first_day"]), int(spec["last_day"]), labels)


def split_bundle(train: dict, later: dict | None, split: str, first_day: int | None = None, last_day: int | None = None,
                 labels: np.ndarray | None = None) -> dict:
    """Everything needed to score one split, with nothing dated after its last day.

    ``train`` holds the tables of the public period and ``later`` those of the days after it (``None``
    for the dev split, which is the whole public period).  Returns ``{"tables", "train", "days",
    "labels", "rows", "held_out", "split"}``.  ``tables`` holds the markets, tickets and book rows up to
    ``last_day``; ``train`` is what ``fit`` receives; ``days`` are the split's trading days; ``rows`` are
    the positions of the split's tickets in ``tables`` and ``labels`` their true classes, or the given
    ``labels`` (the drawn ones of a placebo split).
    """
    train = _as_tables(train)
    _check_tables(train)
    tables = {k: v.copy() for k, v in train.items()}
    n_public = int(train["ticket_day"].max())
    if later is None:
        first, last = 1, n_public
    else:
        later = _as_tables(later)
        first, last = int(first_day), int(last_day)
        if not (np.array_equal(later["tenor_days"], train["tenor_days"]) and np.array_equal(later["limits"], train["limits"])):
            raise EvaluationError("the later data use other pillars or limits than the public data")
        for key in TABLE_KEYS:
            if key not in ("tenor_days", "limits"):
                tables[key] = np.concatenate([tables[key], later[key]], axis=0)
        if not (n_public < first <= last <= int(tables["market_day"][-1])):
            raise EvaluationError(f"split {split!r} has an impossible day range")
        for prefix, keep in (("market", tables["market_day"] <= last), ("ticket", tables["ticket_day"] <= last),
                             ("book", tables["book_first_day"] <= last)):
            for key in TABLE_KEYS:
                if key.startswith(prefix + "_") or (prefix == "market" and key in MARKET_KEYS):
                    tables[key] = np.ascontiguousarray(tables[key][keep])
    _check_tables(tables)
    rows = np.flatnonzero((tables["ticket_day"] >= first) & (tables["ticket_day"] <= last))
    days = np.arange(first, last + 1)
    if not np.array_equal(np.unique(tables["ticket_day"][rows]), days):
        raise EvaluationError(f"split {split!r} has a trading day without tickets")
    truth = tables["ticket_label"][rows].copy()
    if labels is not None:
        labels = np.asarray(labels, dtype=np.int64)
        if labels.shape != truth.shape or labels.min() < 0 or labels.max() >= N_CLASSES:
            raise EvaluationError("placebo labels do not match the tickets of the period")
        truth = labels.copy()
    return {"tables": tables, "train": train, "days": days, "labels": truth, "rows": rows,
            "held_out": later is not None, "split": split}


def day_view(tables: dict, day: int) -> dict:
    """What a checker is handed for one trading day: fresh copies, no labels, nothing later than the day.

    The book holds the rows with ``first_day <= day < expiry_day``: the tickets of earlier days in their
    corrected form that have not expired.  Their ``expiry_days`` is what is left at the start of ``day``.
    """
    day = int(day)
    out: dict = {"day": day, "tenor_days": np.array(tables["tenor_days"], dtype=np.int64),
                 "limits": np.array(tables["limits"], dtype=np.float64)}
    out["market"] = {k: np.array(tables[k][day], dtype=np.float64) for k in MARKET_KEYS}
    out["prev_market"] = {k: np.array(tables[k][day - 1], dtype=np.float64) for k in MARKET_KEYS}
    lo, hi = np.searchsorted(tables["ticket_day"], [day, day + 1])
    out["tickets"] = {k: np.array(tables["ticket_" + k][lo:hi]) for k in TICKET_KEYS}
    open_rows = np.flatnonzero((tables["book_first_day"] <= day) & (day < tables["book_expiry_day"]))
    book = {k: tables["book_" + k][open_rows] for k in BOOK_KEYS if k != "expiry_days"}
    book["expiry_days"] = tables["book_expiry_day"][open_rows] - day
    out["book"] = {k: np.array(book[k]) for k in BOOK_KEYS}
    return out


def train_view(tables: dict) -> dict:
    """The public period for ``fit``: one ``day_view`` per trading day and that day's labels."""
    days = np.unique(tables["ticket_day"])
    labels = []
    for day in days:
        lo, hi = np.searchsorted(tables["ticket_day"], [day, day + 1])
        labels.append(np.array(tables["ticket_label"][lo:hi], dtype=np.int64))
    return {"days": [day_view(tables, int(day)) for day in days], "labels": labels}


def _fingerprint(bundle: dict) -> int:
    crc = 0
    for group in (bundle["tables"], bundle["train"]):
        for key in sorted(group):
            crc = zlib.crc32(np.ascontiguousarray(group[key]).tobytes(), crc)
    return zlib.crc32(np.ascontiguousarray(bundle["labels"]).tobytes(), crc)


# ----------------------------------------------------------------------- candidate calls


def _guarded(stage: str, what: str, quiet: bool, call):
    """Run candidate code; turn anything it raises into an ``EvaluationError`` carrying ``stage``.

    ``quiet`` (held-out splits): prints are swallowed and the error names only the stage.  The
    exception's type, its message and the day on which it was raised are all chosen by the candidate,
    so each of them could carry held-out data out to its author.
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
    """``(fit or None, check)`` of a candidate object, or an ``EvaluationError`` of stage import."""
    check = getattr(candidate, "check", None)
    fit = getattr(candidate, "fit", None)
    if not callable(check):
        problem = "the candidate defines no check(day) function"
    elif fit is not None and not callable(fit):
        problem = "the candidate's fit is not a function"
    else:
        return fit, check
    raise EvaluationError(f"the candidate failed during import; {WITHHELD}" if quiet else problem, "import")


def as_rows(raw, n_tickets: int) -> np.ndarray:
    """A candidate's return value as a float array [n_tickets, 6], or an ``EvaluationError``."""
    arr = np.asarray(raw)
    if arr.dtype.kind not in "fiub":
        raise EvaluationError(f"check must return real numbers, got dtype {arr.dtype}")
    if arr.shape != (n_tickets, N_CLASSES):
        raise EvaluationError(f"check must return an array of shape [{n_tickets}, {N_CLASSES}], got {list(arr.shape)}")
    return np.array(arr, dtype=float)


def run_candidate(candidate, bundle: dict, quiet: bool | None = None) -> np.ndarray:
    """In-process runner: call ``fit`` once and ``check`` once per day of the split, in time order.

    Returns the rows [n_tickets of the split, 6] exactly as the candidate gave them (NaN, inf and
    negative values included; ``score_rows`` decides what is usable).  The candidate shares this
    process with the labels it is scored on, so this runner is for trusted objects only (tests,
    simulation studies); candidates of unknown origin go through ``run_candidate_isolated``.
    """
    quiet = bundle["held_out"] if quiet is None else quiet
    fit, check = candidate_functions(candidate, quiet)
    tables, days = bundle["tables"], bundle["days"]
    before = _fingerprint(bundle)
    if fit is not None:
        _guarded("fit", "calling fit(train)", quiet, lambda: fit(train_view(bundle["train"])))
    out = []
    for i, day in enumerate(days):
        view = day_view(tables, int(day))
        n = int(view["tickets"]["seq"].shape[0])
        out.append(_guarded("check", f"calling check on day {i + 1} of {days.size} (day number {int(day)})", quiet,
                            lambda: as_rows(check(view), n)))
    if _fingerprint(bundle) != before:
        raise EvaluationError("the evaluator's data changed while the candidate ran; the result is void")
    return np.concatenate(out, axis=0)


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


def flatten_view(view: dict) -> dict[str, np.ndarray]:
    """A day view as one flat set of arrays for the wire (``unflatten_view`` is its inverse)."""
    flat = {"tenor_days": view["tenor_days"], "limits": view["limits"]}
    for group in ("market", "prev_market", "tickets", "book"):
        for key, value in view[group].items():
            flat[group + "." + key] = value
    return flat


def unflatten_view(day: int, flat: dict) -> dict:
    out: dict = {"day": int(day), "tenor_days": flat["tenor_days"], "limits": flat["limits"],
                 "market": {}, "prev_market": {}, "tickets": {}, "book": {}}
    for name, value in flat.items():
        group, _, key = name.partition(".")
        if key:
            out[group][key] = value
    return out


def worker_main(candidate_path: str, quiet: bool) -> int:
    """Child process: import the candidate, then answer ``init`` and ``check`` messages.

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
    check = None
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
            if op == "init" and check is None:
                fit, check = candidate_functions(load_candidate(candidate_path, quiet), quiet)
                if fit is not None:
                    train = train_view(arrays)
                    _guarded("fit", "calling fit(train)", quiet, lambda: fit(train))
                _send(outbox, {"ok": True})
            elif op == "check" and check is not None:
                view = unflatten_view(int(header["day"]), arrays)
                n = int(view["tickets"]["seq"].shape[0])
                what = f"calling check on day {int(header.get('index', 0))} of {int(header.get('of', 0))} (day number {view['day']})"
                rows = _guarded("check", what, quiet, lambda: as_rows(check(view), n))
                _send(outbox, {"ok": True}, {"rows": rows})
            else:
                return 2
        except EvaluationError as exc:
            _send(outbox, {"ok": False, "stage": exc.stage or "check", "detail": "" if quiet else str(exc)})
        except (KeyError, ValueError, TypeError):
            return 2


def run_candidate_isolated(candidate_path: str | Path, bundle: dict, budget_s: float = TIME_BUDGET_S) -> np.ndarray:
    """Run a candidate file in a worker process that is only ever sent what a checker may know.

    Returns the rows [n_tickets of the split, 6].  The worker is killed when ``budget_s`` seconds have
    passed, whatever it is doing.  Its replies are validated before use (a reply is a status and, for
    a day, exactly ``n_tickets * 6`` float64 values) and never executed.
    """
    quiet = bool(bundle["held_out"])
    tables, days = bundle["tables"], bundle["days"]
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

    def ask(header: dict, arrays: dict, stage: str, reply_bytes: int) -> dict:
        try:
            _send(proc.stdin, header, arrays)
            reply = _receive(proc.stdout, max_bytes=reply_bytes)
        except (OSError, ValueError, UnicodeDecodeError):
            reply = None
        if reply is None:
            raise failed(stage, f"the candidate's process ended during {stage} (a crash, an exit call, or a malformed reply)")
        head, got = reply
        if head.get("ok") is True:
            return got
        raise failed(str(head.get("stage")), str(head.get("detail") or "the candidate failed"))

    out = []
    try:
        ask({"op": "init"}, bundle["train"], "import or fit", 0)
        for i, day in enumerate(days):
            view = day_view(tables, int(day))
            n = int(view["tickets"]["seq"].shape[0])
            got = ask({"op": "check", "day": int(day), "index": i + 1, "of": int(days.size)}, flatten_view(view), "check",
                      n * N_CLASSES * 8)
            rows = got.get("rows")
            if rows is None or rows.dtype != np.float64 or rows.shape != (n, N_CLASSES):
                raise failed("check", "the candidate's process sent a malformed reply")
            out.append(rows)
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
    return np.concatenate(out, axis=0)


# ------------------------------------------------------------------------------ scoring


def usable_rows(rows: np.ndarray) -> np.ndarray:
    """True for a row that can be scored: finite, no negative entry, summing to 1 within ROW_TOLERANCE."""
    r = np.asarray(rows, dtype=float)
    with np.errstate(all="ignore"):
        finite = np.isfinite(r).all(axis=1)
        safe = np.where(np.isfinite(r), r, 0.0)
        return finite & (safe >= 0.0).all(axis=1) & (np.abs(safe.sum(axis=1) - 1.0) <= ROW_TOLERANCE)


def ticket_days(bundle: dict) -> np.ndarray:
    """For every ticket of the split, the position of its day among the split's days (0, 1, ...)."""
    return bundle["tables"]["ticket_day"][bundle["rows"]] - int(bundle["days"][0])


def score_rows(rows: np.ndarray, labels: np.ndarray, day_index: np.ndarray, n_days: int) -> dict:
    """Unit scores and health metrics from probability rows [n_tickets, 6] and true classes [n_tickets].

        brier[i]  = sum_k (rows[i, k] - 1{labels[i] = k})^2        for a usable row, else 2 (the worst there is)
        unit[d]   = - mean of brier over the tickets of day d
        score     = mean of unit                                    (higher is better)
        coverage  = share of tickets with a usable row
        bad_output_share = share of days with at least one unusable row

    ``day_index[i]`` in 0..n_days-1 says which day ticket i belongs to.  Raises ``EvaluationError``
    when the shapes disagree or a day has no ticket.
    """
    r = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=np.int64)
    d = np.asarray(day_index, dtype=np.int64)
    if r.ndim != 2 or r.shape != (y.shape[0], N_CLASSES) or d.shape != y.shape:
        raise EvaluationError("rows, labels and days have inconsistent shapes")
    per_day = np.bincount(d, minlength=n_days)
    if per_day.shape[0] != n_days or np.any(per_day == 0):
        raise EvaluationError("a day of the split has no ticket")
    ok = usable_rows(r)
    truth = np.zeros(r.shape)
    truth[np.arange(y.shape[0]), y] = 1.0
    with np.errstate(all="ignore"):
        brier = np.where(ok, ((np.where(ok[:, None], r, 0.0) - truth) ** 2).sum(axis=1), -WORST_SCORE)
    unit = -np.bincount(d, weights=brier, minlength=n_days) / per_day
    bad_days = np.bincount(d, weights=(~ok).astype(float), minlength=n_days) > 0
    metrics = {"brier": float(brier.mean()), "coverage": float(np.count_nonzero(ok)) / ok.size,
               "bad_output_share": float(np.count_nonzero(bad_days)) / n_days,
               "n_days": int(n_days), "n_tickets": int(y.shape[0])}
    return {"unit_scores": unit, "score": float(unit.mean()), "metrics": metrics, "brier": brier, "usable": ok}


def dev_diagnostics(rows: np.ndarray, labels: np.ndarray, scored: dict) -> dict:
    """Breakdowns for the dev split (all computed from public data).

    A class is "called" for a ticket when its probability is at least ALARM (0.5); an unusable row calls
    nothing.  ``wrong_or_not_brier`` is the binary Brier score of 1 - P(clean) against "the ticket is
    wrong" (1 for an unusable row).  The calibration table bins 1 - P(clean) over the usable rows.
    """
    ok, y = scored["usable"], np.asarray(labels, dtype=np.int64)
    p = np.where(ok[:, None], np.asarray(rows, dtype=float), 0.0)
    called = p >= ALARM
    by_class = {}
    for k, name in enumerate(CLASSES):
        mine, others = y == k, y != k
        by_class[name] = {
            "tickets": int(mine.sum()),
            "detection_rate": float(called[mine, k].mean()) if mine.any() else None,
            "false_alarm_rate": float(called[others, k].mean()) if others.any() else None,
            "mean_probability_when_true": float(p[mine, k].mean()) if mine.any() else None,
            "mean_ticket_score": float(-scored["brier"][mine].mean()) if mine.any() else None,
        }
    wrong = (y != 0).astype(float)
    p_wrong = np.where(ok, 1.0 - p[:, 0], 1.0 - wrong)  # an unusable row is as far from the truth as it can be
    alarm = ok & (1.0 - p[:, 0] >= ALARM)
    table = []
    edges = np.asarray(CALIBRATION_EDGES)
    which = np.clip(np.searchsorted(edges, p_wrong, side="right") - 1, 0, edges.size - 2)
    ece = 0.0
    for b in range(edges.size - 1):
        sel = ok & (which == b)
        n = int(sel.sum())
        row = {"from": float(edges[b]), "to": float(edges[b + 1]), "tickets": n,
               "mean_predicted": float(p_wrong[sel].mean()) if n else None, "share_wrong": float(wrong[sel].mean()) if n else None}
        if n:
            ece += n * abs(row["mean_predicted"] - row["share_wrong"])
        table.append(row)
    return {
        "by_class": by_class,
        "wrong_or_not_brier": float(((p_wrong - wrong) ** 2).mean()),
        "any_error_detection_rate": float(alarm[wrong > 0].mean()) if wrong.any() else None,
        "any_error_false_alarm_rate": float(alarm[wrong == 0].mean()) if (wrong == 0).any() else None,
        "calibration": table, "expected_calibration_error": float(ece / max(int(ok.sum()), 1)),
        "unusable_rows": int((~ok).sum()),
        "note": "detection_rate: share of the tickets of a class that were given at least 0.5 for it; false_alarm_rate: "
                "share of the other tickets that were; calibration bins 1 - P(clean)",
    }


def result_from_rows(bundle: dict, rows: np.ndarray) -> dict:
    """The evaluator's result object for the rows of a whole split."""
    scored = score_rows(rows, bundle["labels"], ticket_days(bundle), int(bundle["days"].size))
    result = {
        "valid": True, "error": None, "score": scored["score"],
        "unit_ids": [f"d{int(t):04d}" for t in bundle["days"]],
        "unit_scores": [float(u) for u in scored["unit_scores"]],
        "metrics": scored["metrics"], "diagnostics": {},
    }
    if not bundle["held_out"]:
        result["diagnostics"] = dev_diagnostics(rows, bundle["labels"], scored)
    return result


def evaluate_candidate(candidate, bundle: dict, quiet: bool | None = None) -> dict:
    """Score a candidate object in this process (see ``run_candidate`` for when that is appropriate)."""
    return result_from_rows(bundle, run_candidate(candidate, bundle, quiet))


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
            rows = run_candidate_isolated(entry, bundle, budget_s)
        else:
            rows = run_candidate(load_candidate(entry, quiet=bundle["held_out"]), bundle)
        return result_from_rows(bundle, rows)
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
    ap = argparse.ArgumentParser(description="Score a trade-check candidate on one split.")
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
