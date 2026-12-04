# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Frozen evaluator of the coinvest-screen example: point-in-time loss probabilities, one Brier score per deal.

    {python} evaluate.py --candidate <file|dir> --split <name> --out <result.json> --public <dir> --sealed <dir>

What is scored
--------------
A candidate is a Python file with ``predict(history, current)`` and, optionally, ``fit(train)``
(see CANDIDATE.md).  For every decision quarter ``t`` of the split, in time order, the candidate gets

* ``history``: every deal offered before quarter ``t`` with its decision-time fields, and its
  outcome (``loss``, ``multiple``, ``add_ons``) only where ``outcome_period <= t``, and
* ``current``: the decision-time fields of the deals offered in quarter ``t``,

and returns one probability of a loss per current deal.

Point in time, by construction
------------------------------
The candidate runs in a second process (this file started with ``--worker``).  That process is
sent the public table for ``fit`` and then, quarter by quarter, the deals offered since the last
call and the outcomes that have become known since the last call.  The outcome of a deal is sent
only after the probability for that deal has been received and stored, twenty quarters later in
the shipped data, so there is nothing for a look-ahead to find, however the candidate goes about
looking.  Every array handed to the candidate is a fresh copy.

Score
-----
    unit(deal) = -(probability - loss)^2             the negative Brier score of one deal
    score      = mean over the deals of the split    (higher is better)

A probability is *usable* when it is finite and inside [0, 1].  A deal without a usable probability
has no score of its own: its unit takes the mean of the usable deals of the same decision year, so
the split score is an average over the deals the candidate did answer.  That is exactly why such
deals are reported: ``coverage`` (share of deals with a usable probability) and
``bad_probability_share`` (share with a number that is not a probability) are health-gated in the
contract, so declining the hard deals raises the score and loses the release.

``unit_clusters`` is the decision year: deals decided in one year share that vintage's fortunes,
and the contract's gate clusters on it.

Held-out splits
---------------
On every split except the dev split the result says nothing that the candidate can shape: its
prints are discarded and a failure is reported as one fixed sentence, naming the stage (import,
fit or predict) or saying that a decision year was left without a usable probability (not how
many).  A candidate is handed held-out history at prediction time, and an error message is the
easiest way to carry it out.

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

DEV_SPLIT = "train"
DEV_FIRST_YEAR = 5  # the dev split scores public deals with a public outcome from this decision year on
TIME_BUDGET_S = 180.0
INT_KEYS = ("deal_id", "year", "quarter", "period", "sponsor", "sector", "region", "fee_terms", "syndicate_breadth",
            "days_to_decide", "auction_rounds", "board_seats", "advisor_tier", "site_visits", "data_room_size",
            "deck_pages", "company_age", "employees")  # int64, never missing
FLOAT_KEYS = ("response_days", "sponsor_prior_quartile", "deal_to_fund_ratio", "leverage", "entry_multiple",
              "sector_median_multiple", "gp_commitment", "management_rollover", "revenue_growth", "ebitda_margin",
              "customer_concentration", "ceo_tenure")  # float64, NaN = missing
DECISION_KEYS = INT_KEYS + FLOAT_KEYS  # known when the decision is taken: the keys of ``current``
OUTCOME_KEYS = ("loss", "multiple", "add_ons")  # float64, NaN until the outcome is known
HISTORY_KEYS = DECISION_KEYS + OUTCOME_KEYS + ("outcome_period",)  # the keys of ``history`` and ``train``
DECLINE_THRESHOLDS = (0.25, 0.35, 0.50)
LOG_SCORE_CLIP = 1e-6
CALIBRATION_BINS = 10
STAGES = ("import", "fit", "predict")
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
WITHHELD = "details are withheld on held-out splits; reproduce it on the dev split"
UNANSWERED = "at least one decision year has no usable probability"
MAX_HEADER = 1 << 16
MAX_MESSAGE = 1 << 30


class EvaluationError(Exception):
    """The candidate cannot be scored.  The message becomes the result's ``error``."""

    def __init__(self, message: str, stage: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage


class UnansweredYear(EvaluationError):
    """A decision year without one usable probability: its unit scores would be undefined."""


# --------------------------------------------------------------------------------- data


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise EvaluationError(f"evaluator data file is missing: {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def as_table(arrays: dict, what: str) -> dict[str, np.ndarray]:
    """A deal table in the evaluator's types: int64 for ``INT_KEYS`` and ``outcome_period``, float64 otherwise.

    Raises ``EvaluationError`` when a column is missing, the columns differ in length or a whole-number
    column holds something else.
    """
    out: dict[str, np.ndarray] = {}
    for key in HISTORY_KEYS:
        if key not in arrays:
            raise EvaluationError(f"{what} has no array {key!r}")
        values = np.asarray(arrays[key])
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise EvaluationError(f"{what}: array {key!r} is not a column of numbers")
        if key in INT_KEYS or key == "outcome_period":
            as_float = values.astype(float)
            if not np.all(np.isfinite(as_float)) or np.any(as_float != np.rint(as_float)):
                raise EvaluationError(f"{what}: array {key!r} must hold whole numbers")
            out[key] = values.astype(np.int64)
        else:
            out[key] = values.astype(np.float64)
    if len({v.shape[0] for v in out.values()}) != 1:
        raise EvaluationError(f"{what}: the arrays differ in length")
    return out


def _check_table(table: dict[str, np.ndarray]) -> None:
    """Consistency of the assembled deal table (one row per deal, sorted by decision quarter)."""
    period = table["period"]
    if not np.array_equal(period, 4 * table["year"] + table["quarter"] - 1) or np.any((table["quarter"] < 1) | (table["quarter"] > 4)):
        raise EvaluationError("evaluator data: period is not 4 * year + quarter - 1 with quarters 1 to 4")
    if np.any(np.diff(period) < 0):
        raise EvaluationError("evaluator data: the deals are not sorted by decision quarter")
    if np.unique(table["deal_id"]).size != period.size:
        raise EvaluationError("evaluator data: deal ids are not unique")
    known = table["outcome_period"] >= 0
    loss = table["loss"]
    if np.any(known & ~((loss == 0.0) | (loss == 1.0))) or np.any(~known & ~np.isnan(loss)):
        raise EvaluationError("evaluator data: loss must be 0 or 1 where the outcome is known and missing elsewhere")
    if np.any(known & (table["outcome_period"] <= period)):
        raise EvaluationError("evaluator data: an outcome is dated at or before its decision quarter")


def build_bundle(train: dict, later: dict | None, split: str, spec: dict | None, placebo: dict | None = None) -> dict:
    """Everything needed to score one split, with nothing dated after its last scored quarter.

    ``train`` is the public table (what ``fit`` receives).  For the dev split nothing else is needed:
    the scored deals are the public deals of decision year ``DEV_FIRST_YEAR`` or later whose outcome
    is public.  For a held-out split ``later`` holds the rows of the later deals plus the outcomes
    that were pending at publication (arrays ``pending_*``), ``spec`` gives the split's first and last
    decision year, and ``placebo`` (placebo splits only) holds outcomes that replace those of the
    scored deals, both in the score and in the history later quarters are shown.

    Returns ``{"table", "train", "scored", "quarters", "actual", "actual_multiple", "held_out", "split"}``.
    ``table`` holds every deal up to the last scored quarter; an outcome that becomes known only after
    that quarter is left out of it, because no call could be shown it.  ``scored`` are the row indices
    of the scored deals, ``actual`` their outcomes, ``quarters`` the decision quarters with scored deals.
    """
    train = as_table(train, "train.npz")
    table = {k: v.copy() for k, v in train.items()}
    if split == DEV_SPLIT:
        scored_mask = (table["year"] >= DEV_FIRST_YEAR) & (table["outcome_period"] >= 0)
    else:
        if later is None or not isinstance(spec, dict):
            raise EvaluationError(f"split {split!r} needs the sealed data")
        try:
            first_year, last_year = int(spec["first_year"]), int(spec["last_year"])
        except (KeyError, TypeError, ValueError):
            raise EvaluationError(f"split {split!r} has no decision years in splits.json") from None
        rows = as_table(later, "future.npz")
        for key in ("pending_deal_id",) + tuple("pending_" + k for k in OUTCOME_KEYS + ("outcome_period",)):
            if key not in later:
                raise EvaluationError(f"future.npz has no array {key!r}")
        position = {int(d): i for i, d in enumerate(table["deal_id"])}
        try:
            target = np.array([position[int(d)] for d in np.asarray(later["pending_deal_id"])], dtype=np.int64)
        except KeyError:
            raise EvaluationError("future.npz holds a pending outcome for a deal that is not in train.npz") from None
        if target.size and np.any(table["outcome_period"][target] >= 0):
            raise EvaluationError("future.npz holds a pending outcome for a deal whose outcome is already public")
        for k in OUTCOME_KEYS:
            table[k][target] = np.asarray(later["pending_" + k], dtype=np.float64)
        table["outcome_period"][target] = np.asarray(later["pending_outcome_period"]).astype(np.int64)
        table = {k: np.concatenate([table[k], rows[k]]) for k in HISTORY_KEYS}
        if placebo is not None:
            position = {int(d): i for i, d in enumerate(table["deal_id"])}
            ids = np.asarray(placebo.get("deal_id", ()))
            in_split = table["deal_id"][(table["year"] >= first_year) & (table["year"] <= last_year)]
            if ids.size != in_split.size or set(int(d) for d in ids) != set(int(d) for d in in_split):
                raise EvaluationError("placebo outcomes do not match the deals of the split")
            target = np.array([position[int(d)] for d in ids], dtype=np.int64)
            for k in OUTCOME_KEYS:
                if k not in placebo or np.asarray(placebo[k]).shape != ids.shape:
                    raise EvaluationError("placebo outcomes do not match the deals of the split")
                table[k][target] = np.asarray(placebo[k], dtype=np.float64)
        scored_mask = (table["year"] >= first_year) & (table["year"] <= last_year)
    _check_table(table)
    if not scored_mask.any():
        raise EvaluationError(f"split {split!r} has no deals to score")
    last_period = int(table["period"][scored_mask].max())
    keep = table["period"] <= last_period
    table = {k: np.ascontiguousarray(v[keep]) for k, v in table.items()}
    scored = np.flatnonzero(scored_mask[keep])
    actual = table["loss"][scored].copy()
    actual_multiple = table["multiple"][scored].copy()
    if not np.all((actual == 0.0) | (actual == 1.0)):
        raise EvaluationError(f"{int(np.sum(~((actual == 0.0) | (actual == 1.0))))} scored deal(s) of split {split!r} have no outcome")
    unseen = table["outcome_period"] > last_period  # known too late for any call of this evaluation
    for k in OUTCOME_KEYS:
        table[k][unseen] = np.nan
    table["outcome_period"][unseen] = -1
    return {"table": table, "train": train, "scored": scored, "quarters": np.unique(table["period"][scored]),
            "actual": actual, "actual_multiple": actual_multiple, "held_out": split != DEV_SPLIT, "split": split}


def load_split(public_dir: str | Path, sealed_dir: str | Path | None, split: str) -> dict:
    """Read the files of one split and assemble its bundle (see ``build_bundle``)."""
    train = _load_npz(Path(public_dir) / "train.npz")
    if split == DEV_SPLIT:
        return build_bundle(train, None, split, None)
    if not sealed_dir:
        raise EvaluationError(f"split {split!r} needs the sealed data directory")
    sealed = Path(sealed_dir)
    if not (sealed / "splits.json").is_file():
        raise EvaluationError("evaluator data file is missing: splits.json")
    with open(sealed / "splits.json", "r", encoding="utf-8") as fh:
        spec = json.load(fh).get("splits", {}).get(split)
    if not isinstance(spec, dict):
        raise EvaluationError(f"unknown split {split!r}")
    placebo = None
    if spec.get("outcomes"):
        name = str(spec["outcomes"])
        if Path(name).name != name:
            raise EvaluationError("splits.json names an outcome file outside the sealed directory")
        placebo = _load_npz(sealed / name)
    return build_bundle(train, _load_npz(sealed / "future.npz"), split, spec, placebo)


def history_view(bundle: dict, period: int) -> dict:
    """Fresh copies of what is known at the start of decision quarter ``period``.

    Every deal offered before that quarter, with its decision-time fields; ``loss``, ``multiple`` and
    ``add_ons`` where ``outcome_period <= period`` and NaN elsewhere; ``outcome_period`` itself where
    the outcome is known and -1 elsewhere.
    """
    table = bundle["table"]
    stop = int(np.searchsorted(table["period"], int(period), side="left"))
    seen = (table["outcome_period"][:stop] >= 0) & (table["outcome_period"][:stop] <= int(period))
    out = {k: np.array(table[k][:stop]) for k in DECISION_KEYS}
    for k in OUTCOME_KEYS:
        out[k] = np.where(seen, table[k][:stop], np.nan)
    out["outcome_period"] = np.where(seen, table["outcome_period"][:stop], -1)
    return out


def current_rows(bundle: dict, period: int) -> np.ndarray:
    """Row indices of the deals offered in decision quarter ``period``."""
    table = bundle["table"]
    lo = int(np.searchsorted(table["period"], int(period), side="left"))
    hi = int(np.searchsorted(table["period"], int(period), side="right"))
    return np.arange(lo, hi)


def current_view(bundle: dict, period: int) -> dict:
    """Fresh copies of the decision-time fields of the deals offered in quarter ``period``, and nothing else."""
    rows = current_rows(bundle, period)
    return {k: np.array(bundle["table"][k][rows]) for k in DECISION_KEYS}


def train_view(bundle: dict) -> dict:
    """A fresh copy of the public table, in the layout of ``history``."""
    return {k: np.array(v) for k, v in bundle["train"].items()}


def _fingerprint(bundle: dict) -> int:
    crc = 0
    for group in (bundle["table"], bundle["train"]):
        for key in sorted(group):
            crc = zlib.crc32(np.ascontiguousarray(group[key]).tobytes(), crc)
    return zlib.crc32(np.ascontiguousarray(bundle["actual"]).tobytes(), crc)


# ----------------------------------------------------------------------- candidate calls


def _guarded(stage: str, what: str, quiet: bool, call):
    """Run candidate code; turn anything it raises into an ``EvaluationError`` carrying ``stage``.

    ``quiet`` (held-out splits): prints are swallowed and the error names only the stage.  The
    exception's type, its message and the quarter at which it was raised are all chosen by the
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
        problem = "the candidate defines no predict(history, current) function"
    elif fit is not None and not callable(fit):
        problem = "the candidate's fit is not a function"
    else:
        return fit, predict
    raise EvaluationError(f"the candidate failed during import; {WITHHELD}" if quiet else problem, "import")


def as_probabilities(raw, n_deals: int) -> np.ndarray:
    """A candidate's return value as a float array [n_deals], or an ``EvaluationError``."""
    arr = np.asarray(raw)
    if arr.dtype.kind not in "fiub":
        raise EvaluationError(f"predict must return real numbers, got dtype {arr.dtype}")
    if arr.shape != (n_deals,):
        raise EvaluationError(f"predict must return an array of shape [{n_deals}], got {list(arr.shape)}")
    return np.array(arr, dtype=float)


def _call_label(index: int, total: int, period: int) -> str:
    return f"calling predict at quarter {index + 1} of {total} (year {period // 4}, quarter {period % 4 + 1})"


def run_candidate(candidate, bundle: dict, quiet: bool | None = None) -> np.ndarray:
    """In-process runner: call ``fit`` once and ``predict`` once per decision quarter, in time order.

    Returns one value per row of ``bundle["table"]`` exactly as the candidate gave it (NaN, inf and
    values outside [0, 1] included; ``score_probabilities`` decides what is usable); rows of quarters
    that are not scored stay NaN.  The candidate shares this process with the outcomes it is scored
    on, so this runner is for trusted objects only (tests, simulation studies); candidates of unknown
    origin go through ``run_candidate_isolated``.
    """
    quiet = bundle["held_out"] if quiet is None else quiet
    fit, predict = candidate_functions(candidate, quiet)
    quarters = bundle["quarters"]
    before = _fingerprint(bundle)
    if fit is not None:
        _guarded("fit", "calling fit(train)", quiet, lambda: fit(train_view(bundle)))
    out = np.full(bundle["table"]["period"].shape[0], np.nan)
    for i, period in enumerate(quarters):
        rows = current_rows(bundle, int(period))
        out[rows] = _guarded(
            "predict", _call_label(i, quarters.size, int(period)), quiet,
            lambda: as_probabilities(predict(history_view(bundle, int(period)), current_view(bundle, int(period))), rows.size))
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
    """The worker's copy of what has been observed so far: rows are appended, outcomes are filled in later."""

    def __init__(self, capacity: int) -> None:
        self.length = 0
        self.capacity = max(0, int(capacity))
        self.columns = {k: np.zeros(self.capacity, dtype=np.int64) for k in INT_KEYS}
        self.columns.update({k: np.full(self.capacity, np.nan) for k in FLOAT_KEYS + OUTCOME_KEYS})
        self.columns["outcome_period"] = np.full(self.capacity, -1, dtype=np.int64)

    def append(self, arrays: dict) -> None:
        """Add the deals offered since the last call (``new_<key>`` for every decision-time key)."""
        extra = int(arrays["new_deal_id"].shape[0])
        if self.length + extra > self.capacity:
            raise ValueError("history buffer overflow")
        for k in DECISION_KEYS:
            values = arrays["new_" + k]
            if values.shape != (extra,):
                raise ValueError("ragged history rows")
            self.columns[k][self.length : self.length + extra] = values
        self.length += extra

    def reveal(self, arrays: dict) -> None:
        """Fill in the outcomes that have become known since the last call (``known_row`` indexes the buffer)."""
        rows = arrays["known_row"]
        if rows.size and (rows.min() < 0 or rows.max() >= self.length):
            raise ValueError("an outcome for a deal that was never sent")
        for k in OUTCOME_KEYS + ("outcome_period",):
            values = arrays["known_" + k]
            if values.shape != rows.shape:
                raise ValueError("ragged outcomes")
            self.columns[k][rows] = values

    def view(self) -> dict:
        return {k: np.array(self.columns[k][: self.length]) for k in HISTORY_KEYS}


def worker_main(candidate_path: str, quiet: bool) -> int:
    """Child process: import the candidate, then answer ``init`` and ``predict`` messages.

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
    predict = history = None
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
            if op == "init" and predict is None:
                fit, predict = candidate_functions(load_candidate(candidate_path, quiet), quiet)
                history = _HistoryBuffer(int(header.get("capacity", 0)))
                if fit is not None:
                    train = {k: arrays[k] for k in HISTORY_KEYS}
                    _guarded("fit", "calling fit(train)", quiet, lambda: fit(train))
                _send(outbox, {"ok": True})
            elif op == "predict" and history is not None:
                history.append(arrays)
                history.reveal(arrays)
                current = {k: arrays["cur_" + k] for k in DECISION_KEYS}
                n_deals, period, total = int(current["deal_id"].shape[0]), int(header.get("period", 0)), int(header.get("of", 0))
                what = _call_label(step, total, period)
                step += 1
                prob = _guarded("predict", what, quiet, lambda: as_probabilities(predict(history.view(), current), n_deals))
                _send(outbox, {"ok": True}, {"prob": prob})
            else:
                return 2
        except EvaluationError as exc:
            _send(outbox, {"ok": False, "stage": exc.stage or "predict", "detail": "" if quiet else str(exc)})
        except (KeyError, ValueError, TypeError):
            return 2


def run_candidate_isolated(candidate_path: str | Path, bundle: dict, budget_s: float = TIME_BUDGET_S) -> np.ndarray:
    """Run a candidate file in a worker process that is only ever sent what is known at each decision quarter.

    Returns one value per row of ``bundle["table"]`` (NaN for rows of quarters that are not scored).
    The worker is killed when ``budget_s`` seconds have passed, whatever it is doing.  Its replies
    are validated before use (a reply is a status and, for a quarter, exactly one float64 per current
    deal) and never executed.  An outcome leaves this process only in the message of the first
    quarter at which it is known, which is after the probability for its deal has come back.
    """
    quiet = bool(bundle["held_out"])
    table, quarters, train = bundle["table"], bundle["quarters"], bundle["train"]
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

    n_rows = int(table["period"].shape[0])
    out = np.full(n_rows, np.nan)
    try:
        ask({"op": "init", "capacity": n_rows}, {k: train[k] for k in HISTORY_KEYS}, "import or fit", 0)
        sent = 0  # rows 0 .. sent-1 are in the worker
        shown = np.zeros(n_rows, dtype=bool)  # outcomes the worker has been sent
        for i, period in enumerate(quarters):
            t = int(period)
            rows = current_rows(bundle, t)
            stop = int(rows[0])
            step = {"new_" + k: table[k][sent:stop] for k in DECISION_KEYS}
            fresh = np.flatnonzero((table["outcome_period"][:stop] >= 0) & (table["outcome_period"][:stop] <= t) & ~shown[:stop])
            step["known_row"] = fresh.astype(np.int64)
            for k in OUTCOME_KEYS + ("outcome_period",):
                step["known_" + k] = table[k][fresh]
            step.update({"cur_" + k: table[k][rows] for k in DECISION_KEYS})
            sent, shown[fresh] = stop, True
            got = ask({"op": "predict", "period": t, "of": int(quarters.size)}, step, "predict", rows.size * 8)
            prob = got.get("prob")
            if prob is None or prob.dtype != np.float64 or prob.shape != (rows.size,):
                raise failed("predict", "the candidate's process sent a malformed reply")
            out[rows] = prob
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


def usable_probabilities(prob: np.ndarray) -> np.ndarray:
    """True where a value can be scored as a probability: finite and inside [0, 1]."""
    p = np.asarray(prob, dtype=float)
    with np.errstate(all="ignore"):
        return np.isfinite(p) & (p >= 0.0) & (p <= 1.0)


def score_probabilities(prob: np.ndarray, loss: np.ndarray, year: np.ndarray) -> dict:
    """Unit scores and health metrics from probabilities, outcomes and decision years (one entry per deal).

        unit[i]  = -(prob[i] - loss[i])^2                             where prob[i] is usable
        unit[i]  = mean of the usable units of the same decision year  elsewhere
        score    = mean of unit                                        (the negative Brier score)
        coverage = share of deals with a usable probability
        bad_probability_share = share of deals whose value is a number that is not a probability
                                (infinite, below 0 or above 1; NaN is no answer and counts in coverage only)

    A deal without a usable probability is never imputed a penalty or a reward of its own: the health
    gates on ``coverage`` and ``bad_probability_share`` are what makes leaving deals out unprofitable.
    Raises ``UnansweredYear`` when a decision year has no usable probability at all (its units would
    be undefined).
    """
    p = np.asarray(prob, dtype=float)
    y = np.asarray(loss, dtype=float)
    labels = np.asarray(year)
    if p.ndim != 1 or p.shape != y.shape or labels.shape != p.shape or p.size == 0:
        raise EvaluationError("probabilities, outcomes and years have inconsistent shapes")
    ok = usable_probabilities(p)
    with np.errstate(all="ignore"):
        squared = np.where(ok, (np.where(ok, p, 0.0) - y) ** 2, 0.0)
    years, group = np.unique(labels, return_inverse=True)
    answered = np.bincount(group, weights=ok.astype(float), minlength=years.size)
    if np.any(answered == 0):
        raise UnansweredYear(f"{int((answered == 0).sum())} decision year(s) have no usable probability at all")
    year_mean = np.bincount(group, weights=squared, minlength=years.size) / answered
    unit = -np.where(ok, squared, year_mean[group])
    metrics = {
        "brier": float(-unit.mean()),
        "coverage": float(np.count_nonzero(ok)) / ok.size,
        "bad_probability_share": float(np.count_nonzero(~ok & ~np.isnan(p))) / ok.size,
        "mean_probability": float(p[ok].mean()),
        "n_deals": int(p.size), "n_years": int(years.size),
    }
    return {"unit_scores": unit, "score": float(unit.mean()), "metrics": metrics, "usable": ok}


def area_under_curve(prob: np.ndarray, loss: np.ndarray) -> float | None:
    """Probability that a deal that lost was given a higher value than one that did not (ties count half).

    The Mann-Whitney form of the area under the ROC curve, from mid-ranks.  ``None`` when one of the
    two classes is absent.
    """
    p, y = np.asarray(prob, dtype=float), np.asarray(loss, dtype=float) > 0.5
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(p.size)
    boundaries = np.flatnonzero(np.concatenate([[True], sorted_p[1:] != sorted_p[:-1], [True]]))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[lo:hi]] = 0.5 * (lo + hi - 1) + 1.0
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def calibration_line(prob: np.ndarray, loss: np.ndarray) -> tuple[float | None, float | None]:
    """(intercept, slope) of the logistic regression of the outcome on the log-odds of the probability.

    A calibrated forecaster has intercept 0 and slope 1; a slope below 1 means the probabilities are
    too extreme.  Probabilities are clipped to [1e-6, 1 - 1e-6] first.  ``(None, None)`` when the
    log-odds do not vary, when one outcome class is absent, or when the fit does not settle (the
    probabilities separate the outcomes).
    """
    q = np.clip(np.asarray(prob, dtype=float), LOG_SCORE_CLIP, 1.0 - LOG_SCORE_CLIP)
    y = np.asarray(loss, dtype=float)
    x = np.log(q / (1.0 - q))
    if y.size < 3 or float(x.std()) < 1e-9 or y.min() == y.max():
        return None, None
    a, b = float(np.log(y.mean() / (1.0 - y.mean()))), 0.0
    for _ in range(60):
        mu = 1.0 / (1.0 + np.exp(-np.clip(a + b * x, -30.0, 30.0)))
        w = mu * (1.0 - mu)
        g0, g1 = float((y - mu).sum()), float(((y - mu) * x).sum())
        h00, h01, h11 = float(w.sum()), float((w * x).sum()), float((w * x * x).sum())
        det = h00 * h11 - h01 * h01
        if not np.isfinite(det) or det <= 1e-12 * max(1.0, h00 * h11):
            return None, None
        da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        a, b = a + da, b + db
        if not (np.isfinite(a) and np.isfinite(b)) or abs(b) > 1e3 or abs(a) > 1e3:
            return None, None
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            return a, b
    return None, None


def dev_diagnostics(bundle: dict, prob: np.ndarray, scored: dict) -> dict:
    """Breakdowns for the dev split, over the deals with a usable probability (all computed from public data)."""
    table, rows = bundle["table"], bundle["scored"]
    ok = scored["usable"]
    p, y = np.asarray(prob, dtype=float)[ok], bundle["actual"][ok]
    multiple, year = bundle["actual_multiple"][ok], table["year"][rows][ok]
    q = np.clip(p, LOG_SCORE_CLIP, 1.0 - LOG_SCORE_CLIP)
    intercept, slope = calibration_line(p, y)
    edges = np.linspace(0.0, 1.0, CALIBRATION_BINS + 1)
    which = np.minimum(np.searchsorted(edges, p, side="right") - 1, CALIBRATION_BINS - 1)
    reliability, ece = [], 0.0
    for b in range(CALIBRATION_BINS):
        inside = which == b
        if inside.any():
            mean_p, rate = float(p[inside].mean()), float(y[inside].mean())
            ece += inside.sum() / p.size * abs(mean_p - rate)
            reliability.append({"from": float(edges[b]), "to": float(edges[b + 1]), "n": int(inside.sum()),
                                "mean_probability": mean_p, "loss_rate": rate})
    decisions = []
    for threshold in DECLINE_THRESHOLDS:
        declined = p >= threshold
        accepted = ~declined
        decisions.append({
            "decline_at": float(threshold), "share_declined": float(declined.mean()),
            "loss_rate_accepted": float(y[accepted].mean()) if accepted.any() else None,
            "loss_rate_declined": float(y[declined].mean()) if declined.any() else None,
            "mean_multiple_accepted": float(multiple[accepted].mean()) if accepted.any() else None,
        })
    rate = float(y.mean())
    return {
        "log_score": float(np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q))),
        "auc": area_under_curve(p, y),
        "calibration": {"intercept": intercept, "slope": slope, "expected_calibration_error": float(ece),
                        "mean_probability": float(p.mean()), "loss_rate": rate},
        "reliability": reliability,
        "decisions": decisions,
        "brier_by_year": {str(int(k)): float(np.mean((p[year == k] - y[year == k]) ** 2)) for k in np.unique(year)},
        "loss_rate_brier": rate * (1.0 - rate),
        "note": "over the deals with a usable probability. log_score: mean log-likelihood, probabilities clipped to "
                "[1e-6, 1 - 1e-6]. calibration: logistic regression of the outcome on the log-odds of the probability "
                "(intercept 0 and slope 1 when calibrated; null when it cannot be fitted); expected_calibration_error "
                "over ten equal-width bins. decisions: every deal with a probability at or above decline_at is declined. "
                "loss_rate_brier: the Brier score of the constant that equals the loss rate of these deals.",
    }


def _strict(value):
    """``value`` with every non-finite number replaced by None (strict JSON has no NaN)."""
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strict(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def result_from_probabilities(bundle: dict, prob_by_row: np.ndarray) -> dict:
    """The evaluator's result object from one value per row of ``bundle["table"]``."""
    table, rows = bundle["table"], bundle["scored"]
    prob = np.asarray(prob_by_row, dtype=float)[rows]
    try:
        scored = score_probabilities(prob, bundle["actual"], table["year"][rows])
    except UnansweredYear:
        if bundle["held_out"]:  # how many years it leaves unanswered is the candidate's choice: the count could carry data out
            raise EvaluationError(f"{UNANSWERED}; {WITHHELD}") from None
        raise
    result = {
        "valid": True, "error": None, "score": scored["score"],
        "unit_ids": [f"d{int(d):06d}" for d in table["deal_id"][rows]],
        "unit_scores": [float(u) for u in scored["unit_scores"]],
        "unit_clusters": [f"y{int(k):03d}" for k in table["year"][rows]],
        "metrics": scored["metrics"], "diagnostics": {},
    }
    if not bundle["held_out"]:
        try:
            result["diagnostics"] = _strict(dev_diagnostics(bundle, prob, scored))
        except Exception as exc:  # a diagnostic must never cost a candidate its score
            result["diagnostics"] = {"note": f"diagnostics could not be computed ({type(exc).__name__})"}
    return result


def evaluate_candidate(candidate, bundle: dict, quiet: bool | None = None) -> dict:
    """Score a candidate object in this process (see ``run_candidate`` for when that is appropriate)."""
    return result_from_probabilities(bundle, run_candidate(candidate, bundle, quiet))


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
            prob = run_candidate_isolated(entry, bundle, budget_s)
        else:
            prob = run_candidate(load_candidate(entry, quiet=bundle["held_out"]), bundle)
        return result_from_probabilities(bundle, prob)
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
    ap = argparse.ArgumentParser(description="Score a coinvest-screen candidate on one split.")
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
