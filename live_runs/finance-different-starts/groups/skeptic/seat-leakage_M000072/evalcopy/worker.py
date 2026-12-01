# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Candidate host of the finance-signal evaluator.  Started by evaluate.py, never by hand.

Why the candidate runs in a process of its own
----------------------------------------------
The evaluator holds returns the candidate must not see yet.  If candidate code ran inside the
evaluator's process, "must not see" would rest on the candidate being polite: a view such as
``features[:t + 1]`` still carries the whole panel in its ``.base``, and any module the two share
(numpy, json) can be patched by one and used by the other.  Here the separation is physical:

* this process never receives a row before the evaluator decides it is known.  History arrives one
  day at a time over a pipe and is copied into buffers that hold zeros beyond the current day;
* the profit and loss is computed in the evaluator, from the weights this process sends back, with
  modules this process cannot touch;
* a candidate that crashes, exits, hangs or prints cannot damage the evaluation: the evaluator sees a
  closed pipe or a timeout and reports the candidate invalid.

This is isolation of the data hand-off, not a sandbox: code that defeats the static lint can still
open files.  The lint, the audit log and clean-room replication are the layers for that.

Wire protocol (little endian), one reply per request
----------------------------------------------------
request   13-byte header ``<BIII`` = (opcode, a, b, unused), then float64 payloads:
          features [a, N, F] followed by returns [b, N]

    FIT      the dev data (a = b = its number of days)   -> import the candidate, call fit() if defined
    HISTORY  rows that are already history               -> append only
    STEP     the rows that became known today            -> append, then call positions()

reply     1 status byte: 0 = ok (STEP: followed by N float64 weights)
                         1 = failure, followed by 1 class byte, a uint32 length and UTF-8 text
"""

from __future__ import annotations

import importlib.util
import os
import random
import struct
import sys
import traceback

import numpy as np

HEADER = struct.Struct("<BIII")
OP_FIT, OP_HISTORY, OP_STEP = 1, 2, 3
STATUS_OK, STATUS_FAIL = 0, 1
FAIL_IMPORT, FAIL_FIT, FAIL_POSITIONS, FAIL_OUTPUT, FAIL_PROTOCOL = 1, 2, 3, 4, 5
MODULE_NAME = "candidate"
MAX_TEXT = 4000


def read_exact(stream, n: int) -> bytes | None:
    """Exactly ``n`` bytes, or None when the pipe was closed first."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = stream.readinto(view[got:])
        if not k:
            return None
        got += k
    return bytes(buf)


def describe(exc: BaseException) -> str:
    """The tail of the formatted traceback (it ends with the exception type and message)."""
    try:
        text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    except BaseException:  # an exception whose own __str__ raises
        text = type(exc).__name__
    return text[-MAX_TEXT:]


class Host:
    def __init__(self, path: str, n_assets: int, n_features: int, capacity: int) -> None:
        self.path, self.n_assets, self.n_features = path, n_assets, n_features
        # zeros beyond the current day: nothing later than "now" exists anywhere in this process
        self.features = np.zeros((capacity, n_assets, n_features), dtype=np.float64)
        self.returns = np.zeros((capacity, n_assets), dtype=np.float64)
        self.n_feat = 0
        self.n_ret = 0
        self.positions = None

    def read_payload(self, stream, rows_f: int, rows_r: int) -> tuple[np.ndarray, np.ndarray] | None:
        nf = rows_f * self.n_assets * self.n_features * 8
        nr = rows_r * self.n_assets * 8
        raw = read_exact(stream, nf + nr)
        if raw is None:
            return None
        f = np.frombuffer(raw, dtype="<f8", count=rows_f * self.n_assets * self.n_features)
        r = np.frombuffer(raw, dtype="<f8", offset=nf, count=rows_r * self.n_assets)
        return f.reshape(rows_f, self.n_assets, self.n_features), r.reshape(rows_r, self.n_assets)

    def append(self, f: np.ndarray, r: np.ndarray) -> None:
        if self.n_feat + f.shape[0] > self.features.shape[0] or self.n_ret + r.shape[0] > self.returns.shape[0]:
            raise OverflowError("more history than the evaluator announced")
        self.features[self.n_feat:self.n_feat + f.shape[0]] = f
        self.returns[self.n_ret:self.n_ret + r.shape[0]] = r
        self.n_feat += f.shape[0]
        self.n_ret += r.shape[0]

    def load_and_fit(self, f: np.ndarray, r: np.ndarray) -> tuple[int, str] | None:
        """Import the candidate and call its optional fit().  Returns (class, text) on failure."""
        try:
            spec = importlib.util.spec_from_file_location(MODULE_NAME, self.path)
            if spec is None or spec.loader is None:
                return FAIL_IMPORT, "the candidate is not an importable Python file"
            module = importlib.util.module_from_spec(spec)
            sys.modules[MODULE_NAME] = module
            spec.loader.exec_module(module)
        except BaseException as exc:  # includes SystemExit raised at import time
            return FAIL_IMPORT, describe(exc)
        positions = getattr(module, "positions", None)
        if not callable(positions):
            return FAIL_IMPORT, "the candidate does not define a function positions(features_hist, returns_hist)"
        fit = getattr(module, "fit", None)
        if fit is not None:
            if not callable(fit):
                return FAIL_IMPORT, "the candidate defines `fit`, but it is not a function"
            train_f, train_r = np.array(f, dtype=np.float64), np.array(r, dtype=np.float64)
            train_f.flags.writeable = False
            train_r.flags.writeable = False
            try:
                fit(train_f, train_r)
            except BaseException as exc:
                return FAIL_FIT, describe(exc)
        self.positions = positions
        return None

    def step(self) -> tuple[int, str] | np.ndarray:
        """Call positions() on the history so far.  Returns the weights, or (class, text) on failure."""
        if self.positions is None:
            return FAIL_PROTOCOL, "positions requested before the candidate was loaded"
        feat = self.features[:self.n_feat]
        rets = self.returns[:self.n_ret]
        feat.flags.writeable = False  # in-place edits would silently corrupt the candidate's own history
        rets.flags.writeable = False
        try:
            out = self.positions(feat, rets)
        except BaseException as exc:
            return FAIL_POSITIONS, describe(exc)
        try:
            w = np.asarray(out, dtype=np.float64)
        except BaseException as exc:
            return FAIL_OUTPUT, f"positions() returned something that is not numeric ({type(exc).__name__}: {exc})"
        if w.shape != (self.n_assets,):
            return FAIL_OUTPUT, f"positions() must return {self.n_assets} weights (shape ({self.n_assets},)); got shape {w.shape}"
        return w


def reply_fail(out, klass: int, text: str) -> None:
    data = text.encode("utf-8", "replace")[-MAX_TEXT:]
    out.write(bytes([STATUS_FAIL, klass]) + struct.pack("<I", len(data)) + data)
    out.flush()


def main(argv: list[str]) -> int:
    path, n_assets, n_features, capacity = argv[1], int(argv[2]), int(argv[3]), int(argv[4])
    # Private copies of the protocol pipes; then fd 0 reads nothing and fd 1 goes to stderr, so a
    # candidate that prints or reads standard input cannot corrupt or stall the protocol.
    proto_in = os.fdopen(os.dup(0), "rb")
    proto_out = os.fdopen(os.dup(1), "wb")
    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)
    os.close(null_fd)
    try:
        os.dup2(2, 1)
    except OSError:  # the evaluator was started without a usable stderr: prints go nowhere
        sink = os.open(os.devnull, os.O_WRONLY)
        os.dup2(sink, 1)
        os.close(sink)

    sys.dont_write_bytecode = True  # never write a __pycache__ next to a candidate snapshot
    random.seed(0)                  # the legacy global generators are deterministic by default;
    np.random.seed(0)               # candidates that build their own Generator must seed it

    host = Host(path, n_assets, n_features, capacity)
    while True:
        head = read_exact(proto_in, HEADER.size)
        if head is None:
            return 0  # the evaluator closed the pipe: finished
        op, rows_f, rows_r, _ = HEADER.unpack(head)
        payload = host.read_payload(proto_in, rows_f, rows_r)
        if payload is None:
            return 0
        f, r = payload
        if op == OP_FIT:
            failure = host.load_and_fit(f, r)
            if failure is not None:
                reply_fail(proto_out, *failure)
                return 0
            proto_out.write(bytes([STATUS_OK]))
            proto_out.flush()
        elif op in (OP_HISTORY, OP_STEP):
            try:
                host.append(f, r)
            except OverflowError as exc:
                reply_fail(proto_out, FAIL_PROTOCOL, str(exc))
                return 0
            if op == OP_HISTORY:
                proto_out.write(bytes([STATUS_OK]))
                proto_out.flush()
                continue
            result = host.step()
            if isinstance(result, tuple):
                reply_fail(proto_out, *result)
                return 0
            proto_out.write(bytes([STATUS_OK]) + np.ascontiguousarray(result, dtype="<f8").tobytes())
            proto_out.flush()
        else:
            reply_fail(proto_out, FAIL_PROTOCOL, f"unknown opcode {op}")
            return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
