"""Shared fixtures for the nonlinear-forecast example's tests.

Layout: ``problem/`` is what a swarm is pointed at (contract, documents, baseline, evaluator, data);
everything else in the example (generator, reference candidates, tools, these tests) is maintainer
material one level above it.

The example's own modules (``prepare.py``, ``problem/evaluator/evaluate.py``, ``tools/prove.py``) are
scripts, not a package, so they are imported by path, once, through ``tools/prove.py`` (which loads
the other two).

Evaluations of the shipped test candidates on the shipped data are shared by the whole session.
Each one runs in the evaluator's worker process, as on the command line, and the first test that
asks for one starts all of ``WARM`` side by side (``WORKERS`` at a time), because the candidates that
re-estimate at every origin take several seconds per split.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
KIT = EXAMPLE.parents[1]
sys.path.insert(0, str(KIT / "scripts"))

# The tests import the evaluator and the baseline by path and start worker processes that do the
# same.  Neither should leave a __pycache__ behind in the folder a swarm is given.
BYTECODE_WAS_ON = not sys.dont_write_bytecode
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# One linear-algebra thread, as in the evaluator's worker process (it matters only if numpy has not
# been imported yet in this session; no test compares the last bits of a large matrix product).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

WORKERS = 4
EVERY_SPLIT = ("train", "selection", "confirm_1", "confirm_2", "confirm_3", "vault", "placebo")
# (candidate key of tools/prove.py, split): every evaluation of a shipped file that some test looks at
WARM = (
    [("linear_ar2x", split) for split in EVERY_SPLIT]
    + [("good", split) for split in EVERY_SPLIT]
    + [("placebo_reference", split) for split in ("selection", "placebo")]
    + [("plugin_iteration", split) for split in ("train", "selection")]
    + [("trap_flexible_shuffled", split) for split in ("train", "selection")]
    + [("trap_public_only_relation", split) for split in ("train", "selection", "confirm_1")]
    + [("trap_skip_series", split) for split in ("train", "selection", "placebo")]
)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about five seconds")


def pytest_unconfigure(config):
    """pytest compiles this file before the line above can switch bytecode off: take that one file away again."""
    if not BYTECODE_WAS_ON:
        return
    cache = Path(__file__).resolve().parent / "__pycache__"
    for leftover in cache.glob("conftest.*.pyc"):
        leftover.unlink(missing_ok=True)
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def prove():
    return _load("nonlinear_forecast_prove_under_test", EXAMPLE / "tools" / "prove.py")


@pytest.fixture(scope="session")
def prepare(prove):
    return prove.prepare


@pytest.fixture(scope="session")
def ev(prove):
    return prove.evaluator


@pytest.fixture(scope="session")
def contract():
    from swarmlab.contract import load_contract

    return load_contract(PROBLEM / "contract.json")


@pytest.fixture(scope="session")
def world(prepare):
    return prepare.generate()


class _Shipped:
    """Evaluations of shipped candidate files on the shipped data, computed once per session."""

    def __init__(self, prove, ev) -> None:
        self.prove, self.ev = prove, ev
        self.pool: ThreadPoolExecutor | None = None
        self.jobs: dict = {}

    def _run(self, name: str, split: str) -> dict:
        # the three calls ``evaluate.evaluate`` makes; the forecasts are kept because some tests compare them
        bundle = self.ev.load_split(self.prove.PUBLIC, self.prove.SEALED, split)
        forecasts = self.ev.run_candidate_isolated(EXAMPLE / self.prove.CANDIDATES[name], bundle)
        return {"result": self.ev.result_from_forecasts(bundle, forecasts), "forecasts": forecasts}

    def get(self, name: str, split: str) -> dict:
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=WORKERS)
            for key in WARM:
                self.jobs[key] = self.pool.submit(self._run, *key)
        if (name, split) not in self.jobs:
            self.jobs[(name, split)] = self.pool.submit(self._run, name, split)
        return self.jobs[(name, split)].result()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


@pytest.fixture(scope="session")
def shipped(prove, ev):
    store = _Shipped(prove, ev)
    yield store
    store.close()


@pytest.fixture(scope="session")
def scored(shipped):
    """``scored(candidate_key, split)`` -> the evaluator's result for a shipped file, scored through the worker process."""
    return lambda name, split: shipped.get(name, split)["result"]


@pytest.fixture(scope="session")
def forecasts(shipped):
    """``forecasts(candidate_key, split)`` -> the forecasts [78, 12, 4] behind ``scored(candidate_key, split)``."""
    return lambda name, split: shipped.get(name, split)["forecasts"]
