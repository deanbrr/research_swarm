"""Shared fixtures for the coinvest-screen example's tests.

Layout: ``problem/`` is what a swarm is pointed at (contract, documents, baseline, evaluator, data);
everything else in the example (generator, reference candidates, tools, these tests) is maintainer
material one level above it.

The example's own modules (``prepare.py``, ``problem/evaluator/evaluate.py``, ``tools/prove.py``) are
scripts, not a package, so they are imported by path, once, through ``tools/prove.py`` (which loads
the other two).  Evaluations of the shipped test candidates are cached for the whole session because
several tests look at the same ones.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

# The tests import the evaluator and the baseline by path and start worker processes that do the
# same.  Neither should leave a __pycache__ behind in the folder a swarm is given.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# The matrices of this example are small.  One numerical thread is faster than a pool, and it is what
# the evaluator's worker process uses; this has an effect only if numpy has not been imported yet.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
KIT = EXAMPLE.parents[1]
sys.path.insert(0, str(KIT / "scripts"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about five seconds")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def prove():
    return _load("coinvest_screen_prove_under_test", EXAMPLE / "tools" / "prove.py")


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


@pytest.fixture(scope="session")
def worlds(prepare):
    """Eight fresh worlds (about 25,000 deals) for the claims that one world is too small to show."""
    return [prepare.generate(4100 + i) for i in range(8)]


@pytest.fixture(scope="session")
def scored(prove, ev):
    """``scored(candidate_key, split)`` -> evaluator result with ``prob``, computed once per session.

    Scored in this process; ``test_coinvest_screen_kit.py`` checks that the worker process returns the
    same numbers.  ``prob`` holds the candidate's answer for every scored deal, as it gave it.
    """
    cache: dict = {}

    def get(name: str, split: str) -> dict:
        key = (name, split)
        if key not in cache:
            bundle = ev.load_split(prove.PUBLIC, prove.SEALED, split)
            candidate = prove.load_module("coinvest_screen_scored", EXAMPLE / prove.CANDIDATES[name])  # a fresh module each time
            cache[key] = prove.in_process(candidate, bundle)
        return cache[key]

    return get
