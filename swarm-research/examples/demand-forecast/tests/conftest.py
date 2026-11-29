"""Shared fixtures for the demand-forecast example's tests.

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

import pytest

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
KIT = EXAMPLE.parents[1]
sys.path.insert(0, str(KIT / "scripts"))

# The tests import the evaluator and the baseline by path and start worker processes that do the
# same.  Neither should leave a __pycache__ behind in the folder a swarm is given.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about five seconds")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def prove():
    return _load("demand_forecast_prove_under_test", EXAMPLE / "tools" / "prove.py")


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
def scored(prove, ev):
    """``scored(candidate_key, split)`` -> evaluator result, computed once per session.

    Scored in this process (``isolate=False``); ``test_demand_forecast_kit.py`` checks that the worker
    process returns the same numbers.
    """
    cache: dict = {}

    def get(name: str, split: str) -> dict:
        key = (name, split)
        if key not in cache:
            cache[key] = ev.evaluate(EXAMPLE / prove.CANDIDATES[name], split, prove.PUBLIC, prove.SEALED, isolate=False)
        return cache[key]

    return get
