"""Shared fixtures for the finance-signal example tests.

The tests live next to the example (not in the kit's ``tests/`` folder) because the example is a
self-contained unit: its evaluator, its data generator and its candidates are tested against each
other and against the kit's core in ``scripts/swarmlab``.

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest examples/finance-signal -q -p no:cacheprovider
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__ folders out of the example (the evaluator dir is hashed and copied)

EXAMPLE = Path(__file__).resolve().parents[1]   # maintainer material: generator, tools, reference candidates, tests
PROBLEM = EXAMPLE / "problem"                   # what a swarm is pointed at: contract, documents, baseline, evaluator, data
KIT = EXAMPLE.parents[1]
sys.path.insert(0, str(KIT / "scripts"))

import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about five seconds")


def load_module(path: Path, name: str):
    """Import a standalone script of the example by path (they are not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def prep():
    return load_module(EXAMPLE / "prepare.py", "fs_prepare")


@pytest.fixture(scope="session")
def ev():
    return load_module(PROBLEM / "evaluator" / "evaluate.py", "fs_evaluate")


@pytest.fixture(scope="session")
def small(prep, tmp_path_factory):
    """A small dataset with the real layout in miniature: 6 assets, 110 days, written by prepare.py."""
    layout = prep.Layout(n_assets=6, train_days=40, gap_days=2, slice_days=12)
    root = tmp_path_factory.mktemp("small_data")
    prep.write_dataset(root, layout=layout, seed=4242)

    class Small:
        pass

    s = Small()
    s.layout, s.root, s.public, s.sealed = layout, root, root / "public", root / "sealed"
    return s


@pytest.fixture(scope="session")
def shipped():
    class Shipped:
        public = PROBLEM / "data" / "public"
        sealed = PROBLEM / "data" / "sealed"
        manifest = PROBLEM / "data" / "manifest.json"

    return Shipped()
