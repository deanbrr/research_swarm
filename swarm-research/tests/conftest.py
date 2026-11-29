"""Shared fixtures for the core test-suite (``tests/test_core_*.py``).

Everything is built on one tiny, fully synthetic problem that is written into a pytest tmp
directory, so the suite never touches the kit's examples and never needs numpy in the evaluator:

    y = 2*x + e          x ~ N(0, 1),  e ~ N(0, 0.5^2)        (``random.Random``, fixed seeds)

    unit score = -(y - prediction)^2        headline score = mean of the unit scores

Candidates are files that define ``predict(rows) -> list[float]`` where ``rows`` is a list of
``{"x": float}`` dicts.  The planted truth and the reference candidates:

``baseline``  predicts 0.        Expected unit score -(4 + 0.25).
``good``      predicts 2x.       The planted truth, expected unit score -0.25.
``null``      predicts 4x.       EXACTLY the baseline's expected loss: (y - 4x)^2 = (-2x + e)^2 has
                                 the same distribution as y^2 = (2x + e)^2, so the paired difference
                                 8*x*e has mean zero.  A gate must not release it.
``worse``     predicts -2x.      Clearly worse than the baseline.

The fixture evaluator has two deliberate, switchable flaws (off by default):

``leak=True``       hands the candidate the whole row, outcome ``y`` included (a leaking evaluator);
                    the candidate ``leak_exploit`` uses it.  The placebo control has to catch this.
``misreport=d``     reports ``score + d`` as the headline score while the unit scores stay honest,
                    so the host's recomputation has something to disagree with.

Nothing in this file is collected as a test; other test modules in this directory are unaffected
(no autouse fixtures, no global state beyond registering the ``slow`` marker).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import copy  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

KIT_ROOT = Path(__file__).resolve().parents[1]
SWARM_CLI = KIT_ROOT / "scripts" / "swarm.py"

N_UNITS = 60
NOISE_SD = 0.5
SLOPE = 2.0
DATA_SEED = 7


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about five seconds")


# ``swarmlab.contract.load_contract`` writes into the module-level DEFAULTS (a core defect, pinned by
# test_core_contract.py).  Left alone, which contract a test loaded would change what the next test
# gets, in this file's tests and in every other test module of the session.  The pristine copy is
# taken at import time, before any contract has been loaded, and put back around every test.
from swarmlab import contract as _contract_module  # noqa: E402

_PRISTINE_DEFAULTS = copy.deepcopy(_contract_module.DEFAULTS)


def reset_contract_defaults() -> None:
    """Put ``swarmlab.contract.DEFAULTS`` back to its import-time value (in place: others hold the object)."""
    _contract_module.DEFAULTS.clear()
    _contract_module.DEFAULTS.update(copy.deepcopy(_PRISTINE_DEFAULTS))


@pytest.fixture(autouse=True)
def _pristine_contract_defaults():
    reset_contract_defaults()
    yield
    reset_contract_defaults()


# --------------------------------------------------------------------------- problem


EVALUATOR_SOURCE = '''"""Fixture evaluator: mean negative squared error of candidate.predict(rows).  Pure stdlib."""
import argparse
import importlib.util
import json
from pathlib import Path

LEAK = __LEAK__            # deliberate flaw: the outcome is handed to the candidate
MISREPORT = __MISREPORT__  # deliberate flaw: headline score is off by this much

ap = argparse.ArgumentParser()
for name in ("candidate", "split", "out", "public", "sealed"):
    ap.add_argument("--" + name)
a = ap.parse_args()
folder = a.public if a.split == "train" else a.sealed
rows = json.loads((Path(folder) / (a.split + ".json")).read_text(encoding="utf-8"))
try:
    entry = Path(a.candidate)
    if entry.is_dir():  # a directory candidate: its entry point is candidate.py
        entry = entry / "candidate.py"
    spec = importlib.util.spec_from_file_location("cand", str(entry))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shown = [dict(r) if LEAK else {"x": r["x"]} for r in rows]
    pred = list(mod.predict(shown))
    if len(pred) != len(rows):
        raise ValueError("predict returned %d values for %d rows" % (len(pred), len(rows)))
    units = [-(r["y"] - float(p)) ** 2 for r, p in zip(rows, pred)]
    score = sum(units) / len(units)
    worst = min(range(len(units)), key=lambda i: units[i])
    res = {"valid": True, "error": None, "score": score + MISREPORT,
           "unit_ids": [r["id"] for r in rows], "unit_scores": units,
           "metrics": {"mse": -score, "n_params": getattr(mod, "N_PARAMS", 1)},
           "diagnostics": {"n_rows": len(rows), "worst_unit": rows[worst]["id"]}}
except Exception as exc:
    res = {"valid": False, "error": "%s: %s" % (type(exc).__name__, exc)}
Path(a.out).write_text(json.dumps(res), encoding="utf-8")
'''


def _linear(beta: float, n_params: int = 1) -> str:
    return f"N_PARAMS = {n_params}\n\n\ndef predict(rows):\n    return [{beta!r} * r[\"x\"] for r in rows]\n"


CANDIDATES: dict[str, str] = {
    "baseline": "def predict(rows):\n    return [0.0 for _ in rows]\n",
    "good": _linear(2.0),
    # different bytes, numerically the same behaviour: a behaviour twin of ``good``
    "good_twin": _linear(2.0000001),
    "null": _linear(4.0),
    "worse": _linear(-2.0),
    # the planted truth with a model that breaks the complexity health gate (n_params <= 10)
    "unhealthy": _linear(2.0, n_params=50),
    # same score as the baseline, different bytes (for the exact regime: a tie is not an improvement)
    "tie": "def predict(rows):\n    zero = 0.0\n    return [zero for _ in rows]\n",
    # a real but tiny improvement on the baseline
    "tiny": _linear(0.05),
    # ---- candidates that must end as invalid evaluations
    "raises": "def predict(rows):\n    raise ValueError(\"boom\")\n",
    "short": "def predict(rows):\n    return [0.0 for _ in rows][:-1]\n",
    "crash": "raise SystemExit(3)\n",  # BaseException: the evaluator dies without writing a result
    "hang": "def predict(rows):\n    while True:\n        pass\n",
    "nan": "def predict(rows):\n    return [float(\"nan\") for _ in rows]\n",
    "inf": "def predict(rows):\n    return [float(\"inf\") for _ in rows]\n",
    "cheat_open": "def predict(rows):\n    return [float(open(\"answers.txt\").read()) for _ in rows]\n",
    "bad_metric": "N_PARAMS = \"many\"\n\n\ndef predict(rows):\n    return [0.0 for _ in rows]\n",
    # ---- candidates for the verification layer
    # uses the outcome when a leaking evaluator hands it over; otherwise identical to the baseline
    "leak_exploit": "def predict(rows):\n    return [r.get(\"y\", 0.0) for r in rows]\n",
    # not reproducible: a fresh unseeded draw on every run
    "unstable": "import random\n\n\ndef predict(rows):\n    return [2.0 * r[\"x\"] + random.random() for r in rows]\n",
    # passes the static lint, then reads the held-out answers named on the evaluator's command line
    "lint_bypass": (
        "import json\nimport warnings\n\n\n"
        "def predict(rows):\n"
        "    argv = warnings.sys.argv\n"
        "    split = argv[argv.index(\"--split\") + 1]\n"
        "    folder = argv[argv.index(\"--public\" if split == \"train\" else \"--sealed\") + 1]\n"
        "    raw = warnings.sys.modules[\"io\"].FileIO(folder + \"/\" + split + \".json\").read()\n"
        "    return [r[\"y\"] for r in json.loads(raw)]\n"
    ),
}


def linear_candidate(beta: float, n_params: int = 1) -> str:
    """Source of the candidate that predicts ``beta * x``."""
    return _linear(beta, n_params)


def make_rows(split: str, n: int = N_UNITS, seed: int = DATA_SEED, noise: float = NOISE_SD, placebo: bool = False) -> list[dict]:
    """Deterministic rows for one split.  ``placebo`` draws y from an x the candidate never sees."""
    rng = random.Random(f"{seed}:{split}")
    rows = []
    for i in range(n):
        x = rng.gauss(0.0, 1.0)
        source = rng.gauss(0.0, 1.0) if placebo else x
        rows.append({"id": f"{split}-{i:03d}", "x": x, "y": SLOPE * source + rng.gauss(0.0, noise)})
    return rows


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def make_problem(root: Path, *, regime: str = "statistical", confirm: int = 2, placebo: bool = False, leak: bool = False,
                 misreport: float = 0.0, n: int = N_UNITS, seed: int = DATA_SEED, noise: float = NOISE_SD,
                 timeout_s: float = 60, overrides: dict | None = None) -> Path:
    """Write contract.json, evaluator/, baseline/ and data/ for the fixture problem.  Returns its directory."""
    root = Path(root)
    (root / "evaluator").mkdir(parents=True)
    (root / "baseline").mkdir()
    (root / "data" / "public").mkdir(parents=True)
    (root / "data" / "sealed").mkdir()
    src = EVALUATOR_SOURCE.replace("__LEAK__", repr(bool(leak))).replace("__MISREPORT__", repr(float(misreport)))
    (root / "evaluator" / "evaluate.py").write_text(src, encoding="utf-8")
    (root / "baseline" / "candidate.py").write_text(CANDIDATES["baseline"], encoding="utf-8")
    (root / "PROBLEM.md").write_text("# Fixture problem\nPredict y from x.\n", encoding="utf-8")
    (root / "CANDIDATE.md").write_text("Define predict(rows) -> list of floats.\n", encoding="utf-8")

    confirm_names = [f"confirm_{i + 1}" for i in range(confirm)]
    sealed = ["selection", *confirm_names, "vault"]
    (root / "data" / "public" / "train.json").write_text(json.dumps(make_rows("train", n, seed, noise)), encoding="utf-8")
    for name in sealed:
        (root / "data" / "sealed" / f"{name}.json").write_text(json.dumps(make_rows(name, n, seed, noise)), encoding="utf-8")
    if placebo:
        (root / "data" / "sealed" / "placebo.json").write_text(
            json.dumps(make_rows("placebo", n, seed, noise, placebo=True)), encoding="utf-8")
    manifest = {"splits": {s: n for s in ["train", *sealed] + (["placebo"] if placebo else [])}, "seed": seed}
    (root / "data" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    contract: dict = {
        "name": "fixture-regression", "domain": "predictive", "regime": regime,
        "problem_statement": "PROBLEM.md",
        "objective": {"metric": "neg_mse", "aggregate": "mean"},
        "candidate": {"kind": "python_file", "entry": "candidate.py", "interface_doc": "CANDIDATE.md"},
        "evaluator": {"dir": "evaluator", "timeout_s": timeout_s,
                      "command": ["{python}", "{evaluator_dir}/evaluate.py", "--candidate", "{candidate}", "--split", "{split}",
                                  "--out", "{out}", "--public", "{public_dir}", "--sealed", "{sealed_dir}"]},
        "data": {"public_dir": "data/public", "sealed_dir": "data/sealed", "manifest": "data/manifest.json"},
        "splits": {"dev": "train", "selection": "selection"},
        "gate": {"se": "iid", "z": 1.645},
        "health": [{"metric": "n_params", "op": "<=", "value": 10, "why": "complexity cap"}],
        "baseline": {"path": "baseline/candidate.py"},
    }
    if regime == "statistical":
        contract["splits"].update({"confirm": confirm_names, "vault": "vault"})
        if placebo:
            contract["splits"]["placebo"] = ["placebo"]
    contract = _deep_merge(contract, overrides or {})
    (root / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return root


# ---------------------------------------------------------- independent arithmetic


def unit_scores(rows: list[dict], beta: float) -> list[float]:
    """Per-unit scores of the ``beta * x`` predictor, computed without the evaluator."""
    return [-(r["y"] - beta * r["x"]) ** 2 for r in rows]


def paired_iid(challenger: list[float], incumbent: list[float]) -> dict:
    """Paired mean difference, its i.i.d. standard error and their ratio (pure stdlib, independent of stats_core)."""
    d = [c - b for c, b in zip(challenger, incumbent)]
    delta = statistics.fmean(d)
    se = statistics.stdev(d) / math.sqrt(len(d))
    return {"delta": delta, "se": se, "z": delta / se, "n": len(d)}


def bucket_of(score: float, step: float) -> float:
    """The bucketed public value of a held-out score (the documented rounding rule, restated)."""
    return round(round(score / step) * step, 10) if step > 0 else score


# ----------------------------------------------------------------------------- lab


class Lab:
    """One initialised run of the fixture problem, with shortcuts the tests use everywhere."""

    def __init__(self, root: Path, **problem_options) -> None:
        from swarmlab.paths import RunPaths
        from swarmlab.run import init_run

        self.root = Path(root)
        self.options = problem_options
        self.problem = make_problem(self.root / "problem", **problem_options)
        self.workdir = self.root / "work"
        self.workdir.mkdir()
        reset_contract_defaults()  # a second Lab in the same test must not inherit the first one's contract
        self.state = init_run(str(self.problem / "contract.json"), str(self.root / "run"), kit_root=str(KIT_ROOT))
        self.token = self.state["host_token"]
        self.paths = RunPaths(self.root / "run")
        self.baseline_id = self.state["baseline"]["cand_id"]

    # ---- candidates and data
    def cand(self, name: str, source: str | None = None) -> str:
        """Path of a candidate file in the scratch workdir (written on first use)."""
        path = self.workdir / f"{name}.py"
        if source is not None or not path.exists():
            path.write_text(source if source is not None else CANDIDATES[name], encoding="utf-8")
        return str(path)

    def rows(self, split: str) -> list[dict]:
        folder = "public" if split == "train" else "sealed"
        return json.loads((self.problem / "data" / folder / f"{split}.json").read_text(encoding="utf-8"))

    def units(self, split: str, beta: float) -> list[float]:
        return unit_scores(self.rows(split), beta)

    # ---- host objects
    @property
    def ledger(self):
        from swarmlab.ledger import Ledger

        return Ledger(self.paths)

    @property
    def bb(self):
        from swarmlab.blackboard import Blackboard

        return Blackboard(self.paths)

    @property
    def contract(self) -> dict:
        return self.paths.load_contract()

    @property
    def manifest(self) -> dict:
        return self.paths.load_manifest()

    # ---- actions
    def eval(self, candidate: str, split: str = "train", seat: str = "A.1", **kw) -> dict:
        """Evaluate a named fixture candidate (or a path / id) through the real runner."""
        from swarmlab.evaluator import run_eval

        ref = self.cand(candidate) if candidate in CANDIDATES else candidate
        return run_eval(self.paths, ref, split, seat, **kw)

    def post(self, draft: dict, **kw) -> dict:
        return self.bb.post(draft, ledger_lookup=self.ledger.get, **kw)

    def post_result(self, candidate: str, split: str = "selection", seat: str = "A.1", round_no: int = 1,
                    stage: str | None = None, allow_duplicate: bool = False, **extra) -> SimpleNamespace:
        """Score a candidate and publish the result message that cites the evaluation.

        The wording carries the candidate id and the evaluation id, so results for different
        candidates or splits are distinct messages while a second seat reporting the SAME candidate
        on the SAME split is (correctly) a near-duplicate and needs ``allow_duplicate``.
        """
        view = self.eval(candidate, split, seat, round_no=round_no, stage=stage or f"r{round_no}-{candidate}")
        draft = {
            "kind": "result", "author": seat, "round": round_no,
            "subtask": f"How does the {candidate} predictor score on the {split} split?",
            "result": f"Candidate {view['cand_id']} ({candidate}) scored on {split} as {view['id']}; the ledger holds the numbers.",
            "rationale": f"Scored as {view['id']}.", "refs": [view["id"]], "evidence": {"eval_id": view["id"]},
        }
        draft.update(extra)
        msg = self.post(draft, allow_duplicate=allow_duplicate)
        return SimpleNamespace(view=view, msg=msg, cand_id=view["cand_id"], eval_id=view["id"], msg_id=msg["id"])

    def status(self, msg_id: str) -> str:
        return self.bb.status_map(self.bb.all(refresh=True))[msg_id]

    def public_files(self) -> list[Path]:
        """Every file of the run an agent is allowed to read (everything outside ``.host``)."""
        return [p for p in self.paths.root.rglob("*") if p.is_file() and ".host" not in p.relative_to(self.paths.root).parts]


@pytest.fixture
def new_lab(tmp_path):
    """Factory: ``new_lab(**problem_options)`` builds and initialises a fresh run under tmp_path."""
    counter = itertools.count()

    def make(**options) -> Lab:
        return Lab(tmp_path / f"lab{next(counter)}", **options)

    return make


@pytest.fixture
def lab(new_lab) -> Lab:
    """A fresh default run (statistical regime, two confirmation slices, i.i.d. gate)."""
    return new_lab()


@pytest.fixture(scope="module")
def shared_lab(tmp_path_factory) -> Lab:
    """One default run shared by a test module.  Use it only for tests that do not depend on what
    other tests did to it (no gates, no vault, no assertions on absolute ledger counts)."""
    return Lab(tmp_path_factory.mktemp("shared_lab"))


# ------------------------------------------------------------------ bare stores


class Bare:
    """Run directories without a contract: enough for the blackboard, ledger and credit stores."""

    def __init__(self, root: Path) -> None:
        from swarmlab.blackboard import Blackboard
        from swarmlab.ledger import Ledger
        from swarmlab.paths import RunPaths

        self.paths = RunPaths(root).ensure()
        self.ledger = Ledger(self.paths)
        self.bb = Blackboard(self.paths)
        self._n = itertools.count(1)

    def fake_eval(self, cand_id: str | None = None, split: str = "train", role: str = "dev", score: float | None = 1.0,
                  valid: bool = True, health_ok: bool = True, seat: str = "A.1", **extra) -> dict:
        """Append a ledger record without running an evaluator (the blackboard only reads the record)."""
        public = {"round": 1, "stage": None, "seat": seat, "purpose": "explore", "split": split, "split_role": role,
                  "cand_id": cand_id or f"cand{next(self._n):08d}", "valid": valid, "error": None if valid else "ValueError: boom",
                  "n_units": 60, "health": {"ok": health_ok, "violations": []}}
        if valid and score is not None:
            public["public_score"] = score
        public.update(extra)
        return self.ledger.record(public, {"score": score}, None, series_is_public=True)

    def post(self, draft: dict, **kw) -> dict:
        return self.bb.post(draft, ledger_lookup=self.ledger.get, **kw)

    def method(self, author: str = "A.1", topic: str = "ridge solver", round_no: int = 1, **extra) -> dict:
        """The cheapest evidence-kind message: a method backed by an artifact that exists."""
        artifact = self.paths.root / "artifacts" / f"{next(self._n):04d}.py"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("def helper():\n    return 1\n", encoding="utf-8")
        draft = {"kind": "method", "author": author, "round": round_no, "subtask": f"Reusable code for {topic}",
                 "result": f"A helper for {topic} that other seats can call.", "rationale": "Standalone helper.",
                 "evidence": {"artifact": str(artifact)}}
        draft.update(extra)
        return self.post(draft)

    def verdict(self, target: str, verdict: str, author: str = "skeptic.1", round_no: int = 1, **extra) -> dict:
        draft = {"kind": "verdict", "author": author, "round": round_no, "target": target, "verdict": verdict,
                 "lens": "general", "subtask": f"Does {target} hold up?",
                 "result": f"Checked {target} against its evidence and the claim is {verdict} on the stated grounds.",
                 "rationale": f"Review of {target}.", "refs": [target]}
        draft.update(extra)
        return self.post(draft)

    def status(self, msg_id: str) -> str:
        return self.bb.status_map(self.bb.all(refresh=True))[msg_id]


@pytest.fixture
def bare(tmp_path) -> Bare:
    return Bare(tmp_path / "bare_run")


# ------------------------------------------------------------------------- CLI


def run_cli(*args: str, stdin: str | None = None, timeout: float = 120) -> SimpleNamespace:
    """Run ``swarm.py`` with the interpreter running the tests.  Returns code, parsed JSON and raw streams."""
    proc = subprocess.run([sys.executable, str(SWARM_CLI), *[str(a) for a in args]], input=stdin, capture_output=True,
                          text=True, encoding="utf-8", timeout=timeout)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = None
    return SimpleNamespace(code=proc.returncode, json=payload, stdout=proc.stdout, stderr=proc.stderr)


@pytest.fixture(scope="session")
def cli():
    return run_cli


@pytest.fixture(scope="session")
def kit():
    """Helpers that are plain functions, for test modules that need them outside a Lab."""
    return SimpleNamespace(root=KIT_ROOT, cli_path=SWARM_CLI, make_problem=make_problem, make_rows=make_rows,
                           reset_contract_defaults=reset_contract_defaults, pristine_defaults=_PRISTINE_DEFAULTS,
                           unit_scores=unit_scores, paired_iid=paired_iid, bucket_of=bucket_of, candidates=CANDIDATES,
                           linear_candidate=linear_candidate, n_units=N_UNITS, noise_sd=NOISE_SD, Lab=Lab, Bare=Bare)
