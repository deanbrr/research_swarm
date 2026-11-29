import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# The problem contract: validation, defaults, split roles, health rules, freezing.

import json

import pytest

from swarmlab.contract import (
    DEFAULT_ALLOWED_IMPORTS,
    all_splits,
    check_health,
    data_fingerprint,
    data_intact,
    evaluator_intact,
    freeze,
    load_contract,
)
from swarmlab.util import SwarmError, sha256_path


def write_problem(kit, tmp_path, mutate=None, **options) -> Path:
    """The fixture problem with its raw contract.json edited by ``mutate(dict)``."""
    root = kit.make_problem(tmp_path / "problem", **options)
    if mutate is not None:
        raw = json.loads((root / "contract.json").read_text(encoding="utf-8"))
        mutate(raw)
        (root / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    return root


def problems_of(kit, tmp_path, mutate, **options) -> list[str]:
    root = write_problem(kit, tmp_path, mutate, **options)
    with pytest.raises(SwarmError) as exc:
        load_contract(root / "contract.json")
    assert exc.value.message == "invalid problem contract"
    assert exc.value.details["contract"].endswith("contract.json")
    return exc.value.details["problems"]


def setter(*path, value):
    """mutate-callback that sets raw[path...] = value."""

    def apply(raw: dict) -> None:
        node = raw
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value

    return apply


# ------------------------------------------------------------------- validation


def test_fixture_contract_is_valid(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path) / "contract.json")
    assert c["name"] == "fixture-regression" and c["regime"] == "statistical"


DOCUMENTED_ERRORS = [
    ("name", lambda raw: raw.pop("name"), "name is required"),
    ("domain", setter("domain", value="astrology"), "domain must be one of"),
    ("regime", setter("regime", value="bayesian"), "regime must be one of"),
    ("objective aggregate", setter("objective", "aggregate", value="max"), "objective.aggregate must be one of"),
    ("gate aggregate", setter("gate", "aggregate", value="max"), "gate.aggregate must be one of"),
    ("gate se", setter("gate", "se", value="jackknife"), "gate.se must be one of"),
    ("gate reuse", setter("gate", "reuse", value="always"), "gate.reuse must be 'fresh' or 'alpha_spending'"),
    ("feedback mechanism", setter("selection_feedback", "mechanism", value="oracle"), "selection_feedback.mechanism must be one of"),
    ("command empty", setter("evaluator", "command", value=[]), "evaluator.command must be a non-empty list of strings"),
    ("command is a string", setter("evaluator", "command", value="python evaluate.py {candidate} {out}"),
     "evaluator.command must be a non-empty list of strings"),
    ("command holds non-strings", setter("evaluator", "command", value=["{candidate}", "{out}", 3]),
     "evaluator.command must be a non-empty list of strings"),
    ("command without {out}", setter("evaluator", "command", value=["{python}", "evaluate.py", "{candidate}"]),
     "evaluator.command must contain the {candidate} and {out} placeholders"),
    ("command without {candidate}", setter("evaluator", "command", value=["{python}", "evaluate.py", "{out}"]),
     "evaluator.command must contain the {candidate} and {out} placeholders"),
    ("evaluator dir", setter("evaluator", "dir", value="no_such_dir"), "evaluator.dir does not exist"),
    ("baseline missing file", setter("baseline", "path", value="baseline/missing.py"), "baseline.path is required and must exist"),
    ("baseline absent", setter("baseline", "path", value=None), "baseline.path is required and must exist"),
    ("no selection", setter("splits", "selection", value=None), "statistical regime needs splits.selection"),
    ("no confirm", setter("splits", "confirm", value=[]), "statistical regime needs splits.confirm"),
    ("confirm not a list", setter("splits", "confirm", value="confirm_1"), "statistical regime needs splits.confirm"),
    ("no vault", setter("splits", "vault", value=None), "statistical regime needs splits.vault"),
    ("selection reuses dev", setter("splits", "selection", value="train"), "split names must be distinct"),
    ("confirm repeats a slice", setter("splits", "confirm", value=["confirm_1", "confirm_1"]), "split names must be distinct"),
    ("vault reuses a confirm slice", setter("splits", "vault", value="confirm_2"), "split names must be distinct"),
    ("placebo reuses the vault", setter("splits", "placebo", value=["vault"]), "split names must be distinct"),
    ("aux reuses dev", setter("splits", "aux", value=["train"]), "split names must be distinct"),
    ("exact aggregate in statistical regime", setter("gate", "aggregate", value="exact"),
     "gate.aggregate 'exact' is only for the exact regime"),
    ("exact objective inherited by the gate", setter("objective", "aggregate", value="exact"),
     "gate.aggregate 'exact' is only for the exact regime"),
    ("aux not a list", setter("splits", "aux", value="bound"), "splits.aux must be a list of split names"),
    ("placebo not a list", setter("splits", "placebo", value="placebo"), "splits.placebo must be a list of split names"),
    ("confirm string is not a list", setter("splits", "confirm", value="confirm_1"), "splits.confirm must be a list of split names"),
    ("health op", setter("health", value=[{"metric": "n_params", "op": "~", "value": 1}]), "bad health rule"),
    ("health without metric", setter("health", value=[{"op": "<=", "value": 1}]), "bad health rule"),
    ("health rule not an object", setter("health", value=["n_params <= 10"]), "bad health rule"),
    ("negative z", setter("gate", "z", value=-1.0), "gate.z must be a non-negative number"),
    ("z as text", setter("gate", "z", value="1.645"), "gate.z must be a non-negative number"),
]


@pytest.mark.parametrize("mutate,fragment", [pytest.param(m, f, id=i) for i, m, f in DOCUMENTED_ERRORS])
def test_each_documented_error_fires(kit, tmp_path, mutate, fragment):
    problems = problems_of(kit, tmp_path, mutate)
    assert any(fragment in p for p in problems), problems


def test_missing_placebo_reference_is_reported(kit, tmp_path):
    problems = problems_of(kit, tmp_path, setter("placebo", "reference", value="baseline/no_such_reference.py"), placebo=True)
    assert any("placebo.reference does not exist" in p for p in problems), problems


def test_all_problems_are_reported_together(kit, tmp_path):
    def mutate(raw):
        raw.pop("name")
        raw["domain"] = "astrology"
        raw["gate"]["z"] = -3
        raw["splits"]["vault"] = None

    problems = problems_of(kit, tmp_path, mutate)
    assert len(problems) == 4, problems


def test_statistical_regime_requires_selection_confirm_and_vault(kit, tmp_path):
    def mutate(raw):
        raw["splits"] = {"dev": "train", "selection": None}

    problems = problems_of(kit, tmp_path, mutate)
    for needed in ("needs splits.selection", "needs splits.confirm", "needs splits.vault"):
        assert any(needed in p for p in problems), (needed, problems)


def test_exact_and_judgment_regimes_need_no_confirmation_data(kit, tmp_path):
    exact = load_contract(kit.make_problem(tmp_path / "exact", regime="exact") / "contract.json")
    assert exact["splits"]["confirm"] == [] and exact["splits"]["vault"] is None
    (tmp_path / "judgment").mkdir()
    (tmp_path / "judgment" / "contract.json").write_text(json.dumps({"name": "essay", "regime": "judgment"}), encoding="utf-8")
    judgment = load_contract(tmp_path / "judgment" / "contract.json")
    assert judgment["evaluator"]["command"] is None and judgment["baseline"]["path"] is None


def test_exact_aggregate_is_allowed_in_the_exact_regime(kit, tmp_path):
    root = kit.make_problem(tmp_path / "exact", regime="exact", overrides={"objective": {"aggregate": "exact"}})
    c = load_contract(root / "contract.json")
    assert c["gate"]["aggregate"] == "exact"


def test_contract_file_errors(kit, tmp_path):
    with pytest.raises(SwarmError, match="contract not found"):
        load_contract(tmp_path / "nowhere" / "contract.json")
    (tmp_path / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(SwarmError, match="must be a JSON object"):
        load_contract(tmp_path / "list.json")


def test_a_directory_is_accepted_in_place_of_the_file(kit, tmp_path):
    root = write_problem(kit, tmp_path)
    assert load_contract(root)["_contract_path"] == (root / "contract.json").resolve().as_posix()


@pytest.mark.parametrize("key", ["confirm", "aux", "placebo"])
def test_non_iterable_split_lists_are_reported_not_crashed(kit, tmp_path, key):
    problems = problems_of(kit, tmp_path, setter("splits", key, value=5))
    assert any(f"splits.{key} must be a list" in p for p in problems)


def test_health_rule_without_value_is_rejected(kit, tmp_path):
    problems = problems_of(kit, tmp_path, setter("health", value=[{"metric": "n_params", "op": "<="}]))
    assert any("bad health rule" in p for p in problems)


# --------------------------------------------------------------------- defaults


def test_defaults_are_filled(kit, tmp_path):
    def mutate(raw):
        for key in ("gate", "health", "domain", "problem_statement"):
            raw.pop(key)
        raw["evaluator"].pop("timeout_s")

    c = load_contract(write_problem(kit, tmp_path, mutate) / "contract.json")
    assert c["schema"] == "swarm-contract/1" and c["domain"] == "general"
    expected_gate = {
        "aggregate": "mean", "se": "ewc", "z": 1.645, "min_effect": 0.0, "hac_lags": None, "ewc_dof": None, "block": None,
        "bootstrap_B": 2000, "max_challengers": 1, "reuse": "fresh", "exact_tolerance": 1e-9,
        "require_wilcoxon": False, "min_shared_units": 1.0, "alpha_schedule": "fixed",
    }
    assert {k: c["gate"].get(k, "<missing>") for k in expected_gate} == expected_gate
    assert c["selection_feedback"] == {"mechanism": "bucket", "step_se": 1.0, "min_step": 0.0, "budget_per_stage": 2}
    assert c["evaluator"]["timeout_s"] == 900 and c["evaluator"]["deterministic"] is True
    assert c["health"] == [] and c["splits"]["aux"] == [] and c["splits"]["placebo"] == []
    assert c["blackboard"] == {"read_budget_per_stage": 12, "decay": 0.9}
    assert c["placebo"]["z"] == 2.326
    assert c["candidate"]["max_bytes"] == 2_000_000
    policy = c["candidate"]["policy"]
    assert policy["lint"] is True and policy["allowed_imports"] == DEFAULT_ALLOWED_IMPORTS
    assert {"numpy", "pandas", "sklearn", "json", "math"} <= set(policy["allowed_imports"])
    assert not {"os", "sys", "subprocess", "socket", "pathlib", "io", "pickle", "importlib"} & set(policy["allowed_imports"])


def test_nested_overrides_keep_sibling_defaults(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path, setter("gate", value={"z": 2.0})) / "contract.json")
    assert c["gate"]["z"] == 2.0 and c["gate"]["se"] == "ewc" and c["gate"]["bootstrap_B"] == 2000


def test_gate_aggregate_defaults_to_the_objective(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path, setter("objective", "aggregate", value="sharpe")) / "contract.json")
    assert c["gate"]["aggregate"] == "sharpe"


def test_paths_are_resolved_against_the_contract_directory(kit, tmp_path):
    root = write_problem(kit, tmp_path)
    c = load_contract(root / "contract.json")
    here = root.resolve()
    assert c["_contract_dir"] == here.as_posix()
    assert c["evaluator"]["dir"] == (here / "evaluator").as_posix()
    assert c["data"]["public_dir"] == (here / "data" / "public").as_posix()
    assert c["data"]["sealed_dir"] == (here / "data" / "sealed").as_posix()
    assert c["data"]["manifest"] == (here / "data" / "manifest.json").as_posix()
    assert c["baseline"]["path"] == (here / "baseline" / "candidate.py").as_posix()
    assert c["problem_statement"] == (here / "PROBLEM.md").as_posix()
    assert c["candidate"]["interface_doc"] == (here / "CANDIDATE.md").as_posix()


def test_placebo_reference_defaults_to_the_baseline(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path, placebo=True) / "contract.json")
    assert c["placebo"]["reference"] == c["baseline"]["path"]


def _two_contracts_without_a_gate_section(kit, tmp_path) -> tuple[Path, Path]:
    def strip(aggregate):
        def mutate(raw):
            raw.pop("gate")
            raw["objective"]["aggregate"] = aggregate

        return mutate

    first = kit.make_problem(tmp_path / "first")
    second = kit.make_problem(tmp_path / "second")
    for root, aggregate in ((first, "mean"), (second, "sharpe")):
        raw = json.loads((root / "contract.json").read_text(encoding="utf-8"))
        strip(aggregate)(raw)
        (root / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    return first, second


def test_loading_a_contract_leaves_the_module_defaults_alone(kit, tmp_path):
    from swarmlab import contract as contract_module

    first, _ = _two_contracts_without_a_gate_section(kit, tmp_path)
    load_contract(first / "contract.json")
    assert contract_module.DEFAULTS == kit.pristine_defaults


def test_a_second_contract_does_not_inherit_from_the_first(kit, tmp_path):
    first, second = _two_contracts_without_a_gate_section(kit, tmp_path)
    load_contract(first / "contract.json")
    c = load_contract(second / "contract.json")
    assert c["gate"]["aggregate"] == "sharpe"
    assert c["placebo"]["reference"] == c["baseline"]["path"]


# ------------------------------------------------------------------ split roles


def test_all_splits_maps_every_name_to_its_role(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path, placebo=True, overrides={"splits": {"aux": ["bound"]}}) / "contract.json")
    assert all_splits(c) == {"train": "dev", "selection": "selection", "confirm_1": "confirm", "confirm_2": "confirm",
                             "vault": "vault", "bound": "aux", "placebo": "placebo"}


# ----------------------------------------------------------------- health rules


RULE = {"metric": "turnover", "op": "<=", "value": 0.5, "why": "cost cap"}


def test_health_passes_inside_the_limit():
    assert check_health([RULE], {"turnover": 0.5}) == {"ok": True, "violations": []}


def test_health_violation_names_metric_value_and_rule():
    out = check_health([RULE], {"turnover": 0.7})
    assert out == {"ok": False, "violations": [
        {"metric": "turnover", "value": 0.7, "rule": "<= 0.5", "hard": True, "why": "cost cap"}]}


@pytest.mark.parametrize("op,value,limit,ok", [
    ("<=", 1.0, 1.0, True), ("<=", 1.1, 1.0, False),
    (">=", 1.0, 1.0, True), (">=", 0.9, 1.0, False),
    ("<", 0.9, 1.0, True), ("<", 1.0, 1.0, False),
    (">", 1.1, 1.0, True), (">", 1.0, 1.0, False),
    ("==", 3, 3, True), ("==", 4, 3, False),
    ("!=", 4, 3, True), ("!=", 3, 3, False),
])
def test_health_operators(op, value, limit, ok):
    assert check_health([{"metric": "m", "op": op, "value": limit}], {"m": value})["ok"] is ok


def test_soft_health_rule_is_reported_but_does_not_fail():
    out = check_health([dict(RULE, hard=False)], {"turnover": 0.9})
    assert out["ok"] is True and out["violations"][0]["hard"] is False


def test_missing_metric_fails_unless_the_rule_is_optional():
    missing = check_health([RULE], {})
    assert missing["ok"] is False and missing["violations"][0]["problem"] == "metric missing from evaluator output"
    assert check_health([RULE], {"turnover": None})["ok"] is False
    assert check_health([dict(RULE, required=False)], {}) == {"ok": True, "violations": []}


def test_nan_metric_fails_a_bound():
    assert check_health([RULE], {"turnover": float("nan")})["ok"] is False


def test_no_rules_means_healthy():
    assert check_health([], {"anything": 1}) == {"ok": True, "violations": []}
    assert check_health(None, {}) == {"ok": True, "violations": []}


def test_non_numeric_metric_is_a_violation_not_a_crash():
    out = check_health([RULE], {"turnover": "a lot"})
    assert out["ok"] is False


# --------------------------------------------------------------------- freezing


def test_freeze_copies_and_hashes_the_evaluator(kit, tmp_path):
    root = write_problem(kit, tmp_path)
    c = load_contract(root / "contract.json")
    run_root = tmp_path / "run"
    run_root.mkdir()
    frozen = freeze(c, run_root)
    copy = run_root / "evaluator" / "evaluate.py"
    assert copy.read_bytes() == (root / "evaluator" / "evaluate.py").read_bytes()
    ev = frozen["evaluator"]
    assert ev["dir"] == (run_root / "evaluator").as_posix()
    assert ev["source_dir"] == c["evaluator"]["dir"]
    assert ev["sha256"] == sha256_path(run_root / "evaluator") and len(ev["sha256"]) == 64
    assert frozen["baseline"]["sha256"] == sha256_path(root / "baseline" / "candidate.py")
    assert len(frozen["_sha256"]) == 64
    assert c["evaluator"]["dir"] != ev["dir"], "the caller's contract must not be mutated"
    assert evaluator_intact(frozen) == (True, ev["sha256"])


def test_evaluator_intact_detects_edits_and_new_files(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path) / "contract.json")
    run_root = tmp_path / "run"
    run_root.mkdir()
    frozen = freeze(c, run_root)
    target = run_root / "evaluator" / "evaluate.py"
    original = target.read_text(encoding="utf-8")

    target.write_text(original + "\n# moved goalposts\n", encoding="utf-8")
    intact, actual = evaluator_intact(frozen)
    assert intact is False and actual != frozen["evaluator"]["sha256"]

    target.write_text(original, encoding="utf-8")
    assert evaluator_intact(frozen)[0] is True

    (run_root / "evaluator" / "helper.py").write_text("X = 1\n", encoding="utf-8")
    assert evaluator_intact(frozen)[0] is False


def test_evaluator_hash_ignores_bytecode_caches_and_line_endings(kit, tmp_path):
    c = load_contract(write_problem(kit, tmp_path) / "contract.json")
    run_root = tmp_path / "run"
    run_root.mkdir()
    frozen = freeze(c, run_root)
    cache = run_root / "evaluator" / "__pycache__"
    cache.mkdir()
    (cache / "evaluate.cpython-312.pyc").write_bytes(b"\x00\x01")
    assert evaluator_intact(frozen)[0] is True
    target = run_root / "evaluator" / "evaluate.py"
    unix = target.read_bytes().replace(b"\r\n", b"\n")
    for content in (unix, unix.replace(b"\n", b"\r\n")):
        target.write_bytes(content)
        assert evaluator_intact(frozen)[0] is True, "the same source with other line endings is the same evaluator"


def test_data_fingerprint_and_data_intact(kit, tmp_path):
    root = write_problem(kit, tmp_path)
    c = load_contract(root / "contract.json")
    run_root = tmp_path / "run"
    run_root.mkdir()
    frozen = freeze(c, run_root)
    fp = frozen["data"]["fingerprint"]
    sealed_files = sorted((root / "data" / "sealed").iterdir())
    assert fp["sealed"]["files"] == len(sealed_files) == 4
    assert fp["sealed"]["bytes"] == sum(f.stat().st_size for f in sealed_files)
    assert fp["public"]["files"] == 1
    assert data_fingerprint(root / "data" / "sealed") == fp["sealed"], "fingerprint is deterministic"
    assert data_fingerprint(None) is None and data_fingerprint(str(tmp_path / "missing")) is None
    assert data_intact(frozen) == {"ok": True, "changed": []}

    vault = root / "data" / "sealed" / "vault.json"
    vault.write_text(vault.read_text(encoding="utf-8") + " ", encoding="utf-8")
    changed = data_intact(frozen)
    assert changed["ok"] is False and [x["which"] for x in changed["changed"]] == ["sealed"]


def test_frozen_contract_hash_is_deterministic_and_tracks_the_contract(kit, tmp_path):
    root = kit.make_problem(tmp_path / "problem")
    run_root = tmp_path / "run"
    run_root.mkdir()
    first = freeze(load_contract(root / "contract.json"), run_root)
    again = freeze(load_contract(root / "contract.json"), run_root)
    assert first["_sha256"] == again["_sha256"]
    raw = json.loads((root / "contract.json").read_text(encoding="utf-8"))
    raw["gate"]["z"] = 2.0
    (root / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    changed = freeze(load_contract(root / "contract.json"), run_root)
    assert changed["_sha256"] != first["_sha256"]
