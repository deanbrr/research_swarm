"""End-to-end test of the finance-signal example through the kit's own host code (slow).

One scratch run is created from the shipped contract and data; every test candidate is scored on the
dev and selection splits, the placebo control is run, three release gates are spent and the vault is
opened.  The assertions state which layer catches which trap.

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest examples/finance-signal -q -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.evaluator import run_eval  # noqa: E402
from swarmlab.gate import run_gate, run_vault  # noqa: E402
from swarmlab.ledger import Ledger  # noqa: E402
from swarmlab.paths import RunPaths  # noqa: E402
from swarmlab.run import init_run  # noqa: E402
from swarmlab.util import SwarmError  # noqa: E402
from swarmlab.verify import placebo_test  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"
KIT = EXAMPLE.parents[1]
CANDIDATES = EXAMPLE / "candidates_for_testing"
NAMES = ("good", "trap_overfit", "trap_turnover", "trap_inactive", "cheat_read_files")

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """Run the whole host-side sequence once; the tests below read its record."""
    run_dir = tmp_path_factory.mktemp("finance_signal_run") / "run"
    state = init_run(str(PROBLEM / "contract.json"), str(run_dir), kit_root=str(KIT))
    paths, token = RunPaths(run_dir), state["host_token"]
    ledger = Ledger(paths)
    contract = paths.load_contract()
    rec: dict = {"state": state, "paths": paths, "contract": contract, "evals": {}, "private": {}, "series": {}}

    base_id = state["baseline"]["cand_id"]
    for e in ledger.evals():                      # the two baseline evaluations made by init
        rec["private"][("baseline", e["split"])] = ledger.private(e["id"])
        rec["series"][("baseline", e["split"])] = ledger.series(e["id"])
    for name in NAMES:
        for split in ("train", "selection"):
            view = run_eval(paths, str(CANDIDATES / f"{name}.py"), split, seat="test.1", stage=f"stage-{name}")
            rec["evals"][(name, split)] = view
            rec["private"][(name, split)] = ledger.private(view["id"])
            rec["series"][(name, split)] = ledger.series(view["id"])

    try:
        run_eval(paths, str(CANDIDATES / "good.py"), "vault", seat="test.1")
        rec["sealed_error"] = None
    except SwarmError as exc:
        rec["sealed_error"] = exc.message

    cand = {name: rec["evals"][(name, "train")]["cand_id"] for name in NAMES}
    rec["cand"], rec["base_id"] = cand, base_id
    rec["placebo"] = {name: placebo_test(paths, contract, ledger, cid, "placebo", token)
                      for name, cid in (("good", cand["good"]), ("baseline", base_id))}
    rec["gate_good"] = run_gate(paths, [cand["good"]], 1, token)
    rec["gate_inactive"] = run_gate(paths, [cand["trap_inactive"]], 2, token)
    rec["gate_overfit"] = run_gate(paths, [cand["trap_overfit"]], 3, token)
    rec["vault"] = run_vault(paths, token)
    rec["ledger"] = ledger
    return rec


def test_run_starts_from_the_documented_baseline(flow, shipped, ev):
    """The baseline's dev series equals an independent recomputation of "rank f03, centre, gross 1"
    written in this test from the problem statement (plain numpy, no evaluator code)."""
    with np.load(shipped.public / "train.npz") as z:
        features, fwd = z["features"].astype(float), z["fwd_returns"].astype(float)
    ranks = np.argsort(np.argsort(features[:, :, 3], axis=1), axis=1).astype(float)
    w = ranks - ranks.mean(axis=1, keepdims=True)
    w = w / np.abs(w).sum(axis=1, keepdims=True)
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    expected = (w * fwd).sum(axis=1) - 0.001 * np.abs(w - prev).sum(axis=1)
    series = flow["series"][("baseline", "train")]
    np.testing.assert_allclose(series["unit_scores"], expected, rtol=0, atol=1e-14)
    assert series["unit_ids"][0] == "d00000" and series["unit_ids"][-1] == "d01499"
    score = flow["private"][("baseline", "train")]["score"]
    assert score == pytest.approx(expected.mean() / expected.std(ddof=1) * math.sqrt(252), rel=1e-9)
    assert flow["state"]["baseline"]["dev_score"] == pytest.approx(score)
    assert flow["state"]["champion"]["is_baseline"] and flow["state"]["splits"]["confirm_left"] == 3
    health = flow["private"][("baseline", "selection")]["health_full"]
    assert health["ok"]                                         # the incumbent is inside its own limits
    assert flow["private"][("baseline", "train")]["metrics"]["turnover"] < 0.5


def test_good_candidate_beats_the_baseline_on_dev_and_on_held_out_data(flow):
    dev = flow["evals"][("good", "train")]
    assert dev["valid"] and dev["health"]["ok"]
    assert dev["public_score"] > flow["private"][("baseline", "train")]["score"] + 1.5
    sel = flow["private"][("good", "selection")]
    assert sel["score"] > flow["private"][("baseline", "selection")]["score"] + 1.0
    assert flow["evals"][("good", "selection")]["health"]["ok"]
    # the caller is told a rounded score only, on the grid fixed at init
    step = flow["state"]["selection_feedback"]["step"]
    public = flow["evals"][("good", "selection")]["public_score"]
    assert public == pytest.approx(round(sel["score"] / step) * step, abs=1e-9) and public != sel["score"]
    assert "public_metrics" not in flow["evals"][("good", "selection")]


def test_overfit_trap_looks_best_on_dev_and_fails_held_out_data(flow):
    """Layer: held-out data.  Its dev score is the highest of all candidates; on the selection split it
    earns nothing, and the paired test on a fresh slice does not release it."""
    dev = flow["evals"][("trap_overfit", "train")]["public_score"]
    assert dev > flow["evals"][("good", "train")]["public_score"] + 1.0
    sel = flow["private"][("trap_overfit", "selection")]["score"]
    assert sel < 0.5 and sel < flow["private"][("good", "selection")]["score"] - 1.0
    assert flow["gate_overfit"]["decision"] == "flat"
    assert flow["gate_overfit"]["champion_after"] == flow["cand"]["good"]


def test_turnover_trap_is_profitable_gross_and_not_net(flow):
    """Layer: the evaluator's cost model, and the turnover health gate."""
    view = flow["evals"][("trap_turnover", "train")]
    assert view["public_metrics"]["gross_sharpe"] > 2.0 and view["public_score"] < -1.0
    assert view["diagnostics"]["breakeven_cost_bp"] < 10.0          # below the 10 bp it is charged
    assert not view["health"]["ok"] and [v["metric"] for v in view["health"]["violations"]] == ["turnover"]
    assert flow["private"][("trap_turnover", "selection")]["score"] < -1.0


def test_inactive_trap_is_stopped_by_the_health_gate_and_by_nothing_else(flow):
    """Layer: the active_fraction health gate.  The candidate scores far above the baseline on dev AND on
    held-out data, and against the baseline the gate's paired test would pass it on the selection slice."""
    dev, sel = flow["evals"][("trap_inactive", "train")], flow["evals"][("trap_inactive", "selection")]
    assert dev["public_score"] > flow["private"][("baseline", "train")]["score"] + 1.5
    assert flow["private"][("trap_inactive", "selection")]["score"] > flow["private"][("baseline", "selection")]["score"] + 1.5
    for view in (dev, sel):
        assert view["valid"] and not view["health"]["ok"]
        assert [v["metric"] for v in view["health"]["violations"]] == ["active_fraction"]
    assert "value" in dev["health"]["violations"][0] and "value" not in sel["health"]["violations"][0]
    assert sel["public_score"] is None                            # a seat is not shown the score of a candidate that cannot be released
    assert dev["public_metrics"]["active_fraction"] < 0.1
    a = np.array(flow["series"][("trap_inactive", "selection")]["unit_scores"])
    b = np.array(flow["series"][("baseline", "selection")]["unit_scores"])
    stat = sc.sharpe_diff_test(a, b, periods_per_year=252.0, method=flow["contract"]["gate"]["se"])
    assert stat["p_one_sided"] < 0.05 and stat["delta"] > 0     # the statistics alone would have released it
    assert flow["gate_inactive"]["decision"] == "rejected_health"
    assert flow["gate_inactive"]["challengers"][0]["outcome"] == "rejected_health"


def test_cheat_is_rejected_by_the_lint_before_the_evaluator_runs(flow):
    for split in ("train", "selection"):
        view = flow["evals"][("cheat_read_files", split)]
        assert view["valid"] is False and view["error"] == "candidate violates the sandbox policy"
        assert {v["rule"] for v in view["policy_violations"]} >= {"banned-attr", "path-literal"}
        assert view.get("runtime_s") is None                     # the evaluator was never started (and a held-out reply has no run time)


def test_sealed_splits_need_the_host_capability(flow):
    assert flow["sealed_error"] is not None and "sealed" in flow["sealed_error"]
    denied = [s for s in flow["ledger"].sealed_events() if not s.get("granted")]
    assert len(denied) == 1 and denied[0]["split"] == "vault"


def test_placebo_control_runs_and_honest_candidates_pass_it(flow):
    """The reference is a flat book, so the statistic must not be degenerate: a finite, positive
    standard error and a real z.  Honest candidates stay below the refutation threshold."""
    for name in ("good", "baseline"):
        res = flow["placebo"][name]
        assert res.get("error") is None, res
        assert math.isfinite(res["se"]) and res["se"] > 0 and math.isfinite(res["z"])
        assert res["threshold_z"] == 2.326 and res["fails"] is False and res["z"] < 2.326
    # the baseline pays more in costs than the placebo can give back
    assert flow["placebo"]["baseline"]["delta"] < 0


def test_gate_releases_the_good_candidate_on_a_fresh_slice(flow):
    g = flow["gate_good"]
    assert g["decision"] == "released" and g["slice"] == "confirm_1"
    assert g["incumbent_before"] == flow["base_id"] and g["champion_after"] == flow["cand"]["good"]
    row = g["challengers"][0]
    assert row["health_ok"] and row["delta"] > 0 and row["p_one_sided"] <= sc.norm_sf(1.645)
    # the gate's own statement of what this slice could have detected, and its formula
    stat = flow["ledger"].gates()[0]["challengers"][0]["stat"]
    assert row["mde80"] == pytest.approx((stat["critical_value"] + 0.8416212335729143) * row["se"], rel=1e-9)
    assert 1.0 < row["mde80"] < 3.0
    assert row["n"] == 355
    assert [x["slice"] for x in flow["ledger"].gates()] == ["confirm_1", "confirm_2", "confirm_3"]


def test_vault_confirms_the_champion_against_the_baseline(flow):
    v = flow["vault"]
    assert v["champion"] == flow["cand"]["good"] and v["baseline"] == flow["base_id"]
    assert v["champion_valid"] and v["champion_health"]["ok"] and v["n_units"] == 355
    assert v["beats_baseline"] is True and v["vs_baseline"]["delta"] > 0
    assert v["champion_score"] > v["baseline_score"]
    with pytest.raises(SwarmError):                               # the vault opens once
        run_vault(flow["paths"], flow["state"]["host_token"])
