"""Tests for the equal-budget ladder, the certificate, the report and the statistics calculator.

These build on the fixture problem of conftest.py (y = 2x + e; candidates predict beta * x).
Expected values come from brute-force enumeration or from the construction of the fixture, never
from the code under test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from swarmlab import ladder as L  # noqa: E402
from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.certify import certify  # noqa: E402
from swarmlab.gate import run_gate_auto  # noqa: E402
from swarmlab.ledger import Ledger  # noqa: E402
from swarmlab.paths import RunPaths  # noqa: E402
from swarmlab.report import build_report  # noqa: E402
from swarmlab.run import read_token  # noqa: E402
from swarmlab.util import SwarmError  # noqa: E402
from swarmlab.verify import verify_round  # noqa: E402


# --------------------------------------------------------------------- ladder mathematics


@pytest.mark.parametrize("K,n", [(5, 1), (5, 2), (7, 3), (8, 8), (6, 4)])
def test_best_of_n_weights_match_enumeration(K, n):
    vals = np.array([3.0, 9.0, 1.0, 7.0, 5.0, 8.0, 2.0, 6.0][:K])
    w = L.best_of_n_weights(K, n)
    assert math.isclose(w.sum(), 1.0, abs_tol=1e-12)
    brute = np.mean([max(vals[list(c)]) for c in itertools.combinations(range(K), n)])
    assert math.isclose(float(w @ np.sort(vals)[::-1]), float(brute), rel_tol=1e-12)


def test_reference_curves_match_enumeration():
    vals = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 8.0, 2.0])
    sel = np.array([0.5, 0.2, 0.9, 0.1, 0.3, 0.8, 0.7])  # a noisy proxy that ranks the agents differently
    ref = L.references(vals, sel)
    K = len(vals)
    for n in range(1, K + 1):
        subsets = list(itertools.combinations(range(K), n))
        oracle = np.mean([max(vals[list(c)]) for c in subsets])
        selected = np.mean([vals[max(c, key=lambda k: sel[k])] for c in subsets])
        assert math.isclose(ref["oracle"][n - 1], oracle, rel_tol=1e-12)
        assert math.isclose(ref["selected"][n - 1], selected, rel_tol=1e-12)
        assert math.isclose(ref["single"][n - 1], vals.mean(), rel_tol=1e-12)
    # more agents can only help an oracle, and an oracle is never worse than a selector
    assert all(a <= b + 1e-12 for a, b in zip(ref["oracle"], ref["oracle"][1:]))
    assert all(s <= o + 1e-12 for s, o in zip(ref["selected"], ref["oracle"]))


def test_grade_levels_on_constructed_data():
    rng = np.random.default_rng(3)
    T, K = 300, 6
    skill = np.array([0.00, 0.02, 0.05, -0.03, 0.01, 0.04])
    pool = skill[:, None] + rng.normal(0, 1.0, size=(K, T))
    metric = lambda x: float(np.mean(x))  # noqa: E731
    strong = 0.6 + rng.normal(0, 1.0, size=T)
    g = L.grade(strong, pool, skill, metric, n_budget=K, B=400, seed=1)
    assert g["level"] == 3 and all(r["confirmed"] for r in g["rungs"])
    weak = pool[3].copy()  # the worst agent itself
    g0 = L.grade(weak, pool, skill, metric, n_budget=K, B=400, seed=1)
    assert g0["level"] == 0
    # a budget above the pool size is graded at the pool size and flagged
    g_cap = L.grade(strong, pool, skill, metric, n_budget=20, B=200, seed=1)
    assert g_cap["capped_at_pool_size"] and g_cap["graded_at_n"] == K


@pytest.mark.slow
def test_grade_does_not_reward_an_ordinary_agent():
    """A 'champion' drawn from the same population as the pool should rarely climb the ladder."""
    rng = np.random.default_rng(11)
    T, K, reps = 200, 6, 150
    climbed = 0
    for r in range(reps):
        skill = rng.normal(0.0, 0.02, size=K + 1)
        X = skill[:, None] + rng.normal(0, 1.0, size=(K + 1, T))
        sel = skill[1:] + rng.normal(0, 0.06, size=K)
        climbed += L.grade(X[0], X[1:], sel, lambda x: float(x.mean()), n_budget=K, B=200, seed=r)["level"] >= 1
    assert climbed / reps <= 0.10  # nominal 0.025 per rung; generous allowance for 150 runs


def test_grade_exact_counts_matching_subsets():
    pool = [100, 101, 99, 104, 98, 97, 103, 102]
    g = L.grade_exact(105.0, pool, 4)
    assert g["level"] == 3 and g["probability_best_of_n_matches"] == 0.0
    # champion equal to the pool's best: any 4-subset containing that agent matches it
    g2 = L.grade_exact(104.0, pool, 4)
    expected = sum(1 for c in itertools.combinations(pool, 4) if max(c) >= 104) / math.comb(8, 4)
    assert math.isclose(g2["probability_best_of_n_matches"], expected, rel_tol=1e-12)
    assert g2["level"] < 3
    assert L.grade_exact(90.0, pool, 4)["level"] == 0


# ---------------------------------------------------------------------- end-to-end helpers


def _release(lab, candidate="good", round_no=1):
    res = lab.post_result(candidate, split="selection", seat="A.1", round_no=round_no)
    verify_round(lab.paths, lab.token, round_no)
    gate = run_gate_auto(lab.paths, round_no, lab.token)
    return res, gate


def _verdict(lab, target, author, lens, verdict="verified"):
    return lab.post({
        "kind": "verdict", "author": author, "round": 1, "target": target, "verdict": verdict, "lens": lens,
        "subtask": f"Does {target} hold up under the {lens} lens?",
        "result": f"Checked {target} within the {lens} lens; the claim is {verdict} on the stated grounds with the evidence cited.",
        "rationale": f"Review of {target}.", "refs": [target],
    })


# ----------------------------------------------------------------------------- certificate


def test_certify_without_a_release_leaves_the_vault_sealed(lab):
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "no_improvement" and out["vault_opened"] is False
    assert Ledger(lab.paths).vault_opens() == []


def test_certify_supported_then_certified(new_lab, kit):
    lab = new_lab()
    res, gate = _release(lab)
    assert gate["decision"] == "released"
    # the vault opens once, so a champion nobody replicated or reviewed does not get it by default
    with pytest.raises(SwarmError, match="has not been through certification review"):
        certify(lab.paths, lab.token)
    assert Ledger(lab.paths).vault_opens() == []
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "supported", out
    assert out["beats_baseline"] is True and out["paired_z"] > 1.645
    assert any("replication" in r for r in out["reasons"])
    # the vault was opened exactly once and a second certify reuses that look
    again = certify(lab.paths, lab.token)
    assert len(Ledger(lab.paths).vault_opens()) == 1
    assert math.isclose(again["paired_gain"], out["paired_gain"], rel_tol=1e-12)

    lab2 = new_lab()
    res2, _ = _release(lab2)
    _verdict(lab2, res2.msg_id, "skeptic.leakage", "leakage")
    # a replication counts only when the host can recompute it: the replicator's own evaluation of a rebuilt candidate
    rebuilt = lab2.cand("rebuilt", kit.linear_candidate(2.0) + "\n# rebuilt from the method card\n")
    eid = lab2.eval(rebuilt, "train", seat="replicator", stage="replicate")["id"]
    lab2.post({"kind": "verdict", "author": "replicator", "round": 1, "target": res2.msg_id, "verdict": "verified", "lens": "replication",
               "subtask": f"Does a rebuild from the method card reproduce {res2.msg_id}?",
               "result": f"Rebuilt and scored as {eid}; the per-unit dev scores track the champion's.",
               "rationale": f"Rebuild of {res2.msg_id}, scored as {eid}.", "refs": [res2.msg_id, eid], "evidence": {"eval_id": eid}})
    out2 = certify(lab2.paths, lab2.token)
    assert out2["tier"] == "certified", out2
    cert = json.loads((lab2.paths.reports / "certificate.json").read_text(encoding="utf-8"))
    assert cert["unchecked"] and cert["lineage"]["releases"] == 1
    assert cert["search"]["selection_trials"] >= 2


def test_certify_is_supported_at_best_when_the_placebo_control_cannot_run(tmp_path, kit):
    """A placebo control that could not run has not cleared the champion.  It used to be a warning only, and a
    champion whose other checks were all in order was certified."""
    from swarmlab.run import init_run

    problem = kit.make_problem(tmp_path / "problem", placebo=True, overrides={"placebo": {"reference": "placebo_ref.py"}})
    (problem / "placebo_ref.py").write_text("def predict(rows):\n    raise ValueError('the reference cannot score this')\n",
                                            encoding="utf-8")

    class _Lab(kit.Lab):
        def __init__(self):  # the problem above, with its extra file, in place of a fresh one
            self.root, self.options, self.problem = tmp_path, {}, problem
            self.workdir = tmp_path / "work"
            self.workdir.mkdir()
            kit.reset_contract_defaults()
            self.state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root))
            self.token = self.state["host_token"]
            self.paths = RunPaths(tmp_path / "run")
            self.baseline_id = self.state["baseline"]["cand_id"]

    lab = _Lab()
    res, gate = _release(lab)
    assert gate["decision"] == "released"
    _verdict(lab, res.msg_id, "skeptic.leakage", "leakage")
    rebuilt = lab.cand("rebuilt", kit.linear_candidate(2.0) + "\n# rebuilt from the method card\n")
    eid = lab.eval(rebuilt, "train", seat="replicator", stage="replicate")["id"]
    lab.post({"kind": "verdict", "author": "replicator", "round": 1, "target": res.msg_id, "verdict": "verified", "lens": "replication",
              "subtask": f"Does a rebuild from the method card reproduce {res.msg_id}?",
              "result": f"Rebuilt and scored as {eid}; the per-unit dev scores track the champion's.",
              "rationale": f"Rebuild of {res.msg_id}, scored as {eid}.", "refs": [res.msg_id, eid], "evidence": {"eval_id": eid}})
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "supported", out
    assert any("placebo control on placebo could not be run" in r for r in out["reasons"])


def test_certify_reports_the_independent_paired_gain(new_lab, kit):
    lab = new_lab()
    _release(lab)
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    expected = kit.paired_iid(lab.units("vault", 2.0), lab.units("vault", 0.0))
    assert math.isclose(out["paired_gain"], expected["delta"], rel_tol=1e-9)
    assert math.isclose(out["paired_se"], expected["se"], rel_tol=1e-9)


def test_certify_refutes_a_tampered_champion(new_lab):
    lab = new_lab()
    res, _ = _release(lab)
    snapshot = next((lab.paths.candidates / res.cand_id).iterdir())
    snapshot.write_text(snapshot.read_text(encoding="utf-8") + "\n# edited after scoring\n", encoding="utf-8")
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "refuted"
    assert Ledger(lab.paths).vault_opens() == []  # a refuted champion does not get to spend the vault


def test_certify_unconfirmed_when_the_vault_disagrees(new_lab, kit):
    """A champion that passed a gate by luck and is no better than the baseline out of sample ends 'unconfirmed'."""
    # Data seed 11: the null candidate (predicts 4x, the baseline's expected loss) happens to beat the baseline on the
    # selection split and on confirm_1 (z 2.79), and not on the vault (z -0.52).  A false release, as 1 gate in 20 is.
    lab = new_lab(seed=11)
    assert kit.paired_iid(lab.units("confirm_1", 4.0), lab.units("confirm_1", 0.0))["z"] > 2.0
    res, gate = _release(lab, "null")
    assert gate["decision"] == "released" and gate["champion_after"] == res.cand_id
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "unconfirmed" and out["beats_baseline"] is False


def test_a_champion_no_gate_released_is_not_certified(new_lab):
    """Editing the champion pointer does not make a candidate the champion."""
    lab = new_lab()
    res = lab.post_result("good", split="selection", seat="A.1")
    verify_round(lab.paths, lab.token, 1)
    # the public pointer is a copy for agents: rewriting it changes nothing
    public = json.loads(lab.paths.champion.read_text(encoding="utf-8"))
    lab.paths.champion.write_text(json.dumps(dict(public, cand_id=res.cand_id)), encoding="utf-8")
    assert Ledger(lab.paths).champion()["cand_id"] == lab.baseline_id
    assert certify(lab.paths, lab.token)["tier"] == "no_improvement"
    # forcing the host's own pointer without a gate is caught when the lineage is re-derived
    Ledger(lab.paths).set_champion(res.cand_id, 1, None, note="forced for the test")
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "refuted" and any("gate records" in r for r in out["reasons"])
    assert Ledger(lab.paths).vault_opens() == []


def test_certify_needs_the_capability(lab):
    with pytest.raises(SwarmError):
        certify(lab.paths, "not-the-token")


# -------------------------------------------------------------------------------- ladder


def _independent_arm(lab, root, betas):
    made = L.init_many(str(lab.problem / "contract.json"), str(root), len(betas))
    for i, (run, beta) in enumerate(zip(made["runs"], betas), start=1):
        paths = RunPaths(run)
        from swarmlab.blackboard import Blackboard
        from swarmlab.evaluator import run_eval

        cand = lab.workdir / f"ind_{i}.py"
        cand.write_text(f"def predict(rows):\n    return [{beta!r} * r['x'] for r in rows]\n", encoding="utf-8")
        view = run_eval(paths, str(cand), "selection", f"I.{i}", round_no=1, stage="ind")
        Blackboard(paths).post({
            "kind": "result", "author": f"I.{i}", "round": 1,
            "subtask": f"Independent finalist {i}: a linear predictor with slope {beta} on the selection split",
            "result": f"Slope {beta} scored on the selection split as {view['id']}.",
            "rationale": f"Scored as {view['id']}.", "refs": [view["id"]], "evidence": {"eval_id": view["id"]},
        }, ledger_lookup=Ledger(paths).get)
    return made


def test_ladder_requires_certification_first(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    _independent_arm(lab, tmp_path / "arm", [1.0, 1.5])
    with pytest.raises(SwarmError, match="certify"):
        L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token)


def test_ladder_end_to_end(new_lab, tmp_path, kit):
    lab = new_lab()
    _release(lab)                     # the swarm's champion predicts 2x: the planted truth
    certify(lab.paths, lab.token, allow_unreviewed=True)
    made = _independent_arm(lab, tmp_path / "arm", [0.5, 1.0, 1.2])   # all clearly worse than the truth
    assert len(made["runs"]) == 3
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=400)
    assert out["independent_agents"] == 3 and out["independent_agents_without_a_finalist"] == 0
    assert out["independent_blackboard_reads"] == 0
    assert out["level"] == 3, out["rungs"]
    # pool scores are the independent arithmetic of each slope on the vault
    for beta, got in zip([0.5, 1.0, 1.2], out["pool_scores"]):
        assert math.isclose(got, float(np.mean(lab.units("vault", beta))), rel_tol=1e-9)
    assert math.isclose(out["champion_score"], float(np.mean(lab.units("vault", 2.0))), rel_tol=1e-9)
    assert "ASSUMED" in out["budget"]["basis"]
    assert (lab.paths.reports / "ladder.json").exists()
    # with measured costs the budget is the swarm's cost in independent-agent equivalents
    out2 = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, swarm_cost=6000, independent_cost=3000, B=200)
    assert math.isclose(out2["budget"]["n_budget"], 6.0) and out2["capped_at_pool_size"] is True


def test_ladder_level_one_when_an_independent_agent_is_as_good(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    certify(lab.paths, lab.token, allow_unreviewed=True)
    _independent_arm(lab, tmp_path / "arm", [0.2, 2.0, 0.4])          # one independent agent found the truth too
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=400)
    assert out["level"] <= 1 and not out["rungs"][2]["confirmed"]


def test_ladder_counts_an_idle_agent_as_the_baseline(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    certify(lab.paths, lab.token, allow_unreviewed=True)
    made = L.init_many(str(lab.problem / "contract.json"), str(tmp_path / "arm"), 2)   # two agents that did nothing
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=200)
    assert out["independent_agents"] == 2 and out["independent_agents_without_a_finalist"] == 2
    assert all(row["fell_back_to_baseline"] for row in out["pool"])
    assert len(made["created"]) == 2


# -------------------------------------------------------------------------------- report


def test_report_is_built_from_the_records(new_lab):
    lab = new_lab()
    res, gate = _release(lab)
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    text = build_report(lab.paths)
    assert "## Verdict" in text and out["tier"].upper() in text.upper()
    assert res.cand_id in text and "What was not checked" in text
    assert "Was the swarm worth it?" in text and "Not measured" in text     # no ladder was run
    assert f"{out['paired_gain']:.4g}" in text


def test_report_before_certification_says_so(lab):
    assert "No certificate has been produced" in build_report(lab.paths)


# ------------------------------------------------------------------- calculator and selftest


def test_stats_cli(cli, tmp_path):
    listing = cli("stats", "list")
    assert listing.code == 0 and "wilcoxon_signed_rank" in listing.json["functions"]
    payload = tmp_path / "d.json"
    payload.write_text(json.dumps({"differences": [1.2, -0.4, 0.9, 1.5, 0.3, -0.2, 0.8, 1.1, 0.6, 0.7]}), encoding="utf-8")
    res = cli("stats", "wilcoxon_signed_rank", "--file", str(payload))
    assert res.code == 0 and res.json["result"]["w_plus"] == 51.0
    assert math.isclose(res.json["result"]["p_one_sided"], 7 / 1024)
    series = tmp_path / "series.json"
    series.write_text(json.dumps([0.1, -0.2, 0.3, 0.05, 0.0, 0.2, -0.1, 0.15, 0.3, -0.05]), encoding="utf-8")
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"x": {"@file": str(series)}, "method": "iid"}), encoding="utf-8")
    res2 = cli("stats", "mean_se", "--file", str(ref))
    assert res2.code == 0 and math.isclose(res2.json["result"][0], 0.075, rel_tol=1e-9)
    assert cli("stats", "no_such_function", "--json", "{}").code == 2
    bad = cli("stats", "units_needed", "--json", json.dumps({"sd_diff": 1.0, "delta": 0.1, "nonsense": 3}))
    assert bad.code == 2 and "does not take" in bad.json["error"]
    doc = cli("stats", "help", "--json", json.dumps({"name": "median_unbiased_gain"}))
    assert doc.code == 0 and "threshold" in doc.json["signature"]


def test_selftest_passes(cli):
    res = cli("selftest")
    assert res.code == 0 and res.json["ok"] is True and res.json["failed"] == 0, res.json


def test_ewc_is_the_default_and_documented():
    from swarmlab.contract import DEFAULTS

    assert DEFAULTS["gate"]["se"] == "ewc"
    x = np.random.default_rng(5).normal(size=300)
    lrv, nu = sc.ewc_lrv(x)
    assert nu == sc.ewc_dof(300) == int(math.floor(0.4 * 300 ** (2 / 3)))
    assert 0.5 < lrv < 2.0  # white noise with unit variance


@pytest.mark.slow
def test_ewc_gate_holds_its_level_under_autocorrelation():
    """The reason the default changed: under AR(1) differences the iid test releases far too often."""
    rng = np.random.default_rng(2026)
    n, phi, reps = 250, 0.5, 1500
    alpha = sc.norm_sf(1.645)
    e = rng.normal(size=(reps, n + 50))
    d = np.zeros_like(e)
    for t in range(1, e.shape[1]):
        d[:, t] = phi * d[:, t - 1] + e[:, t]
    d = d[:, 50:]
    rate = {m: float(np.mean([sc.paired_mean_test(d[i], np.zeros(n), method=m)["p_one_sided"] <= alpha for i in range(reps)]))
            for m in ("iid", "ewc")}
    assert rate["iid"] > 0.12            # about 0.17: three times the nominal level
    assert rate["ewc"] < 0.08            # about 0.055
