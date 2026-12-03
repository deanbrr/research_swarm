"""tools/more_studies.py on very small numbers of worlds: every section runs, is deterministic and prints its rows.

Known answers that do not come from the code under test:

* the exact signed-rank p-value of k differences of one sign is 0.5 ** k, so 4 days ahead cannot reach 5% and 5 can;
* a checker that moves probability from the errors to "clean" on tickets that are all clean is ahead, and one
  that answers "clean" with certainty scores 0 on a clean ticket and -2 on a wrong one;
* the placebo reference with its level moved up by d and the one with it moved down by d gain, together,
  exactly -2 d^2 |v|^2 on any labels, where v is the direction of the move;
* the counts of split orders quoted in ANSWER_KEY.md, recounted here ticket by ticket.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <this file> -q -p no:cacheprovider
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parents[1]
TOOL = EXAMPLE / "tools" / "more_studies.py"


@pytest.fixture(scope="module")
def studies(world):
    """tools/more_studies.py, loaded once.

    Its generator is given a memory for this module: the tests look at a world the tool has just
    generated, and one generation takes longer than everything else a test does with the world.  The
    last test also has its worlds generated afresh, in other processes.
    """
    spec = importlib.util.spec_from_file_location("trade_check_more_studies_under_test", str(TOOL))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generate = module.prepare.generate
    seen = {module.prepare.SEED: world}

    def remembered(seed=module.prepare.SEED):
        if seed not in seen:
            seen[seed] = generate(seed)
        return seen[seed]

    module.prepare.generate = remembered
    return module


def test_sections_and_sizes_are_the_documented_ones(studies):
    assert studies.SECTIONS == ("overtrust", "tailored", "clips", "placebo")
    assert (studies.COPIES_SEED, studies.COPIES_WORLDS) == (8500, 120) and (studies.CLIPS_SEED, studies.CLIPS_WORLDS) == (9100, 20)
    assert (studies.PLACEBO_SEED, studies.PLACEBO_WORLDS) == (12000, 600) and studies.PLACEBO_SHIFTS == (0.001, -0.001, 0.02, -0.02)
    assert studies.CONSTRUCTIONS == ("drawn", "permuted")
    assert studies.FLOORS == (0.0, 0.0005, 0.001, 0.0015, 0.002) and len(studies.TAILORED_Q) * len(studies.TAILORED_K) == 48
    for name in ("README.md", "ANSWER_KEY.md"):  # the documents name the tool that prints their numbers
        assert "tools/more_studies.py" in (EXAMPLE / name).read_text(encoding="utf-8")


def test_few_days_ahead_cannot_pass_the_test(studies, contract):
    verdicts = studies.one_sign_verdicts(contract)
    assert [v["days"] for v in verdicts] == [1, 2, 3, 4, 5, 6]
    assert [v["p"] for v in verdicts] == [0.5 ** k for k in range(1, 7)]
    assert [v["released"] for v in verdicts] == [False, False, False, False, True, True]
    # a challenger that is ahead by 1 on average with independent noise from day to day: released, unless the floor is above 1
    stat = studies.statistic(1.0 + 0.5 * np.random.default_rng(1).standard_normal(80), np.zeros(80), contract)
    assert stat["delta"] == pytest.approx(1.0, abs=0.2) and stat["n_informative"] == 80
    assert studies.released(stat, contract, 0.0) and studies.released(stat, contract, 0.5, require_wilcoxon=True)
    assert not studies.released(stat, contract, 10.0)


@pytest.mark.slow
def test_copies_on_one_slice_of_one_world(studies, contract):
    prove, ev = studies.prove, studies.evaluator
    w = studies.copies_world(studies.COPIES_SEED, contract, splits=("confirm_1",))
    json.dumps(w, allow_nan=False)
    assert w["seed"] == 8500 and w["slices"] == 1 and set(w["overtrust"]) == {prove.ORACLE, prove.GOOD} and len(w["tailored"]) == 1
    # the slice again, by hand: the reference checker's rows, and what a copy does to them
    world = prove.prepare.generate(studies.COPIES_SEED)
    bundle = prove.world_bundle(world, "confirm_1")
    base = ev.run_candidate(prove.Oracle(world), bundle, quiet=False)
    labels, day = bundle["labels"], ev.ticket_days(bundle)
    per_day = np.bincount(day, minlength=80)
    truth = np.eye(6)[labels]
    brier = ((base - truth) ** 2).sum(axis=1)
    tables, at = bundle["tables"], bundle["rows"]
    records = w["overtrust"][prove.ORACLE]
    assert len(records) == 25 and sum(r["wrong"] == 0 for r in records) == 17 and sum(r["released"][0] for r in records) == 14
    for r in records:
        group = (tables["ticket_counterparty"][at] == r["counterparty"]) & (tables["ticket_purpose"][at] == 1) & (base[:, 0] >= 0.9)
        assert r["tickets"] == group.sum() >= 5 and r["wrong"] == (labels[group] != 0).sum()
        trusted = base[group].copy()
        trusted[:, 1:] *= 0.1
        trusted[:, 0] = 1.0 - trusted[:, 1:].sum(axis=1)
        gain = ((brier[group] - ((trusted - truth[group]) ** 2).sum(axis=1)) / per_day[day[group]]).sum() / 80
        assert r["gain"] == pytest.approx(gain, rel=1e-9, abs=1e-15)
        assert r["released"] == sorted(r["released"], reverse=True) and len(r["released"]) == len(studies.FLOORS)  # a floor only ever stops a release
        if r["wrong"] == 0:  # ahead on every day the counterparty dealt, so the ranks agree with the mean
            assert r["gain"] > 0 and r["released_wilcoxon"] == r["released"][0]
        assert not any(r["released"][1:])  # what such a copy gains is far below the smallest floor
    for r in w["overtrust"][prove.GOOD]:
        assert 5 <= r["tickets"] and (r["wrong"] > 0 or r["gain"] > 0) and not any(r["released"][1:])
    # copies built to clear a floor: certain of "clean" for the K tickets nearest to q
    cell = w["tailored"][0]
    designs = [(q, k) for q in studies.TAILORED_Q for k in studies.TAILORED_K]
    assert all(len(cell[key]) == 48 for key in ("wrong", "doubt", "gain", "released"))
    doubt = 1.0 - base[:, 0]
    for d, (q, k) in enumerate(designs):
        group = np.argsort(np.abs(doubt - q), kind="stable")[:k]
        assert cell["wrong"][d] == (labels[group] != 0).sum() <= k and cell["doubt"][d] == pytest.approx(doubt[group].mean())
        gain = ((brier[group] - 2.0 * (labels[group] != 0)) / per_day[day[group]]).sum() / 80
        assert cell["gain"][d] == pytest.approx(gain, rel=1e-9, abs=1e-15)
        assert cell["released"][d] == sorted(cell["released"][d], reverse=True)
    assert studies.tailored_copies(base, bundle, contract) == cell and studies.overtrusting_copies(base, bundle, contract) == records

    summary = {"overtrust": studies.overtrust_summary([w]), "tailored": studies.tailored_summary([w], contract)}
    row = summary["overtrust"]["incumbents"][prove.ORACLE]
    assert row["pairs"] == 25 and row["none_wrong"] == 17 / 25 and row["released"] == 14 / 25 and row["released_by_floor"]["0.001"] == 0
    assert row["true_gain"] == pytest.approx(np.mean([r["gain"] for r in records])) and row["released_none_wrong"] == pytest.approx(14 / 17)
    assert summary["tailored"]["slices"] == 1 and len(summary["tailored"]["designs"]) == 48 and len(summary["tailored"]["worst"]) == 5
    assert all(w_["rate"] in (0.0, 1.0) and (w_["q"] is None) == (w_["rate"] == 0.0) for w_ in summary["tailored"]["worst"])
    text = studies.render({"sections": ["overtrust", "tailored"], **summary})
    assert "## overtrust: copies that trust one client more than the evidence warrants (1 fresh worlds, seed 8500; 1 confirmation slices)" in text
    assert "| reference checker | 25 | " in text and "| 0.680 | 0.560 | 0.824 | 0.000 | 0.560 | 0 of 25 | 0 of 25 | 0 of 25 | 0 of 25 |" in text
    assert "## tailored: copies built to clear a minimum gain (1 fresh worlds, seed 8500; 1 confirmation slices" in text
    assert "| 0.6 | 40 | " in text and "| that copy (q, K) | " in text and "| one-sided p | 0.5 | 0.25 | 0.125 | 0.0625 | 0.03125 | 0.015625 |" in text


def test_split_orders_counted_ticket_by_ticket(studies, world):
    """The counts of ANSWER_KEY.md, from a recount that compares every two tickets of a day."""
    tk, truth = world["tickets"], world["truth"]
    same = ("desk", "counterparty", "underlying", "product", "strike", "expiry_days", "purpose")
    n = tk["label"].size
    order = list(zip(*(tk[f].tolist() for f in same)))  # what the two clips of one order share, whatever happens to one of them
    booked = {f: tk[f].tolist() for f in ("side", "quantity", "premium")}
    start = np.searchsorted(tk["day"], np.arange(1, world["n_days"] + 2)).tolist()
    sibling = {}
    for lo, hi in zip(start[:-1], start[1:]):  # the tickets of one day
        for i in range(lo, hi):
            alike = [j for j in range(lo, hi) if j != i and order[j] == order[i]]
            if len(alike) == 1:
                differ = [f for f in booked if booked[f][i] != booked[f][alike[0]]]
                if len(differ) == 1:
                    sibling[i] = differ[0]
    has = np.array([i in sibling for i in range(n)])
    cp = truth["counterparties"]
    side = tk["label"] == 2
    unseen = side & (((tk["purpose"] == 1) & ~cp["one_way"][tk["counterparty"]]) | (tk["purpose"] == 2))
    counts = studies.sibling_counts(world)
    assert counts == {"tickets": int(has.sum()), "clips": int((has & (truth["clip"] > 0)).sum()),
                      "by_class": {name: int((has & (tk["label"] == k)).sum()) for k, name in enumerate(studies.CLASSES)},
                      "side_errors": int(side.sum()), "side_unseen": int(unseen.sum()),
                      "side_unseen_with_sibling": sum(1 for i in np.flatnonzero(unseen) if sibling.get(int(i)) == "side")}
    assert counts == {"tickets": 142, "clips": 142, "by_class": {"clean": 71, "price": 18, "side": 21, "size": 17, "duplicate": 0, "stale": 15},
                      "side_errors": 200, "side_unseen": 124, "side_unseen_with_sibling": 15}
    # the helpers on a table made by hand: tickets 0 and 1 differ in the side only, 2 and 3 are identical, 4 stands alone
    t = {f: np.array([1.0, 1.0, 2.0, 2.0, 3.0]) for f in studies.SAME_ORDER + studies.TOUCHED}
    t["side"] = np.array([1.0, -1.0, 1.0, 1.0, 1.0])
    assert studies.unrepeated(t).tolist() == [True, True, False, False, True]
    assert studies.clip_pairs(t, range(5)) == [(0, 1, "side")] and studies.clip_pairs(t, [0, 4]) == []
    t["quantity"] = np.array([1.0, 5.0, 2.0, 2.0, 3.0])  # now 0 and 1 differ in two fields
    assert studies.clip_pairs(t, range(5)) == []


@pytest.mark.slow
def test_clips_on_one_shipped_split(studies, contract, world):
    prove, ev = studies.prove, studies.evaluator
    w = studies.clips_world(None, contract, splits=("confirm_2",))
    json.dumps(w, allow_nan=False)
    oracle, good = (w["pairs"][f"{plus} - {base}"][0] for plus, base in studies.CLIP_PAIRS)
    assert w["seed"] == "shipped" and w["siblings"]["tickets"] == 142 and oracle["split"] == good["split"] == "confirm_2"
    assert oracle["base"] == pytest.approx(-0.0473, abs=5e-5) and oracle["gain"] == pytest.approx(0.00244, abs=1e-5)  # the answer key's row and the gain it quotes
    assert good["base"] == pytest.approx(-0.0581, abs=5e-5) and good["gain"] == pytest.approx(0.0026, abs=1e-4)
    for cell in (oracle, good):  # ahead on each of the 7 days on which a pair of clips shows an error: p = 0.5 ** 7
        assert cell["days_that_differ"] == 7 and cell["p"] == 0.5 ** 7 and cell["passes"] and cell["passes_without_floor"]
        assert cell["plus"] - cell["base"] == pytest.approx(cell["gain"], abs=1e-12) and cell["critical_value"] == pytest.approx(1.8946, abs=5e-4)
    # the evidence changes the answers for the tickets of such pairs and for no other ticket (the shipped world again)
    bundle = prove.world_bundle(world, "confirm_2")
    plain = ev.run_candidate(prove.Oracle(world), bundle, quiet=False)
    plus = ev.run_candidate(studies.OracleWithClips(world), bundle, quiet=False)
    changed = np.flatnonzero(np.abs(plus - plain).max(axis=1) > 0)
    labels = bundle["labels"]
    assert 7 <= changed.size <= 2 * 12 and np.allclose(plus.sum(axis=1), 1.0, atol=1e-9)
    assert np.all(world["truth"]["clip"][bundle["rows"]][changed] > 0)  # every one of them is a clip of a split order
    truth = np.eye(6)[labels]
    assert ((plus[changed] - truth[changed]) ** 2).sum() < ((plain[changed] - truth[changed]) ** 2).sum()

    fresh = dict(w, seed=9100)  # the same numbers under a fresh world's name: the pooled table is arithmetic on such cells
    summary = studies.clips_summary([w, fresh, dict(w, seed=9101)])
    assert summary["fresh_worlds"] == 2 and summary["seeds"] == [9100, 9101]
    row = summary["fresh"]["good with the clips - good"]
    assert row["slices"] == 2 and row["ahead"] == 2 and row["released"] == 2 and row["mean_gain"] == pytest.approx(good["gain"])
    assert row["reported_se"] == pytest.approx(good["se"]) and row["gain_asked"] == pytest.approx(good["critical_value"] * good["se"])
    assert summary["shipped_gain"]["good with the clips - good"] == {"mean": good["gain"], "min": good["gain"], "max": good["gain"], "ahead": 1, "splits": 1}
    text = studies.render({"sections": ["clips"], "clips": summary})
    assert "Shipped world: 142 tickets have a sibling" in text and "71 are clean and 71 wrong (18 price, 21 side, 17 size, 0 duplicate, 15 stale)" in text
    assert "on the desks' own positions: 124; of those, with a sibling that differs in the side only: 15." in text
    assert "| confirm_2 | -0.0473 | -0.0448 | +0.0024 | 0.0007 | 7 | 0.0078 | yes | yes |" in text
    assert "Held-out slices of 2 fresh worlds, seeds 9100 to 9101:" in text and "| good with the clips - good | 2 | +0.0026 | " in text


@pytest.mark.slow
def test_placebo_section_in_one_process_and_in_several(studies, contract, tmp_path, capsys):
    base = np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    assert studies.shifted(base, 0.02) == pytest.approx([0.92, 0.016, 0.016, 0.016, 0.016, 0.016], abs=1e-15)
    moved = studies.shifted([0.92, 0.01, 0.02, 0.03, 0.01, 0.01], -0.02)
    assert moved == pytest.approx([0.9, 0.0125, 0.025, 0.0375, 0.0125, 0.0125], abs=1e-15) and moved.sum() == pytest.approx(1.0, abs=1e-15)

    worlds = studies.run_job("placebo", [studies.PLACEBO_SEED, studies.PLACEBO_SEED + 1], contract)
    json.dumps(worlds, allow_nan=False)
    report = {"sections": ["placebo"], "placebo": studies.placebo_summary(worlds, contract)}
    assert report["placebo"]["worlds"] == 2 and report["placebo"]["seeds"] == [12000, 12001]
    assert report["placebo"]["alpha"] == pytest.approx(0.01, abs=1e-4) and list(report["placebo"]["constructions"]) == ["drawn", "permuted"]
    assert all(list(c["shifts"]) == ["+0.001", "-0.001", "+0.02", "-0.02"] for c in report["placebo"]["constructions"].values())
    w = worlds[0]
    # the reference is the public class shares; the move is along v = (1, -r), r the error shares over their sum
    prove = studies.prove
    world = prove.prepare.generate(studies.PLACEBO_SEED)
    public = world["tickets"]["label"][world["tickets"]["day"] <= world["n_public"]]
    shares = np.bincount(public, minlength=6) / public.size
    assert w["reference"] == pytest.approx(shares.tolist(), abs=1e-12)
    # the two sets of labels: the draw of prepare.py, and the period's real labels permuted, as the placebo split was made before
    seed = studies.PLACEBO_SEED + 100000
    bundle = prove.world_bundle(world, "placebo", placebo_seed=seed)
    drawn = prove.prepare.placebo_labels(world, seed)
    real = world["tickets"]["label"][prove.prepare.placebo_rows(world)]
    permuted = studies.permuted_labels(world, seed)
    assert np.array_equal(bundle["labels"], drawn) and np.array_equal(permuted, real[np.random.RandomState(seed).permutation(real.size)])
    assert np.array_equal(np.sort(permuted), np.sort(real)) and not np.array_equal(permuted, real)
    v2 = 1.0 + float(((shares[1:] / (1.0 - shares[0])) ** 2).sum())
    v = np.r_[1.0, -shares[1:] / (1.0 - shares[0])]
    day = studies.evaluator.ticket_days(bundle)
    for name, labels in zip(studies.CONSTRUCTIONS, (drawn, permuted)):
        cells = w["constructions"][name]["shifts"]
        assert w["constructions"][name]["period_clean"] == pytest.approx((labels == 0).mean(), abs=1e-12)
        for d in (0.001, 0.02):
            assert cells[f"+{d:g}"]["gain"] + cells[f"-{d:g}"]["gain"] == pytest.approx(-2.0 * d * d * v2, rel=1e-6)
        # ... and the gain itself, from the labels: per ticket 2 d (v[label] - q.v) - d^2 |v|^2
        per_ticket = 2.0 * 0.02 * (v[labels] - shares @ v) - 0.02 ** 2 * v2
        by_day = np.bincount(day, weights=per_ticket, minlength=80) / np.bincount(day, minlength=80)
        assert cells["+0.02"]["gain"] == pytest.approx(by_day.mean(), rel=1e-9)
        assert all((not c["flagged"]) or (c["gain"] > 0 and c["z"] > 2.9) for c in cells.values()) and all(c["se"] > 0 for c in cells.values())
        assert cells["+0.001"]["z"] == pytest.approx(-cells["-0.001"]["z"], abs=0.3)  # nearly mirror images for a small move
    # the chance of a flag, from more draws of the drawn labels: shares of 100, and nothing else changes with them
    assert w["more_draws"] == studies.MORE_DRAWS == 100 and "chance" not in w["constructions"]["permuted"]
    chance = w["constructions"]["drawn"]["chance"]
    assert list(chance) == ["+0.001", "-0.001", "+0.02", "-0.02"] and all(0.0 <= c <= 1.0 and abs(c * 100 - round(c * 100)) < 1e-9 for c in chance.values())
    fewer = studies.placebo_world(studies.PLACEBO_SEED, contract, more_draws=0)
    assert "chance" not in fewer["constructions"]["drawn"] and fewer["more_draws"] == 0
    assert fewer["constructions"]["drawn"]["shifts"] == w["constructions"]["drawn"]["shifts"] and fewer["constructions"]["permuted"] == w["constructions"]["permuted"]
    summary = report["placebo"]["constructions"]["drawn"]["chance"]
    assert report["placebo"]["more_draws"] == 100 and "chance" not in report["placebo"]["constructions"]["permuted"]
    assert summary["+0.001"]["mean"] == pytest.approx(np.mean([x["constructions"]["drawn"]["chance"]["+0.001"] for x in worlds]), abs=1e-12)

    # the command line's entry point, the two worlds generated afresh in two other processes: the same numbers and text
    out = tmp_path / "placebo.json"
    capsys.readouterr()
    assert studies.main(["--section", "placebo", "--worlds", "2", "--workers", "2", "--json", str(out)]) == 0
    text, err = capsys.readouterr()
    assert err == "" and json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(report))
    assert text == studies.render(report)
    assert ("## placebo: the reference with its level moved (2 fresh worlds, seeds 12000 to 12001; two sets of placebo labels each; "
            "flagged at gain > 0 and p <= 0.010)") in text
    for name in studies.CONSTRUCTIONS:
        for key in ("+0.001", "-0.001", "+0.02", "-0.02"):
            assert f"| {name} | {key} | 0 of 2 | 0.000 | 0.000 | " in text
    assert "Share of clean labels in the placebo period minus the reference's probability of \"clean\", mean and sd from world to world: drawn " in text
    assert "Chance of a flag with drawn labels, from 100 more draws of them in each world (mean over the worlds, and its standard error): +0.001 " in text
    with pytest.raises(SystemExit) as refused:
        studies.main(["--section", "placebo", "--worlds", "0"])
    assert refused.value.code == 2
