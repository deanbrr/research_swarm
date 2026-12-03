"""The minimum-gain studies of the coinvest-screen example (``tools/min_gain.py``) on a handful of fresh worlds.

The tool is run at its smallest size: one, two and one world where README.md quotes 300, 600 and 300.
At that size its rates mean nothing.  What is tested is that it runs, prints the tables of the README
section in their form, gives the same report from the command line in two processes as in this
process, builds the copies it says it builds, and decides as the gate of the kit does.

Known answers that do not come from the code under test:

* the expected squared error of a probability p, for an outcome that is 1 with probability t, is
  t (1 - p)^2 + (1 - t) p^2 (written out here).  It is smallest at p = t, so a copy that changes the
  oracle's probabilities is worse on average on every slice, whatever it does on the slice at hand;
* the same expectation by simulation, with outcomes drawn from the oracle's probabilities;
* the forecast halfway between two others gains at least half of what the second gains over the first
  (the squared error is convex);
* a higher minimum gain releases a subset of what a lower one releases;
* four differences of one sign have an exact signed-rank p-value of 1/16, which is above 5%, and five
  have 1/32.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <this file> -q -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import importlib.util  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
TOOL = EXAMPLE / "tools" / "min_gain.py"
FLOORS = [0.0, 0.0005, 0.001, 0.002, 0.003, 0.004]
SEED = 4200  # a fresh world that no study of the tool uses


@pytest.fixture(scope="module")
def tool():
    """``tools/min_gain.py``, imported by path under a name of its own (it loads its own copy of ``tools/prove.py``)."""
    spec = importlib.util.spec_from_file_location("coinvest_screen_min_gain_under_test", str(TOOL))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runs(tool, tmp_path_factory):
    """The smallest run (1, 2 and 1 fresh worlds) twice, at the same time: from the command line in two processes, and in this process."""
    target = tmp_path_factory.mktemp("min_gain") / "report.json"
    command = [sys.executable, "-B", str(TOOL), "--worlds", "1", "--jobs", "2", "--json", str(target)]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    here = tool.build_report(worlds=1)
    out, err = proc.communicate(timeout=600)
    assert proc.returncode == 0, err.decode("utf-8", "replace")
    return {"here": here, "printed": out.decode("ascii").replace("\r\n", "\n"), "written": json.loads(target.read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def small(runs):
    """The report of the smallest run, as computed in this process."""
    return runs["here"]


def tables(text: str) -> list[list[list[str]]]:
    """Every Markdown table of a text as rows of cells: the header first, the rule under it left out."""
    out: list = []
    inside = False
    for line in text.splitlines():
        if not line.startswith("|"):
            inside = False
            continue
        if not inside:
            out.append([])
            inside = True
        if not line.startswith("|---"):
            out[-1].append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return out


@pytest.mark.slow
def test_small_run_prints_the_tables_of_the_readme_section(tool, small):
    assert tool.WORLDS == 300 and tool.FLOORS == tuple(FLOORS) and small["floors"] == FLOORS
    sizes = {study: sum(1 for name, _ in tool.study_tasks(tool.WORLDS) if name == study) for study in tool.STUDIES}
    assert sizes == {"over_trust": 300, "built": 600, "cost": 300}  # the worlds README.md quotes
    assert {study: (small[study]["worlds"], small[study]["slices"], small[study]["seeds"]) for study in tool.STUDIES} == {
        "over_trust": (1, 3, [9100, 9100]), "built": (2, 6, [9500, 9501]), "cost": (1, 3, [12000, 12000])}
    assert small["contract"] == {"se": "cluster", "gate_z": 1.645, "alpha": pytest.approx(0.05, abs=1e-4), "min_effect": 0.002}

    # the three tables have the columns and the rows of the README section
    readme = (EXAMPLE / "README.md").read_text(encoding="utf-8")
    section = readme.split("## The minimum gain")[1].split("\n## ")[0]
    assert "tools/min_gain.py" in section and "of 300 fresh worlds" in section and "of 600 further worlds" in section
    printed, quoted = tables(tool.render(small)), tables(section)
    assert len(printed) == len(quoted) == 3
    for mine, theirs in zip(printed, quoted):
        assert mine[0] == theirs[0]
        assert [row[0] for row in mine] == [row[0] for row in theirs]
        assert all(len(row) == len(mine[0]) for row in mine)
    assert [len(table) - 1 for table in printed] == [2, 2, 3] and [len(table[0]) for table in printed] == [8, 7, 7]
    assert printed[0][1][7] == "0 of 3" and printed[1][0][1:] == ["0", "0.0005", "0.001", "0.002", "0.003", "0.004"]

    # every copy and every floor is in the report; a higher floor releases no more than a lower one
    study = small["over_trust"]
    assert list(study["copies"]) == [tool.ORACLE, tool.GOOD] and study["min_group"] == 3
    rows = [row for table in study["copies"].values() for row in table]
    assert [(row["cut"], row["factor"]) for row in rows] == 2 * [(0.08, 0.1), (0.08, 0.5), (0.12, 0.1), (0.12, 0.5), (0.16, 0.1), (0.16, 0.5)]
    for row in rows:
        assert row["slices"] + row["left_out"] == 3
        if row["slices"]:
            assert row["released_count"] == [round(share * row["slices"]) for share in row["released"]]
            assert 0 <= row["no_loss_share"] <= 1 and row["median_group"] >= 3 and row["released_wilcoxon"] <= row["released"][0]
    built = small["built"]
    assert len(built["copies"]) == 63 and [(c["q"], c["k"]) for c in built["copies"]] == [tuple(d) for d in tool.BUILT_DESIGNS]
    assert {c["q"] for c in built["copies"]} == {0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6}
    assert {c["k"] for c in built["copies"]} == {5, 6, 8, 10, 12, 16, 24}
    for m, floor in zip(built["most_successful"], FLOORS):
        assert m["floor"] == floor and m["released"] == max(c["released"][FLOORS.index(floor)] for c in built["copies"])
        assert (m["q"] is None) == (m["released"] == 0)
    assert built["most_successful"][0]["released"] > 0  # on six slices some copy of five or six deals is lucky
    cost = small["cost"]["pairs"]
    assert list(cost) == ["good vs incumbent", "oracle vs good", "halfway vs good"]
    series = [row["released"] for row in rows if row["slices"]] + [c["released"] for c in built["copies"]] + [p["released"] for p in cost.values()]
    for released in series:
        assert len(released) == 6 and all(0 <= b <= a <= 1 for a, b in zip(released, released[1:]))

    # every copy of the oracle is worse in expectation; on a few slices the gain that was realised can have either sign
    assert all(c["expected_gain"] < 0 for c in built["copies"])
    assert all(row["expected_gain"] < 0 for row in study["copies"][tool.ORACLE] if row["slices"])
    assert built["copies"][-1]["true_gain"] < -0.005  # 24 deals at 0.6 called safe: some of them lose on every slice
    worst = min(built["copies"], key=lambda c: c["expected_gain"])
    assert (worst["q"], worst["k"]) == (0.6, 24) and worst["no_loss_share"] == 0.0 and worst["released"] == [0.0] * 6

    # the challengers that are really better: the planted first step is large, what is left after it is small
    assert cost["good vs incumbent"]["mean_gain"] > 0.01 and cost["good vs incumbent"]["released"][0] >= 2 / 3
    assert 0 < cost["oracle vs good"]["mean_gain"] < cost["good vs incumbent"]["mean_gain"]
    assert cost["halfway vs good"]["mean_gain"] >= cost["oracle vs good"]["mean_gain"] / 2
    assert cost["halfway vs good"]["mean_se"] < cost["oracle vs good"]["mean_se"] < cost["good vs incumbent"]["mean_se"]


@pytest.mark.slow
def test_command_line_in_two_processes_gives_the_same_report(tool, runs, capsys):
    printed, here = runs["printed"], runs["here"]
    assert "## This run" in printed and printed.split("## This run")[0] == tool.render(here).split("## This run")[0]
    written = dict(runs["written"])
    first = json.loads(json.dumps(tool._jsonable(here)))
    assert written.pop("run")["jobs"] == 2 and first.pop("run")["jobs"] == 1
    assert written == first  # a world depends on its seed alone, and the rows come back in the order of the seeds
    assert tool.main(["--worker"]) == 2
    for bad in ("0", "401"):
        with pytest.raises(SystemExit):
            tool.main(["--worlds", bad])
    capsys.readouterr()


def test_a_copy_built_to_be_worse_on_average_has_a_negative_true_gain(tool):
    """The gain in expectation, which the mean over many slices (the true gain of the tables) estimates; on a few slices that mean is noise."""

    def expected_squared_error(p, t):
        return t * (1.0 - p) ** 2 + (1.0 - t) * p**2

    ((_, bundle, oracle),) = tool.fresh_slices(SEED, ("confirm_2",))
    n = oracle.size
    assert n == bundle["actual"].size > 400 and 0 < oracle.min() < 0.08 and oracle.max() > 0.6
    rng = np.random.default_rng(5)
    outcomes = rng.random((5000, n)) < oracle  # 5,000 slices of these deals, each deal losing with the oracle's probability
    copies = [(tool.over_trusting_copy(oracle, cut, factor), ("below", cut, factor)) for cut, factor in tool.OVER_TRUST_DESIGNS]
    copies += [(tool.built_copy(oracle, q, k), ("nearest", q, k)) for q, k in tool.BUILT_DESIGNS]
    for (copy, group), (kind, level, size) in copies:
        rest = np.setdiff1d(np.arange(n), group)
        assert np.array_equal(copy[rest], oracle[rest]) and group.size >= 3
        if kind == "below":  # every deal below the cut, and no other, gets the factor
            assert np.array_equal(group, np.flatnonzero(oracle < level)) and copy[group] == pytest.approx(size * oracle[group], rel=1e-12)
        else:  # exactly K deals are set to zero, and no deal left alone is nearer to q than one of them
            assert group.size == size and np.all(copy[group] == 0.0)
            assert np.abs(oracle[group] - level).max() <= np.abs(oracle[rest] - level).min()
        gain = tool.expected_gain(copy, oracle, oracle)
        assert gain == pytest.approx(float(np.mean(expected_squared_error(oracle, oracle) - expected_squared_error(copy, oracle))), rel=1e-9)
        assert gain == pytest.approx(-float(np.sum((copy[group] - oracle[group]) ** 2)) / n, rel=1e-9) and gain < 0
        y = outcomes[:, group].astype(float)
        simulated = ((oracle[group] - y) ** 2 - (copy[group] - y) ** 2).sum(axis=1) / n
        assert abs(simulated.mean() - gain) < 4 * simulated.std(ddof=1) / np.sqrt(simulated.size), (kind, level, size)
    # the other way round: over an incumbent that is the oracle moved a tenth of the way to one half, the oracle gains the squared distance
    distance = 0.01 * float(np.mean((0.5 - oracle) ** 2))
    assert distance > 0 and tool.expected_gain(oracle, oracle + 0.1 * (0.5 - oracle), oracle) == pytest.approx(distance, rel=1e-9)


def test_decisions_are_those_of_the_gate_at_every_floor(tool, prove, contract):
    ((_, bundle, oracle),) = tool.fresh_slices(SEED, ("confirm_1",))
    base = tool.prove.score_rows(bundle, oracle)
    loss = np.asarray(bundle["actual"], dtype=float)
    year = np.asarray(bundle["table"]["year"][bundle["scored"]])

    def gate_with(**settings):
        return dict(contract, gate=dict(contract["gate"], **settings))

    def check(copy) -> dict:
        """``decide`` against ``prove.paired`` (the kit's statistic and rule, one call per floor) for one copy of the oracle."""
        challenger = tool.prove.score_rows(bundle, copy)
        mine = tool.decide(challenger, base, contract)
        for floor, released in zip(FLOORS, mine["released"]):
            theirs = prove.paired(challenger, base, gate_with(min_effect=floor))
            assert released == theirs["passes"] and mine["gain"] == theirs["delta"] and mine["se"] == theirs["se"]
        assert mine["released_wilcoxon"] == prove.paired(challenger, base, gate_with(min_effect=0.0, require_wilcoxon=True))["passes"]
        assert mine["gain"] == pytest.approx(float(np.mean(-(copy - loss) ** 2 + (oracle - loss) ** 2)), rel=1e-9, abs=1e-12)
        assert all(not later or earlier for earlier, later in zip(mine["released"], mine["released"][1:]))
        return mine

    decisions = [check(tool.built_copy(oracle, q, k)[0]) for q, k in tool.BUILT_DESIGNS if k <= 6]
    decisions += [check(tool.over_trusting_copy(oracle, cut, factor)[0]) for cut, factor in tool.OVER_TRUST_DESIGNS]
    assert {d["released"][0] for d in decisions} == {True, False}  # both decisions occur on this slice
    assert any(d["released"] == [True, True, True, False, False, False] for d in decisions)  # and a copy that only the contract's floor stops

    # the riskiest deal that did not lose, in each of five decision years: a copy that calls them certain is ahead on all five
    picked = []
    for y in np.unique(year)[:5]:
        rows = np.flatnonzero((year == y) & (loss == 0.0))
        picked.append(int(rows[np.argmax(oracle[rows])]))
    five = oracle.copy()
    five[picked] = 0.0
    lucky = check(five)
    gain = float(np.sum(oracle[picked] ** 2)) / oracle.size
    assert lucky["gain"] == pytest.approx(gain, rel=1e-9) and gain > 0.002
    assert lucky["released"] == [gain > floor for floor in FLOORS] and lucky["released"][:4] == [True] * 4  # 1/32 is below 5%: only a floor can stop it
    four = oracle.copy()
    four[picked[:4]] = 0.0
    assert check(four)["released"] == [False] * 6  # ahead on four deals and behind on none: 1/16 is not below 5%
    # a challenger outside the health gates is not released, whatever the test says
    sick = dict(tool.prove.score_rows(bundle, five))
    sick["metrics"] = dict(sick["metrics"], coverage=0.9)
    assert tool.decide(sick, base, contract)["released"] == [False] * 6
