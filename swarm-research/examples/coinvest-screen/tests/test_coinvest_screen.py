"""Tests of the coinvest-screen example: data generator, frozen evaluator, shipped test candidates.

Everything here runs in one process (candidates are scored with ``evaluate(..., isolate=False)`` or
through the session's ``scored`` fixture), which keeps the file fast.  The worker process, the command
line and the studies are exercised in ``test_coinvest_screen_kit.py``, the kit in
``test_coinvest_screen_e2e.py``.

Where an expected value is a number, it does not come from the code under test:

* the planted log-odds: the answer key's formula written out again here from its odds ratios;
* the Brier score: -(p - y)^2 by hand, and r (1 - p)^2 + (1 - r) p^2 for a constant p against a loss
  rate r;
* the area under the ROC curve: a count over all pairs; the calibration line: data generated with a
  known intercept and slope;
* the oracle: a Monte Carlo average over the year shock, written out here;
* the incumbent's dev score: recomputed from ``train.npz`` with plain loops;
* the placebo outcomes: the generator's recipe written out again here with plain loops over the deals;
* planted effects: a maximum-likelihood fit with scipy's optimiser, compared with the planted values.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <this file> -q -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import types  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
TESTING = EXAMPLE / "candidates_for_testing"
HELD_OUT = ["selection", "confirm_1", "confirm_2", "confirm_3", "vault"]
REAL = ["train"] + HELD_OUT
YEARS = {"train": (5, 14), "selection": (20, 31), "confirm_1": (32, 43), "confirm_2": (44, 55), "confirm_3": (56, 67),
         "vault": (68, 79), "placebo": (20, 31)}
DEALS = {"train": 374, "selection": 480, "confirm_1": 489, "confirm_2": 464, "confirm_3": 487, "vault": 490, "placebo": 480}
T11_95, T11_99 = 1.7959, 2.7181  # one-sided 5% and 1% points of Student-t with 11 degrees of freedom (tables)
CONSTANT = "import numpy as np\ndef predict(history, current):\n    return np.full(current['deal_id'].shape[0], 0.3)\n"


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


def in_process(ev, path, split: str, public=PUBLIC, sealed=SEALED) -> dict:
    """Score a candidate file without starting the worker process."""
    return ev.evaluate(path, split, public, sealed, isolate=False)


def logistic(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def planted_columns(table: dict) -> np.ndarray:
    """The nine planted signals, one column each, in the units of the answer key (written out here, not imported)."""
    response, quartile = table["response_days"], table["sponsor_prior_quartile"]
    asked, rated = ~np.isnan(response), ~np.isnan(quartile)
    cyclical = np.isin(table["sector"], (1, 4, 6))
    return np.column_stack([
        np.where(asked, np.log2(np.where(asked, response, 6.0) / 6.0), 0.0),
        (~asked).astype(float),
        np.where(rated, np.where(rated, quartile, 2.5) - 2.5, 0.0),
        (~rated).astype(float),
        np.clip(table["deal_to_fund_ratio"] - 0.10, 0.0, 0.10) / 0.05,
        np.where(cyclical, table["leverage"] - 5.0, 0.0),
        np.where(cyclical, 0.0, table["leverage"] - 5.0),
        np.log(table["entry_multiple"] / table["sector_median_multiple"]) / math.log(1.25),
        np.log2(table["syndicate_breadth"] / 3.0),
        np.log2(table["gp_commitment"] / 2.0),
    ])


# log odds ratios of the answer key, in the order of ``planted_columns``
PLANTED = np.array([math.log(1.5), math.log(0.65), math.log(2.2) / 3.0, math.log(1.35), math.log(1.6), math.log(1.5), 0.03,
                    math.log(1.4), math.log(1.35), math.log(0.76)])


# ============================================================================ layout and data


def test_layout_is_the_documented_one(prepare):
    lay = prepare.layout()
    assert (lay["n_years"], lay["n_public_years"], lay["outcome_lag"], lay["last_public_period"], lay["dev_first_year"]) == (80, 20, 20, 79, 5)
    assert {name: (spec["first_year"], spec["last_year"]) for name, spec in lay["splits"].items()} == YEARS
    assert [lay["splits"][n]["role"] for n in REAL + ["placebo"]] == ["dev", "selection", "confirm", "confirm", "confirm", "vault", "placebo"]
    previous_last = lay["n_public_years"] - 1
    for name in HELD_OUT:  # twelve decision years each, in time order, one after the other
        spec = lay["splits"][name]
        assert spec["first_year"] == previous_last + 1 and spec["last_year"] - spec["first_year"] + 1 == 12
        previous_last = spec["last_year"]
    assert previous_last == lay["n_years"] - 1
    # the dev split ends with the last year whose every outcome was public at the end of year 19
    last_dev = lay["splits"]["train"]["last_year"]
    assert 4 * last_dev + 3 + lay["outcome_lag"] <= lay["last_public_period"] < 4 * (last_dev + 1) + lay["outcome_lag"]
    assert last_dev - lay["splits"]["train"]["first_year"] + 1 >= 8  # at least the eight clusters the gate's test needs
    assert lay["splits"]["placebo"]["outcomes"] == "placebo.npz"


def test_committed_data_is_exactly_what_the_generator_writes(prepare):
    assert prepare.check(PROBLEM / "data") == []
    manifest = json.loads((PROBLEM / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest["files"]) == ["public/RESEARCH_NOTES.md", "public/train.npz", "sealed/future.npz", "sealed/placebo.npz",
                                         "sealed/splits.json"]
    for rel, entry in manifest["files"].items():
        blob = (PROBLEM / "data" / rel).read_bytes()
        assert len(blob) == entry["bytes"]
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
    assert sum(e["bytes"] for e in manifest["files"].values()) < 1_000_000
    assert {name: spec["n_deals"] for name, spec in manifest["splits"].items()} == DEALS
    assert manifest["n_deals_public"] == 773 and manifest["quarters_to_outcome"] == 20
    text = json.dumps(manifest)
    for word in ("first_year", "last_year", "seed", "odds", "effect", "shock", "cyclical", "truth", "kind"):
        assert word not in text  # the manifest is copied into every run: no truth, no split boundaries
    package = [p for p in EXAMPLE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts]
    assert sum(p.stat().st_size for p in package) < 3_000_000


def test_check_reports_a_changed_file(prepare, tmp_path, capsys):
    prepare.build(tmp_path)
    assert prepare.check(tmp_path) == []
    (tmp_path / "sealed" / "splits.json").write_text("{}", encoding="utf-8")
    (tmp_path / "public" / "train.npz").unlink()
    assert prepare.check(tmp_path) == ["missing: public/train.npz", "differs: sealed/splits.json"]
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 1
    assert prepare.main(["--out", str(tmp_path)]) == 0
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 0
    manifest = tmp_path / "manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("773", "774"), encoding="utf-8")
    assert prepare.check(tmp_path) == ["differs: manifest.json"]
    manifest.unlink()
    assert prepare.check(tmp_path) == ["missing: manifest.json"]
    capsys.readouterr()


def test_npz_writer_is_deterministic_and_readable(prepare):
    arrays = {"b": np.arange(6, dtype=np.int32).reshape(2, 3), "a": np.array([0.0, np.nan, 1.5])}
    one = prepare.npz_bytes(arrays)
    two = prepare.npz_bytes(dict(reversed(list(arrays.items()))))
    assert one == two
    with np.load(io.BytesIO(one), allow_pickle=False) as z:
        assert sorted(z.files) == ["a", "b"]
        assert z["b"].dtype == np.int32
        np.testing.assert_array_equal(z["b"], arrays["b"])
        np.testing.assert_array_equal(z["a"], arrays["a"])
    stored = prepare.stored_arrays({"count": np.arange(3, dtype=np.int64), "value": np.array([1, 2, 3], dtype=np.float32)})
    assert stored["count"].dtype == np.int32 and stored["value"].dtype == np.float64


def test_generator_is_deterministic_and_depends_on_the_seed(prepare, world):
    again = prepare.generate(prepare.SEED)
    for key in prepare.TABLE_KEYS:
        assert np.array_equal(world["table"][key], again["table"][key], equal_nan=True), key
    assert np.array_equal(world["truth"]["eta"], again["truth"]["eta"])
    other = prepare.generate(prepare.SEED + 1)["table"]["loss"]
    assert other.shape != world["table"]["loss"].shape or not np.array_equal(other, world["table"]["loss"])


def test_public_and_sealed_files_partition_the_world(prepare, world):
    table = world["table"]
    with np.load(PUBLIC / "train.npz") as z:
        train = {k: z[k] for k in z.files}
    with np.load(SEALED / "future.npz") as z:
        later = {k: z[k] for k in z.files}
    public = table["year"] < 20
    known = table["outcome_period"][public] <= 79  # known when the table was published, at the end of year 19
    assert sorted(train) == sorted(prepare.TABLE_KEYS) and len(train) == 34
    assert (int(public.sum()), int(known.sum()), int((~known).sum())) == (773, 570, 203)
    assert set(table["year"][public][known]) == set(range(15)) and set(table["year"][public][~known]) == set(range(15, 20))
    for key in prepare.DECISION_KEYS:
        assert np.array_equal(train[key], table[key][public], equal_nan=True), key
        assert np.array_equal(later[key], table[key][~public], equal_nan=True), key
        assert train[key].dtype == (np.int32 if key in prepare.INT_KEYS else np.float64), key
    for key in prepare.OUTCOME_KEYS:
        assert np.array_equal(train[key][known], table[key][public][known]) and np.all(np.isnan(train[key][~known])), key
        assert np.array_equal(later[key], table[key][~public]), key  # the later deals are sealed with their outcomes
        assert np.array_equal(later["pending_" + key], table[key][public][~known]), key
    assert np.array_equal(train["outcome_period"], np.where(known, table["outcome_period"][public], -1))
    assert np.array_equal(later["pending_deal_id"], table["deal_id"][public][~known])
    assert np.array_equal(later["pending_outcome_period"], table["outcome_period"][public][~known])
    assert sorted(later) == sorted(list(prepare.TABLE_KEYS) + ["pending_deal_id", "pending_outcome_period"]
                                   + ["pending_" + k for k in prepare.OUTCOME_KEYS])
    assert later["year"].min() == 20 and later["year"].max() == 79
    splits = json.loads((SEALED / "splits.json").read_text(encoding="utf-8"))["splits"]
    assert {name: (spec["first_year"], spec["last_year"]) for name, spec in splits.items()} == {k: v for k, v in YEARS.items() if k != "train"}
    assert sorted(p.name for p in PUBLIC.iterdir()) == ["RESEARCH_NOTES.md", "train.npz"]
    assert sorted(p.name for p in SEALED.iterdir()) == ["future.npz", "placebo.npz", "splits.json"]


def test_world_has_the_advertised_structure(prepare, world):
    table, truth = world["table"], world["truth"]
    n = table["deal_id"].size
    assert n == 3183 and np.array_equal(table["deal_id"], np.arange(n))
    assert np.array_equal(table["period"], 4 * table["year"] + table["quarter"] - 1) and np.all(np.diff(table["period"]) >= 0)
    assert np.array_equal(table["outcome_period"], table["period"] + 20)  # the answer arrives exactly five years late
    per_year = np.bincount(table["year"], minlength=80)
    assert per_year.size == 80 and 28 <= per_year.min() and per_year.max() <= 56 and 38 < per_year.mean() < 42
    # sixty sponsors are active in every year, they come and go, and most of them bring few deals
    sponsors = truth["sponsors"]
    assert {len(active) for active in sponsors["active_by_year"]} == {60}
    assert int((sponsors["entry"] >= 20).sum()) > 150
    deals = np.bincount(table["sponsor"])
    deals = deals[deals > 0]
    assert deals.size == 300 and np.median(deals) <= 8 and np.mean(deals <= 5) > 0.35 and deals.max() > 60
    # first-time sponsors have no quartile; the rated ones are spread over the four quartiles
    quartile = table["sponsor_prior_quartile"]
    first = np.isnan(quartile)
    assert 0.12 < first.mean() < 0.30 and np.array_equal(first, truth["first_time"])
    assert set(np.unique(quartile[~first])) == {1.0, 2.0, 3.0, 4.0}
    assert all(0.18 < np.mean(quartile[~first] == q) < 0.32 for q in (1, 2, 3, 4))
    # no request was made on about a third of the deals, and not at random
    asked = ~np.isnan(table["response_days"])
    assert 0.28 < 1 - asked.mean() < 0.40
    assert 1 - asked[first].mean() < 0.22 < 0.40 < 1 - asked[quartile <= 2].mean()
    assert 1 - asked[quartile <= 2].mean() > 1 - asked[quartile >= 3].mean() + 0.05
    assert np.nanmin(table["response_days"]) >= 1
    # the process fields move together: a slow answer goes with a wide syndicate and a short window
    log_response = np.log(table["response_days"][asked])
    assert np.corrcoef(log_response, np.log(table["syndicate_breadth"][asked]))[0, 1] > 0.25
    assert np.corrcoef(log_response, np.log(table["days_to_decide"][asked]))[0, 1] < -0.45
    # the ranges CANDIDATE.md promises
    assert table["deal_to_fund_ratio"].min() > 0 and table["deal_to_fund_ratio"].max() <= 0.4
    assert table["syndicate_breadth"].min() >= 1 and table["entry_multiple"].min() > 0 and table["sector_median_multiple"].min() > 0
    for key, (low, high) in {"quarter": (1, 4), "sector": (0, 7), "region": (0, 2), "fee_terms": (0, 2), "auction_rounds": (1, 3),
                             "advisor_tier": (1, 3), "board_seats": (0, 2)}.items():
        assert (table[key].min(), table[key].max()) == (low, high), key
    assert table["site_visits"].min() == 0
    # which fields have gaps, and how many
    gaps = {key: float(np.isnan(table[key]).mean()) for key in prepare.FLOAT_KEYS}
    assert [key for key, share in gaps.items() if share > 0] == ["response_days", "sponsor_prior_quartile", "management_rollover",
                                                                 "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"]
    assert 0.38 < gaps["customer_concentration"] < 0.52 and 0.05 < gaps["management_rollover"] < 0.12
    assert 0.02 < gaps["revenue_growth"] < 0.07 and 0.02 < gaps["ebitda_margin"] < 0.07 and 0.08 < gaps["ceo_tenure"] < 0.16
    # outcomes
    assert set(np.unique(table["loss"])) == {0.0, 1.0} and 0.27 < table["loss"].mean() < 0.36
    assert np.array_equal(table["multiple"] < 1.0, table["loss"] == 1.0)
    assert np.all(table["add_ons"] >= 0) and np.array_equal(table["add_ons"], np.rint(table["add_ons"]))
    assert table["add_ons"][table["loss"] == 1].mean() < table["add_ons"][table["loss"] == 0].mean() - 0.8


def test_planted_log_odds_are_exact_for_the_stored_values(world):
    """The answer key's formula, written out again here from its odds ratios, against the generator's own ``eta``."""
    table, truth = world["table"], world["truth"]
    eta = -0.95 + truth["sponsor_effect"] + truth["year_shock"][table["year"]] + planted_columns(table) @ PLANTED
    np.testing.assert_allclose(eta, truth["eta"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(truth["probability"], logistic(eta), rtol=0, atol=1e-12)
    assert sorted(truth["terms"]) == sorted(["response", "no_request", "quartile", "first_time", "deal_to_fund", "leverage",
                                             "premium", "syndicate", "gp", "fields"])
    np.testing.assert_allclose(truth["terms"]["fields"], planted_columns(table) @ PLANTED, rtol=0, atol=1e-12)
    assert np.array_equal(truth["sponsor_effect"], truth["sponsors"]["effect"][table["sponsor"]])


def test_outcomes_follow_the_planted_probabilities(worlds, ev):
    p = np.concatenate([w["truth"]["probability"] for w in worlds])
    y = np.concatenate([w["table"]["loss"] for w in worlds])
    assert y.size > 24000 and 0.29 < y.mean() < 0.36
    edges = np.quantile(p, np.linspace(0.0, 1.0, 11))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    for b in range(10):
        inside = which == b
        se = math.sqrt(float(np.mean(p[inside] * (1.0 - p[inside]))) / inside.sum())
        assert abs(y[inside].mean() - p[inside].mean()) < 4 * se, b
    assert p[which == 9].mean() - p[which == 0].mean() > 0.5  # the probabilities are spread out ...
    assert 0.70 <= ev.area_under_curve(p, y) <= 0.76  # ... and still a weak signal: the answer key's "0.70 to 0.75"


def test_planted_effects_can_be_seen_in_a_logistic_regression(worlds):
    """Maximum likelihood on 25,000 pooled deals with scipy's optimiser, against the planted log odds ratios.

    The fit leaves out the sponsor effects and the year shocks, which pulls every coefficient a few
    percent toward zero; the tolerance of 0.08 covers that and the sampling error.
    """
    from scipy.optimize import minimize

    table = {k: np.concatenate([w["table"][k] for w in worlds]) for k in worlds[0]["table"]}
    y = table["loss"]

    def filled(key: str, centre: float) -> np.ndarray:
        return np.where(np.isnan(table[key]), centre, table[key]) - centre

    noise = np.column_stack([
        -np.log2(table["days_to_decide"] / 15.0), filled("management_rollover", 35.0) / 10.0, filled("revenue_growth", 8.0) / 10.0,
        filled("ebitda_margin", 21.0) / 10.0, filled("customer_concentration", 14.0) / 10.0, filled("ceo_tenure", 7.0) / 5.0,
        np.log(table["data_room_size"] / 600.0), (table["deck_pages"] - 62.0) / 18.0, table["auction_rounds"] - 2.0,
        table["fee_terms"] - 1.0, table["board_seats"] - 0.6, table["advisor_tier"] - 2.0, table["site_visits"] - 1.2,
        np.log(table["company_age"] / 22.0), np.log(table["employees"] / 900.0), table["region"] == 1, table["region"] == 2,
    ]).astype(float)

    def fit(x: np.ndarray) -> np.ndarray:
        x = np.column_stack([np.ones(y.size), x])

        def curvature(b: np.ndarray) -> np.ndarray:
            p = logistic(x @ b)
            return x.T @ (x * (p * (1.0 - p))[:, None]) / y.size

        result = minimize(lambda b: float(np.mean(np.logaddexp(0.0, x @ b) - y * (x @ b))), np.zeros(x.shape[1]),
                          jac=lambda b: x.T @ (logistic(x @ b) - y) / y.size, hess=curvature, method="Newton-CG", options={"xtol": 1e-10})
        assert result.success and np.max(np.abs(result.jac)) < 1e-6  # the likelihood equations are solved
        return result.x[1:]

    estimate = fit(np.column_stack([planted_columns(table), noise]))
    assert np.all(np.abs(estimate[:10] - PLANTED) < 0.08), estimate[:10] - PLANTED
    assert np.all(np.sign(estimate[[0, 2, 3, 4, 5, 7, 8]]) > 0) and estimate[1] < 0 and estimate[9] < 0
    assert estimate[5] > estimate[6] + 0.3  # leverage counts in the cyclical sectors and hardly at all elsewhere
    assert np.all(np.abs(estimate[10:]) < 0.07), estimate[10:]  # the other seventeen columns carry nothing
    # the proxy: on its own a short decision window "predicts" losses about as the note says; with the others it adds nothing
    alone = fit(noise[:, :1])[0]
    assert abs(alone - math.log(1.4)) < 0.06 and abs(estimate[10]) < 0.05


def test_year_shock_and_sponsor_effect_are_in_the_outcomes(worlds, prepare):
    shocks, yearly, effects, by_sponsor = [], [], [], []
    for w in worlds:
        table, truth = w["table"], w["truth"]
        without_year = prepare.oracle_probability(w, sponsor_known=True, year_known=False)
        without_sponsor = prepare.oracle_probability(w, sponsor_known=False, year_known=True)
        for year in range(80):
            rows = table["year"] == year
            shocks.append(truth["year_shock"][year])
            yearly.append(float((table["loss"][rows] - without_year[rows]).mean()))
        counts = np.bincount(table["sponsor"])
        for sponsor in np.flatnonzero(counts >= 30):
            rows = table["sponsor"] == sponsor
            effects.append(truth["sponsors"]["effect"][sponsor])
            by_sponsor.append(float((table["loss"][rows] - without_sponsor[rows]).mean()))
    # a vintage's surplus of losses follows its shock, a sponsor's follows its effect
    assert np.corrcoef(shocks, yearly)[0, 1] > 0.45 and len(effects) > 100 and np.corrcoef(effects, by_sponsor)[0, 1] > 0.55
    shocks = np.array(shocks).reshape(len(worlds), 80)
    assert abs(shocks.std() - 0.30) < 0.03
    assert abs(np.corrcoef(shocks[:, :-1].ravel(), shocks[:, 1:].ravel())[0, 1]) < 0.1  # independent from year to year
    assert abs(np.concatenate([w["truth"]["sponsors"]["effect"] for w in worlds]).std() - 0.40) < 0.03


# ============================================================================== research notes


def test_research_notes_file_is_rendered_from_the_notes_and_gives_no_verdict(prepare):
    text = (PUBLIC / "RESEARCH_NOTES.md").read_text(encoding="utf-8")
    assert text == prepare.research_notes_markdown()
    assert "literature of this synthetic world" in text and "Nothing here comes from a real study" in text
    assert "not handed to a candidate at run time" in text
    assert len(prepare.NOTES) == 12 and [n["id"] for n in prepare.NOTES] == [f"N{i:02d}" for i in range(1, 13)]
    for note in prepare.NOTES:
        assert f"## {note['id']}. {note['title']}" in text and f"Odds ratio: about {note['odds_ratio']:g}." in text
        assert "Sample: " + note["sample"].split(";")[0][:30] in text.replace("\n", " ")
        assert note["truth"] not in text.replace("\n", " ")  # the verdict stays in the generator
    for word in ("overstated", "wrong sign", "proxy", "carries nothing", "planted", "true odds", "one segment", "after the decision"):
        assert word not in text
    kinds = sorted(n["kind"] for n in prepare.NOTES)
    assert kinds == sorted(["right"] * 5 + ["overstated"] * 2 + ["wrong sign", "nothing", "one segment", "after the decision", "proxy"])


def test_notes_are_what_the_answer_key_says_they_are(prepare, world):
    published = {n["id"]: n["odds_ratio"] for n in prepare.NOTES}
    kind = {n["id"]: n["kind"] for n in prepare.NOTES}
    true = prepare.NOTE_TRUE_ODDS_RATIO
    planted = {"N01": 1.5, "N02": 1.35, "N03": 2.2, "N04": 1.35, "N05": 1.5, "N07": 1.4, "N08": 1.0, "N09": 0.65, "N10": 1.0, "N11": 1.6,
               "N12": 0.76}
    for note, value in planted.items():
        assert true[note] == pytest.approx(value, rel=1e-12), note
    assert true["N06"] is None
    for note in (n for n, k in kind.items() if k == "right"):
        assert published[note] == pytest.approx(true[note], rel=1e-9), note
    for note in (n for n, k in kind.items() if k == "overstated"):  # right direction, about three times the size
        assert 2.5 < math.log(published[note]) / math.log(true[note]) < 3.5, note
    assert kind["N04"] == "wrong sign" and published["N04"] < 1 < true["N04"]
    assert kind["N08"] == "nothing" and kind["N10"] == "proxy" and kind["N06"] == "after the decision"
    assert kind["N05"] == "one segment" and math.exp(prepare.B_LEVERAGE) == pytest.approx(1.03, abs=0.001)
    assert prepare.CYCLICAL_SECTORS == (1, 4, 6)
    # the note about add-ons is true of realised deals, and the field does not exist when it would be needed
    table = world["table"]
    assert table["add_ons"][table["loss"] == 1].mean() < table["add_ons"][table["loss"] == 0].mean()
    assert "add_ons" in prepare.OUTCOME_KEYS and "add_ons" not in prepare.DECISION_KEYS


# ==================================================================================== placebo


def test_placebo_outcomes_are_drawn_at_the_loss_rate_known_so_far(prepare, world):
    """The recipe in the docstring of ``prepare.placebo_outcomes``, written out here with plain loops."""
    table = world["table"]
    rows = np.flatnonzero((table["year"] >= 20) & (table["year"] <= 31))
    drawn = prepare.placebo_outcomes(world, prepare.PLACEBO_SEED)
    assert prepare.PLACEBO_SEED == prepare.SEED + 1  # the first seed
    assert rows.size == 480 and np.array_equal(prepare.placebo_rows(world), rows) and np.array_equal(drawn["deal_id"], table["deal_id"][rows])
    # one generator: a number per deal for the loss, then a number per deal for the deal its other outcome fields are copied from
    rs = np.random.RandomState(prepare.PLACEBO_SEED)
    u, v = rs.random_sample(480).tolist(), rs.random_sample(480).tolist()
    period, known_at, real = table["period"].tolist(), table["outcome_period"].tolist(), table["loss"].tolist()
    first, given, probability = int(rows[0]), {}, []
    for k, i in enumerate(rows.tolist()):
        t = period[i]  # known at the start of the quarter: offered before it, and the outcome dated at most the quarter
        seen = [given[j] if j >= first else real[j] for j in range(i) if period[j] < t and 0 <= known_at[j] <= t]
        probability.append(sum(seen) / len(seen))
        given[i] = 1.0 if u[k] < probability[-1] else 0.0
    assert drawn["loss"].tolist() == [given[i] for i in rows.tolist()]
    np.testing.assert_allclose(prepare.placebo_probabilities(world), probability, rtol=0, atol=1e-12)
    assert min(probability) > 0.25 and max(probability) < 0.40 and len(set(probability)) > 20  # the loss rate so far, moving with the history
    pools = {value: [i for i in rows.tolist() if real[i] == value] for value in (0.0, 1.0)}
    donors = [pools[given[i]][int(v[k] * len(pools[given[i]]))] for k, i in enumerate(rows.tolist())]
    assert drawn["multiple"].tolist() == table["multiple"][donors].tolist() and drawn["add_ons"].tolist() == table["add_ons"][donors].tolist()
    # so the three outcome fields of a deal are a combination that occurs among the real deals of the split
    occurring = set(zip(table["loss"][rows].tolist(), table["multiple"][rows].tolist(), table["add_ons"][rows].tolist()))
    assert set(zip(drawn["loss"].tolist(), drawn["multiple"].tolist(), drawn["add_ons"].tolist())) <= occurring
    assert np.array_equal(drawn["multiple"] < 1.0, drawn["loss"] == 1.0)
    # deterministic, another seed is another draw, and the file on disk is this draw
    again = prepare.placebo_outcomes(world, prepare.PLACEBO_SEED)
    assert all(np.array_equal(drawn[k], again[k]) for k in drawn)
    assert not np.array_equal(drawn["loss"], prepare.placebo_outcomes(world, prepare.PLACEBO_SEED + 1)["loss"])
    with np.load(SEALED / "placebo.npz") as z:
        assert sorted(z.files) == ["add_ons", "deal_id", "loss", "multiple"]
        assert all(np.array_equal(z[k], drawn[k]) for k in z.files)
    # not a rearrangement of the real outcomes: the number of losses is drawn too
    assert len({int(prepare.placebo_outcomes(world, seed)["loss"].sum()) for seed in range(6)}) > 1
    # the link to everything a deal shows is gone: the real losses follow the planted effects, the drawn ones do not.
    # The correlation of 480 independent draws with any fixed signal has a standard deviation of about 1 / sqrt(480) = 0.046.
    oracle = prepare.oracle_probability(world)[rows]
    fields = world["truth"]["terms"]["fields"][rows]
    assert np.corrcoef(table["loss"][rows], oracle)[0, 1] > 0.25
    assert abs(np.corrcoef(drawn["loss"], oracle)[0, 1]) < 2 * 0.046 and abs(np.corrcoef(drawn["loss"], fields)[0, 1]) < 2 * 0.046


def test_placebo_walk_edge_cases(prepare, world):
    table = world["table"]
    rows = prepare.placebo_rows(world)
    # a world that begins with the split: nothing is known for the first twenty quarters, and the probability is one half
    alone = {"table": {k: v[rows] for k, v in table.items()}}
    early = alone["table"]["period"] < alone["table"]["period"][0] + 20
    for number, outcome in ((0.4, 1.0), (0.6, 0.0)):  # below one half: every early deal loses, so the rate known later is 1; above: 0
        loss, probability = prepare.placebo_walk(alone, np.full(rows.size, number))
        assert 0 < early.sum() < rows.size and np.all(probability[early] == 0.5) and np.all(probability[~early] == outcome)
        assert np.all(loss == outcome)
    # several draws at once are the single draws, row by row
    numbers = np.random.default_rng(1).random((3, rows.size))
    loss, probability = prepare.placebo_walk(world, numbers)
    assert loss.shape == probability.shape == (3, rows.size)
    for k in range(3):
        one_loss, one_probability = prepare.placebo_walk(world, numbers[k])
        assert np.array_equal(loss[k], one_loss) and np.array_equal(probability[k], one_probability)
    with pytest.raises(ValueError, match="one number per deal"):
        prepare.placebo_walk(world, np.zeros(rows.size - 1))
    # a split without a single real loss has no deal to copy the other outcome fields of a drawn loss from
    in_split = (table["year"] >= 20) & (table["year"] <= 31)
    no_losses = {"table": dict(table, loss=np.where(in_split, 0.0, table["loss"]))}
    with pytest.raises(ValueError, match="no real deal of the split has loss = 1"):
        prepare.placebo_outcomes(no_losses, prepare.PLACEBO_SEED)


def test_reference_forecast_is_the_probability_every_placebo_loss_was_drawn_with(prove, prepare, scored, world, worlds):
    """The premise of the placebo control: on placebo data the reference is right about every deal, by construction."""
    reference = scored("placebo_reference", "placebo")  # the shipped file, walked by the evaluator over the shipped placebo split
    drawn = prepare.placebo_outcomes(world)
    assert reference["unit_ids"] == [f"d{int(d):06d}" for d in drawn["deal_id"]]
    np.testing.assert_allclose(reference["prob"], prepare.placebo_probabilities(world), rtol=0, atol=1e-12)
    # the same in a fresh world, with another draw
    bundle = prove.world_bundle(worlds[0], "placebo", placebo_seed=11)
    answer = prove.in_process(prove.load_module("coinvest_screen_reference_check", EXAMPLE / prove.CANDIDATES["placebo_reference"]), bundle)
    np.testing.assert_allclose(answer["prob"], prepare.placebo_probabilities(worlds[0], 11), rtol=0, atol=1e-12)
    assert np.array_equal(bundle["actual"], prepare.placebo_outcomes(worlds[0], 11)["loss"])
    # over many draws: loss minus forecast has mean zero in every decision year, and its yearly sums are uncorrelated,
    # which is what a test on twelve yearly sums assumes
    rows = prepare.placebo_rows(world)
    draws = 4000
    loss, forecast = prepare.placebo_walk(world, np.random.default_rng(3).random((draws, rows.size)))
    year = world["table"]["year"][rows]
    sums = np.stack([(loss - forecast)[:, year == y].sum(axis=1) for y in np.unique(year)])
    assert sums.shape == (12, draws) and np.all(np.abs(sums.mean(axis=1)) < 4 * sums.std(axis=1) / math.sqrt(draws))
    between = np.corrcoef(sums)[~np.eye(12, dtype=bool)]
    assert np.max(np.abs(between)) < 5 / math.sqrt(draws)  # 66 pairs, each with a standard error of 1 / sqrt(draws)
    # a forecast that is the reference plus c: (p - y)^2 - (p + c - y)^2 = -c^2 + 2 c (y - p), so it loses c^2 on average,
    # and on a single draw it is ahead about as often as chance scatters it above that
    for c in (0.02, -0.02):
        gain = ((forecast - loss) ** 2 - (forecast + c - loss) ** 2).mean(axis=1)
        assert abs(gain.mean() + c * c) < 4 * gain.std() / math.sqrt(draws) and 0.2 < np.mean(gain > 0) < 0.45


# ===================================================================================== oracle


def test_oracle_probability_matches_a_simulation_of_what_cannot_be_known(prepare, world):
    """Known answer by simulation: average the logistic over fresh draws of the year shock (and of the sponsor effect)."""
    table, truth = world["table"], world["truth"]
    rng = np.random.default_rng(5)
    rows = rng.choice(truth["eta"].size, 40, replace=False)
    without_year = truth["eta"][rows] - truth["year_shock"][table["year"][rows]]
    n = 20000
    cases = [(prepare.oracle_probability(world)[rows], without_year, 0.30),
             (prepare.oracle_probability(world, sponsor_known=False)[rows], without_year - truth["sponsor_effect"][rows], math.hypot(0.30, 0.40))]
    for oracle, centre, sd in cases:
        draws = logistic(centre[:, None] + sd * rng.standard_normal((rows.size, n)))
        tolerance = 4 * draws.std(axis=1) / math.sqrt(n)  # 4 Monte Carlo standard errors
        assert np.all(np.abs(draws.mean(axis=1) - oracle) < tolerance)
    assert np.array_equal(prepare.oracle_probability(world, year_known=True), truth["probability"])
    # integrating a shock out pulls a probability toward one half
    knowable = prepare.oracle_probability(world)
    extreme = np.abs(truth["eta"] - truth["year_shock"][table["year"]]) > 1.0
    assert np.all(np.abs(knowable[extreme] - 0.5) < np.abs(logistic(truth["eta"] - truth["year_shock"][table["year"]])[extreme] - 0.5))


def test_oracles_are_ordered_and_bound_the_good_candidate(prove, world, scored):
    scores = prove.oracle_scores(world, tuple(HELD_OUT))
    deals = np.array([DEALS[s] for s in HELD_OUT], dtype=float)

    def pooled(by_split: dict) -> float:
        return float(np.sum([by_split[s] * n for s, n in zip(HELD_OUT, deals)]) / deals.sum())

    true = pooled({s: scores[prove.ORACLE_TRUE][s]["score"] for s in HELD_OUT})
    knowable = pooled({s: scores[prove.ORACLE][s]["score"] for s in HELD_OUT})
    no_sponsor = pooled({s: scores[prove.ORACLE_NO_SPONSOR][s]["score"] for s in HELD_OUT})
    good = pooled({s: scored("good", s)["score"] for s in HELD_OUT})
    base = pooled({s: scored("base_rate", s)["score"] for s in HELD_OUT})
    assert true > knowable > no_sponsor > base  # each piece of knowledge is worth something over 2,410 held-out deals
    assert knowable > good > base  # and the good candidate sits between the incumbent and what can be known
    assert knowable - good < 0.5 * (good - base)  # most of the way there
    for label in prove.ORACLES:
        assert all(0.65 < scores[label][s]["auc"] < 0.80 for s in HELD_OUT)


# ======================================================================== evaluator: scoring


def test_score_probabilities_known_answers(ev):
    out = ev.score_probabilities(np.array([0.2, 0.7, 0.5]), np.array([0.0, 1.0, 1.0]), np.array([1, 1, 2]))
    np.testing.assert_allclose(out["unit_scores"], [-0.04, -0.09, -0.25], rtol=0, atol=1e-15)
    assert out["score"] == pytest.approx(-0.38 / 3) and out["metrics"]["brier"] == pytest.approx(0.38 / 3)
    assert (out["metrics"]["coverage"], out["metrics"]["bad_probability_share"]) == (1.0, 0.0)
    assert (out["metrics"]["n_deals"], out["metrics"]["n_years"]) == (3, 2) and out["metrics"]["mean_probability"] == pytest.approx(1.4 / 3)
    # a constant p against a loss rate r scores -(r (1 - p)^2 + (1 - r) p^2); at p = r that is -r (1 - r)
    loss = np.array([1.0] * 3 + [0.0] * 7)
    for p in (0.3, 0.1, 0.5):
        got = ev.score_probabilities(np.full(10, p), loss, np.zeros(10, dtype=int))["score"]
        assert got == pytest.approx(-(0.3 * (1 - p) ** 2 + 0.7 * p**2))
    assert ev.score_probabilities(np.full(10, 0.3), loss, np.zeros(10, dtype=int))["score"] == pytest.approx(-0.21)
    # the two certain answers
    assert ev.score_probabilities(np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([3, 3]))["score"] == 0.0
    assert ev.score_probabilities(np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([3, 3]))["score"] == -1.0


def test_score_probabilities_matches_a_brute_force_recomputation(ev):
    rng = np.random.default_rng(5)
    n = 60
    year = rng.integers(40, 45, size=n)
    loss = (rng.random(n) < 0.3).astype(float)
    prob = rng.random(n)
    prob[[0, 7, 19]] = np.nan  # no answer
    prob[3] = np.inf
    prob[11] = -0.01
    prob[23] = 1.0000001
    prob[[30, 31]] = [0.0, 1.0]  # the ends of the range are probabilities
    out = ev.score_probabilities(prob, loss, year)

    def usable(v):
        return math.isfinite(v) and 0.0 <= v <= 1.0

    units = []
    for i in range(n):
        if usable(prob[i]):
            units.append(-(prob[i] - loss[i]) ** 2)
        else:
            same_year = [-(prob[j] - loss[j]) ** 2 for j in range(n) if year[j] == year[i] and usable(prob[j])]
            units.append(sum(same_year) / len(same_year))
    np.testing.assert_allclose(out["unit_scores"], units, rtol=1e-12)
    assert out["score"] == pytest.approx(sum(units) / n, rel=1e-12)
    assert out["metrics"]["coverage"] == pytest.approx(54 / 60) and out["metrics"]["bad_probability_share"] == pytest.approx(3 / 60)
    assert out["metrics"]["mean_probability"] == pytest.approx(np.mean([v for v in prob if usable(v)]))
    assert np.array_equal(out["usable"], [usable(v) for v in prob])


def test_score_probabilities_failure_conditions(ev):
    prob = np.array([0.2, np.nan, np.nan, 0.4, np.inf])
    with pytest.raises(ev.UnansweredYear, match="2 decision year"):
        ev.score_probabilities(prob, np.zeros(5), np.array([1, 2, 2, 3, 4]))
    assert issubclass(ev.UnansweredYear, ev.EvaluationError)
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_probabilities(np.zeros(3), np.zeros(4), np.zeros(3))
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_probabilities(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_probabilities(np.zeros(0), np.zeros(0), np.zeros(0))
    assert np.array_equal(ev.usable_probabilities(np.array([0.0, -0.0, 1.0, 1.0 + 1e-12, -1e-12, np.nan, np.inf, -np.inf, 0.5])),
                          [True, True, True, False, False, False, False, False, True])


def test_area_under_curve_is_the_share_of_correctly_ordered_pairs(ev):
    rng = np.random.default_rng(3)
    loss = (rng.random(70) < 0.4).astype(float)
    prob = np.round(rng.random(70), 1)  # rounding makes ties, which count one half
    pairs = [(1.0 if a > b else 0.5 if a == b else 0.0) for a, ya in zip(prob, loss) if ya == 1 for b, yb in zip(prob, loss) if yb == 0]
    assert ev.area_under_curve(prob, loss) == pytest.approx(sum(pairs) / len(pairs), rel=1e-12)
    assert ev.area_under_curve(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0.0, 0.0, 1.0, 1.0])) == 1.0
    assert ev.area_under_curve(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert ev.area_under_curve(np.full(6, 0.3), np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])) == 0.5
    assert ev.area_under_curve(np.array([0.1, 0.2]), np.array([1.0, 1.0])) is None


def test_calibration_line_recovers_a_known_distortion(ev):
    rng = np.random.default_rng(9)
    log_odds = rng.normal(-0.8, 1.0, 40000)
    for intercept, slope in ((0.0, 1.0), (-0.5, 0.4), (0.3, 1.6)):
        loss = (rng.random(log_odds.size) < logistic(intercept + slope * log_odds)).astype(float)
        a, b = ev.calibration_line(logistic(log_odds), loss)
        assert abs(a - intercept) < 0.06 and abs(b - slope) < 0.06, (intercept, slope, a, b)
    assert ev.calibration_line(np.full(50, 0.3), (rng.random(50) < 0.3).astype(float)) == (None, None)  # no spread to fit a line to
    assert ev.calibration_line(rng.random(50), np.zeros(50)) == (None, None)  # one outcome class
    assert ev.calibration_line(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0.0, 0.0, 1.0, 1.0])) == (None, None)  # separated


def test_dev_diagnostics_are_consistent_with_the_scores(ev, scored):
    bundle = ev.load_split(PUBLIC, None, "train")
    for name in ("base_rate", "good", "stack_notes"):
        result = scored(name, "train")
        p, y = result["prob"], bundle["actual"]
        year = bundle["table"]["year"][bundle["scored"]]
        diag = result["diagnostics"]
        assert diag["log_score"] == pytest.approx(float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), rel=1e-9)
        assert diag["auc"] == pytest.approx(ev.area_under_curve(p, y))
        assert sum(row["n"] for row in diag["reliability"]) == 374
        ece = sum(row["n"] / 374 * abs(row["mean_probability"] - row["loss_rate"]) for row in diag["reliability"])
        assert diag["calibration"]["expected_calibration_error"] == pytest.approx(ece, rel=1e-9)
        assert diag["calibration"]["loss_rate"] == pytest.approx(y.mean()) and diag["loss_rate_brier"] == pytest.approx(y.mean() * (1 - y.mean()))
        assert [d["decline_at"] for d in diag["decisions"]] == [0.25, 0.35, 0.5]
        for d in diag["decisions"]:
            declined = p >= d["decline_at"]
            assert d["share_declined"] == pytest.approx(declined.mean())
            if (~declined).any():
                assert d["loss_rate_accepted"] == pytest.approx(y[~declined].mean())
                assert d["mean_multiple_accepted"] == pytest.approx(bundle["actual_multiple"][~declined].mean())
        by_year = diag["brier_by_year"]
        assert set(by_year) == {str(k) for k in range(5, 15)}
        assert sum(by_year[str(k)] * np.sum(year == k) for k in range(5, 15)) / 374 == pytest.approx(result["metrics"]["brier"], rel=1e-9)
        json.dumps(diag, allow_nan=False)
    # a model that ranks deals declines the bad ones: the good candidate's accepted deals lose less often than all deals do
    at_35 = scored("good", "train")["diagnostics"]["decisions"][1]
    assert 0.2 < at_35["share_declined"] < 0.5 and at_35["loss_rate_accepted"] < bundle["actual"].mean() - 0.03


# =================================================================== evaluator: point in time


def test_views_hand_out_private_point_in_time_copies(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    table, period = bundle["table"], int(bundle["quarters"][21])
    history, current = ev.history_view(bundle, period), ev.current_view(bundle, period)
    assert tuple(history) == ev.HISTORY_KEYS and len(history) == 34 and tuple(current) == ev.DECISION_KEYS and len(current) == 30
    before = table["period"] < period
    assert history["deal_id"].size == before.sum() and np.all(history["period"] < period) and np.all(current["period"] == period)
    seen = (table["outcome_period"][before] >= 0) & (table["outcome_period"][before] <= period)
    assert 0 < seen.sum() < before.sum()
    for key in ev.DECISION_KEYS:
        assert np.array_equal(history[key], table[key][before], equal_nan=True), key
        assert np.array_equal(current[key], table[key][table["period"] == period], equal_nan=True), key
        assert history[key].dtype == (np.int64 if key in ev.INT_KEYS else np.float64), key
    for key in ev.OUTCOME_KEYS:
        assert np.array_equal(history[key][seen], table[key][before][seen]) and np.all(np.isnan(history[key][~seen])), key
    assert np.array_equal(history["outcome_period"], np.where(seen, table["outcome_period"][before], -1))
    for view in (history, current, ev.train_view(bundle)):
        for key, array in view.items():
            assert array.base is None and array.flags.owndata, key  # no parent array to climb to
    untouched = {k: v.copy() for k, v in table.items()}
    for view in (history, current):
        for array in view.values():
            array[...] = 0
    assert all(np.array_equal(table[k], untouched[k], equal_nan=True) for k in table)
    # nothing dated after the split's last quarter is loaded, and an outcome that arrives after it is not in the table
    assert table["period"].max() == bundle["quarters"][-1] == 4 * 31 + 3
    assert np.all(table["outcome_period"] <= table["period"].max()) and np.all(np.isnan(table["loss"][table["outcome_period"] < 0]))
    assert np.all((bundle["actual"] == 0) | (bundle["actual"] == 1)) and bundle["actual"].size == 480


class Spy:
    """Records what the evaluator hands over; answers 0.3 for every deal."""

    def __init__(self):
        self.calls, self.fit_calls, self.log, self.train = [], 0, [], None

    def fit(self, train):
        self.log.append("fit")
        self.fit_calls += 1
        self.train = {k: v.copy() for k, v in train.items()}

    def predict(self, history, current):
        self.log.append("predict")
        known = ~np.isnan(history["loss"])
        self.calls.append({
            "period": int(current["period"][0]), "periods": set(current["period"].tolist()), "current_ids": current["deal_id"].tolist(),
            "history_keys": tuple(history), "current_keys": tuple(current), "history_ids": history["deal_id"].tolist(),
            "last_history_period": int(history["period"].max()), "known_ids": history["deal_id"][known].tolist(),
            "known_loss": history["loss"][known].tolist(), "shown_period": history["outcome_period"].copy(),
            "all_or_nothing": bool(np.array_equal(known, ~np.isnan(history["multiple"])) and np.array_equal(known, ~np.isnan(history["add_ons"]))
                                   and np.array_equal(known, history["outcome_period"] >= 0)),
        })
        return np.full(current["deal_id"].shape[0], 0.3)


@pytest.mark.parametrize("split", ["train", "selection", "vault", "placebo"])
def test_candidate_is_called_in_time_order_with_the_past_only(ev, world, split):
    bundle = ev.load_split(PUBLIC, SEALED, split)
    truth = world["table"]  # the generator's own table: deal ids are its row numbers
    spy = Spy()
    result = ev.evaluate_candidate(spy, bundle)
    quarters = bundle["quarters"]
    assert spy.fit_calls == 1 and spy.log[0] == "fit" and spy.log.count("predict") == quarters.size == (40 if split == "train" else 48)
    # fit gets the public table and nothing later, in every split
    assert tuple(spy.train) == ev.HISTORY_KEYS and spy.train["deal_id"].size == 773 and spy.train["year"].max() == 19
    assert int(np.count_nonzero(~np.isnan(spy.train["loss"]))) == 570
    assert [c["period"] for c in spy.calls] == quarters.tolist() == sorted(quarters.tolist())
    first, last = YEARS[split]
    assert quarters[0] // 4 == first and quarters[-1] // 4 == last
    scored_ids = [int(u[1:]) for u in result["unit_ids"]]
    assert scored_ids == [i for c in spy.calls for i in c["current_ids"]] and len(scored_ids) == DEALS[split]
    assert result["unit_clusters"] == [f"y{int(truth['year'][i]):03d}" for i in scored_ids]
    placebo = {}
    if split == "placebo":
        with np.load(SEALED / "placebo.npz") as z:
            placebo = dict(zip(z["deal_id"].tolist(), z["loss"].tolist()))
    for call in spy.calls:
        t = call["period"]
        assert call["periods"] == {t} and call["history_keys"] == ev.HISTORY_KEYS and call["current_keys"] == ev.DECISION_KEYS
        assert not {"loss", "multiple", "add_ons", "outcome_period"} & set(call["current_keys"])
        assert call["history_ids"] == list(range(len(call["history_ids"])))  # every deal offered before the quarter, in order
        assert call["last_history_period"] < t and call["current_ids"][0] == len(call["history_ids"])
        assert call["all_or_nothing"]
        # an outcome is there exactly when it was known by the quarter: twenty quarters after the deal's own
        known = set(call["known_ids"])
        assert known == {i for i in call["history_ids"] if truth["period"][i] + 20 <= t}
        assert not known & set(call["current_ids"])
        expected = [placebo.get(i, float(truth["loss"][i])) for i in call["known_ids"]]
        assert call["known_loss"] == expected
        shown = call["shown_period"]
        assert np.array_equal(shown[shown >= 0], truth["period"][np.flatnonzero(shown >= 0)] + 20)
    assert (result["diagnostics"] == {}) == (split != "train")  # breakdowns only on the dev split
    if split == "placebo":  # later quarters are shown the placebo outcomes of the split's own deals, and they are what is scored
        late = spy.calls[-1]
        assert any(i in placebo and placebo[i] != truth["loss"][i] for i in late["known_ids"])
        assert bundle["actual"].tolist() == [placebo[i] for i in scored_ids]


def test_changing_the_future_does_not_change_what_a_candidate_is_given(prove, ev, world):
    """Future-perturbation invariance: alter everything decided from quarter t* on, and compare every input before that."""
    cut = 4 * 26  # the first quarter of decision year 26, inside the selection split
    altered = {"table": {k: v.copy() for k, v in world["table"].items()}, "truth": world["truth"], "seed": world["seed"]}
    late = altered["table"]["period"] >= cut
    altered["table"]["loss"][late] = 1.0 - altered["table"]["loss"][late]
    altered["table"]["add_ons"][late] += 7.0
    altered["table"]["leverage"][late] += 1.0
    seen = []
    for w in (world, altered):
        bundle = prove.world_bundle(w, "selection")
        digests = {}

        def predict(history, current, digests=digests):
            crc = 0
            for key in sorted(history):
                crc = zlib.crc32(np.ascontiguousarray(history[key]).tobytes(), crc)
            digests[int(current["period"][0])] = (crc, zlib.crc32(np.ascontiguousarray(current["leverage"]).tobytes()))
            return np.full(current["deal_id"].shape[0], 0.3)

        ev.evaluate_candidate(types.SimpleNamespace(predict=predict), bundle)
        seen.append(digests)
    quarters = sorted(seen[0])
    assert quarters[0] < cut < quarters[-1]
    assert all(seen[0][t] == seen[1][t] for t in quarters if t < cut)  # history and current deals: identical before the cut
    assert all(seen[0][t][1] != seen[1][t][1] for t in quarters if t >= cut)  # the altered deals do arrive, when they are offered
    assert seen[0][cut][0] == seen[1][cut][0] and all(seen[0][t][0] != seen[1][t][0] for t in quarters if t > cut)


def test_world_bundle_agrees_with_the_files(prove, ev, world):
    for split in ("train", "confirm_3", "placebo"):
        from_files, from_world = ev.load_split(PUBLIC, SEALED, split), prove.world_bundle(world, split)
        assert from_files["held_out"] == from_world["held_out"] == (split != "train") and from_files["split"] == from_world["split"]
        for key in ("scored", "quarters", "actual", "actual_multiple"):
            assert np.array_equal(from_files[key], from_world[key]), (split, key)
        for group in ("table", "train"):
            assert tuple(from_files[group]) == tuple(from_world[group])
            for key in from_files[group]:
                assert np.array_equal(from_files[group][key], from_world[group][key], equal_nan=True), (split, group, key)
                assert from_files[group][key].dtype == from_world[group][key].dtype


def test_baseline_dev_score_equals_a_recomputation_from_the_raw_file(scored):
    with np.load(PUBLIC / "train.npz") as z:
        year, period, loss = z["year"].tolist(), z["period"].tolist(), z["loss"].tolist()
    units = []
    for i in range(len(year)):
        if 5 <= year[i] and not math.isnan(loss[i]):  # the dev split: public deals from year 5 on whose outcome is public
            earlier = [loss[j] for j in range(len(year)) if period[j] < period[i] and period[j] + 20 <= period[i] and not math.isnan(loss[j])]
            units.append(-(sum(earlier) / len(earlier) - loss[i]) ** 2)
    result = scored("base_rate", "train")
    assert result["valid"] and len(result["unit_scores"]) == 374 == len(units)
    np.testing.assert_allclose(result["unit_scores"], units, rtol=1e-10)
    assert result["score"] == pytest.approx(sum(units) / len(units), rel=1e-12)
    assert result["metrics"] == {"brier": pytest.approx(-result["score"]), "coverage": 1.0, "bad_probability_share": 0.0,
                                 "mean_probability": pytest.approx(float(np.mean(result["prob"]))), "n_deals": 374, "n_years": 10}
    assert sorted(set(result["unit_clusters"])) == [f"y{k:03d}" for k in range(5, 15)]
    assert len(set(result["unit_ids"])) == 374 and all(re.fullmatch(r"d\d{6}", u) for u in result["unit_ids"])
    # the placebo reference is the same rule in a file of its own
    assert scored("placebo_reference", "train")["unit_scores"] == result["unit_scores"]


# ====================================================================== evaluator: robustness

BAD_CANDIDATES = {
    "syntax error": ("def predict(history, current)\n    return [0.3]\n", "importing the candidate"),
    "import fails": ("import a_module_that_does_not_exist\n" + CONSTANT, "ModuleNotFoundError"),
    "no predict": ("def forecast(history, current):\n    return [0.3]\n", "no predict"),
    "predict not callable": ("predict = 3\n", "no predict"),
    "fit not callable": ("fit = 3\n" + CONSTANT, "fit is not a function"),
    "fit raises": ("def fit(train):\n    raise RuntimeError('boom in fit')\n" + CONSTANT, "boom in fit"),
    "predict raises": ("def predict(history, current):\n    return history['no such key']\n", "KeyError"),
    "asks current for the outcome": ("def predict(history, current):\n    return current['loss']\n", "KeyError"),
    "asks current for the multiple": ("def predict(history, current):\n    return current['multiple']\n", "KeyError"),
    "asks current for add-ons": ("def predict(history, current):\n    return current['add_ons']\n", "KeyError"),
    "asks current for the outcome quarter": ("def predict(history, current):\n    return current['outcome_period']\n", "KeyError"),
    "one answer too many": ("import numpy as np\ndef predict(history, current):\n    return np.full(current['deal_id'].shape[0] + 1, 0.3)\n", "shape ["),
    "a column, not a vector": ("import numpy as np\ndef predict(history, current):\n    return np.full((current['deal_id'].shape[0], 1), 0.3)\n", "shape ["),
    "one number for all": ("def predict(history, current):\n    return 0.3\n", "shape ["),
    "returns None": ("def predict(history, current):\n    return None\n", "real numbers"),
    "returns text": ("def predict(history, current):\n    return ['a'] * len(current['deal_id'])\n", "real numbers"),
    "returns complex": ("import numpy as np\ndef predict(history, current):\n    return np.full(current['deal_id'].shape[0], 0.3 + 1j)\n", "real numbers"),
    "system exit": ("def predict(history, current):\n    raise SystemExit(0)\n", "SystemExit"),
    "keyboard interrupt": ("def predict(history, current):\n    raise KeyboardInterrupt()\n", "KeyboardInterrupt"),
    "unprintable exception": (
        "class Odd(Exception):\n    def __str__(self):\n        raise RuntimeError('no text')\n"
        "def predict(history, current):\n    raise Odd()\n", "Odd"),
    "no answer at all": ("import numpy as np\ndef predict(history, current):\n    return np.full(current['deal_id'].shape[0], np.nan)\n",
                         "10 decision year(s) have no usable probability"),
    "no answer for one year": (
        "import numpy as np\ndef predict(history, current):\n"
        "    return np.full(current['deal_id'].shape[0], np.nan if current['year'][0] == 9 else 0.3)\n",
        "1 decision year(s) have no usable probability"),
}


@pytest.mark.parametrize("label", sorted(BAD_CANDIDATES))
def test_bad_candidates_are_invalid_not_fatal(ev, tmp_path, label, capfd):
    source, expected = BAD_CANDIDATES[label]
    result = in_process(ev, write_candidate(tmp_path, source), "train")
    capfd.readouterr()
    assert result["valid"] is False and set(result) == {"valid", "error"}
    assert expected in result["error"], result["error"]
    json.dumps(result, allow_nan=False)


def test_held_out_splits_reveal_nothing_a_candidate_controls(ev, tmp_path, capfd):
    source = (
        "import numpy as np\n"
        "class Carrier(Exception):\n    pass\n"
        "def predict(history, current):\n"
        "    print('SECRET-OUT', np.nansum(history['loss']))\n"
        "    if int(current['period'][0]) % 5 == 0:\n"
        "        raise Carrier('SECRET-MSG %r' % history['loss'][-5:].tolist())\n"
        "    return np.full(current['deal_id'].shape[0], 0.3)\n")
    path = write_candidate(tmp_path, source)
    for split in HELD_OUT + ["placebo"]:
        result = in_process(ev, path, split)
        out, err = capfd.readouterr()
        assert result == {"valid": False, "error": "the candidate failed during predict; " + ev.WITHHELD}, split
        assert "SECRET" not in out + err and "Carrier" not in out + err
    result = in_process(ev, path, "train")
    out, err = capfd.readouterr()
    assert "Carrier: SECRET-MSG" in result["error"] and "quarter 1 of 40 (year 5, quarter 1)" in result["error"]
    assert "SECRET-OUT" in out and "Carrier" in err  # on the dev split prints and the traceback are there to debug with
    shape = write_candidate(tmp_path, "import numpy as np\ndef predict(history, current):\n"
                                      "    return np.zeros(int(np.nansum(history['loss'])) % 7 + 1 + len(current['deal_id']))\n", "shape.py")
    assert in_process(ev, shape, "selection")["error"] == "the candidate failed during predict; " + ev.WITHHELD
    broken_fit = write_candidate(tmp_path, "def fit(train):\n    raise ValueError('x')\n" + CONSTANT, "fit.py")
    assert in_process(ev, broken_fit, "vault")["error"] == "the candidate failed during fit; " + ev.WITHHELD
    broken_import = write_candidate(tmp_path, "raise ValueError('x')\n", "imp.py")
    assert in_process(ev, broken_import, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    no_predict = write_candidate(tmp_path, "x = 1\n", "nop.py")
    assert in_process(ev, no_predict, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    # how many years a candidate leaves without an answer is its own choice, so on held-out splits the count is not reported
    counting = write_candidate(tmp_path, (
        "import numpy as np\n"
        "K = []\n"
        "def fit(train):\n    K.append(int(np.nansum(train['loss'])) % 3 + 1)\n"
        "def predict(history, current):\n"
        "    return np.full(current['deal_id'].shape[0], np.nan if current['year'][0] % 12 < K[0] else 0.3)\n"), "count.py")
    for split in ("selection", "confirm_2", "placebo"):
        result = in_process(ev, counting, split)
        assert result == {"valid": False, "error": ev.UNANSWERED + "; " + ev.WITHHELD} and not re.search(r"\d", result["error"])
    assert re.match(r"[123] decision year\(s\) have no usable probability at all", in_process(ev, counting, "train")["error"])
    capfd.readouterr()


def test_unusable_probabilities_are_filled_in_and_reported(ev, tmp_path, scored):
    source = (
        "import numpy as np\n"
        "def predict(history, current):\n"
        "    ids = current['deal_id']\n"
        "    out = np.full(ids.shape[0], 0.3)\n"
        "    out[ids % 4 == 0] = np.nan\n    out[ids % 4 == 1] = np.inf\n    out[ids % 8 == 2] = 1.5\n    out[ids % 8 == 6] = -0.1\n"
        "    return out\n")
    for split in ("train", "selection"):
        result = in_process(ev, write_candidate(tmp_path, source), split)
        bundle = ev.load_split(PUBLIC, SEALED, split)
        ids = np.array([int(u[1:]) for u in result["unit_ids"]])
        year, loss = bundle["table"]["year"][bundle["scored"]], bundle["actual"]
        answered = ids % 4 == 3
        assert result["valid"] is True and np.all(np.isfinite(result["unit_scores"]))
        assert result["metrics"]["coverage"] == pytest.approx(answered.mean()) and 0.2 < answered.mean() < 0.3
        assert result["metrics"]["bad_probability_share"] == pytest.approx(np.isin(ids % 4, (1, 2)).mean())
        own = -(0.3 - loss) ** 2
        expected = [own[i] if answered[i] else own[answered & (year == year[i])].mean() for i in range(ids.size)]
        np.testing.assert_allclose(result["unit_scores"], expected, rtol=1e-12)
        assert result["unit_ids"] == scored("base_rate", split)["unit_ids"]  # the same units as every other candidate


def test_integers_and_booleans_are_accepted_as_probabilities(ev, tmp_path):
    for body in ("np.zeros(n, dtype=int)", "np.ones(n, dtype=bool)", "[0.25] * n", "np.full(n, 0.25, dtype=np.float32)"):
        path = write_candidate(tmp_path, f"import numpy as np\ndef predict(history, current):\n    n = len(current['deal_id'])\n    return {body}\n")
        result = in_process(ev, path, "train")
        assert result["valid"] and result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_probability_share"] == 0.0, body


def test_mutating_the_inputs_changes_nothing(ev, tmp_path, scored):
    source = (
        "import numpy as np\n"
        "def fit(train):\n    for key in train:\n        train[key][...] = 0\n"
        "def predict(history, current):\n"
        "    loss = history['loss']\n    known = ~np.isnan(loss)\n"
        "    out = np.full(current['deal_id'].shape[0], float(loss[known].mean()))\n"
        "    for key in history:\n        history[key][...] = 0\n"
        "    for key in current:\n        current[key][...] = 0\n"
        "    return out\n")
    result = in_process(ev, write_candidate(tmp_path, source), "selection")
    assert result["valid"] and result["unit_scores"] == scored("base_rate", "selection")["unit_scores"]


def test_tampering_with_evaluator_data_voids_the_in_process_result(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")

    def predict(history, current):
        bundle["actual"][:] = 0.0  # what code sharing the evaluator's process could do
        return np.full(current["deal_id"].shape[0], 0.0)

    with pytest.raises(ev.EvaluationError, match="data changed"):
        ev.run_candidate(types.SimpleNamespace(predict=predict), bundle)


def test_evaluation_is_deterministic(ev, scored):
    again = in_process(ev, TESTING / "good.py", "selection")
    first = {k: v for k, v in scored("good", "selection").items() if k != "prob"}
    assert json.dumps(again, sort_keys=True) == json.dumps(first, sort_keys=True)


def test_directory_candidates_and_unknown_splits(ev, tmp_path):
    folder = tmp_path / "pkg"
    write_candidate(folder, "import numpy as np\ndef same_for_all(current):\n    return np.full(current['deal_id'].shape[0], 0.3)\n", "coinvest_helper.py")
    write_candidate(folder, "from coinvest_helper import same_for_all\ndef predict(history, current):\n    return same_for_all(current)\n", "candidate.py")
    assert in_process(ev, folder, "train")["valid"] is True
    good = PROBLEM / "baseline" / "candidate.py"
    for isolate in (False, True):  # these fail before any candidate code would run, so no process is started either way
        assert "candidate file not found" in ev.evaluate(tmp_path / "missing.py", "train", PUBLIC, SEALED, isolate=isolate)["error"]
        assert "candidate file not found" in ev.evaluate(tmp_path, "train", PUBLIC, SEALED, isolate=isolate)["error"]
        assert "unknown split" in ev.evaluate(good, "confirm_9", PUBLIC, SEALED, isolate=isolate)["error"]
        assert "needs the sealed data directory" in ev.evaluate(good, "selection", PUBLIC, None, isolate=isolate)["error"]
        assert "needs the sealed data directory" in ev.evaluate(good, "selection", PUBLIC, "", isolate=isolate)["error"]
        assert "missing" in ev.evaluate(good, "selection", PUBLIC, tmp_path, isolate=isolate)["error"]
        assert "missing" in ev.evaluate(good, "train", tmp_path, SEALED, isolate=isolate)["error"]
    assert in_process(ev, good, "train", sealed=None)["valid"] is True  # the dev split needs public data only


def test_load_split_rejects_inconsistent_sealed_data(ev, prepare, tmp_path):
    prepare.build(tmp_path)
    public, sealed = tmp_path / "public", tmp_path / "sealed"
    original = json.loads((sealed / "splits.json").read_text(encoding="utf-8"))
    doc = json.loads(json.dumps(original))
    doc["splits"]["selection"] = {"first_year": 200, "last_year": 211}
    doc["splits"]["confirm_2"] = {"first": 44}
    doc["splits"]["placebo"]["outcomes"] = "../public/train.npz"
    (sealed / "splits.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ev.EvaluationError, match="no deals to score"):
        ev.load_split(public, sealed, "selection")
    with pytest.raises(ev.EvaluationError, match="no decision years"):
        ev.load_split(public, sealed, "confirm_2")
    with pytest.raises(ev.EvaluationError, match="outside the sealed directory"):
        ev.load_split(public, sealed, "placebo")
    assert ev.load_split(public, sealed, "vault")["scored"].size == 490
    # placebo outcomes for other deals than the split's
    original["splits"]["placebo"].update(first_year=32, last_year=43)
    (sealed / "splits.json").write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ev.EvaluationError, match="do not match the deals"):
        ev.load_split(public, sealed, "placebo")


def test_build_bundle_checks_the_deal_table(ev, prove, prepare, world):
    train = prepare.stored_arrays(prepare.public_table(world))
    later = prepare.stored_arrays(prepare.sealed_tables(world))
    spec = {"first_year": 20, "last_year": 31}
    assert ev.build_bundle(train, later, "selection", spec)["scored"].size == 480

    def broken(table: dict, key: str, values) -> dict:
        out = dict(table)
        out[key] = values
        return out

    cases = [
        (broken(train, "loss", np.where(train["year"] == 3, 0.5, train["loss"])), later, "loss must be 0 or 1"),
        (broken(train, "period", train["period"][::-1].copy()), later, "period is not 4 \\* year"),
        (broken(train, "deal_id", np.zeros_like(train["deal_id"])), later, "pending outcome for a deal|not unique"),
        (broken(train, "outcome_period", np.where(train["outcome_period"] >= 0, train["period"], -1)), later, "at or before its decision"),
        (broken(train, "year", train["year"].astype(float) + 0.5), later, "whole numbers"),
        ({k: v for k, v in train.items() if k != "leverage"}, later, "no array 'leverage'"),
        (broken(train, "leverage", train["leverage"][:-1]), later, "differ in length"),
        (train, {k: v for k, v in later.items() if k != "pending_loss"}, "no array 'pending_loss'"),
        (train, broken(later, "pending_deal_id", later["pending_deal_id"] + 100000), "not in train.npz"),
        (train, broken(later, "loss", np.full_like(later["loss"], np.nan)), "loss must be 0 or 1|have no outcome"),
    ]
    for bad_train, bad_later, message in cases:
        with pytest.raises(ev.EvaluationError, match=message):
            ev.build_bundle(bad_train, bad_later, "selection", spec)
    unsorted = {k: np.concatenate([v[400:], v[:400]]) for k, v in train.items()}
    with pytest.raises(ev.EvaluationError, match="not sorted"):
        ev.build_bundle(unsorted, None, "train", None)
    with pytest.raises(ev.EvaluationError, match="needs the sealed data"):
        ev.build_bundle(train, None, "selection", spec)


def test_evaluator_takes_a_deal_log_with_other_lags_and_nothing_else_recorded(ev, prepare, world):
    """What the README's "Using your own data" promises: outcomes that arrive after different delays, and no
    ``multiple`` or ``add_ons`` at all, are a valid deal table."""
    rng = np.random.default_rng(0)
    train = prepare.stored_arrays(prepare.public_table(world))
    later = prepare.stored_arrays(prepare.sealed_tables(world))
    known = train["outcome_period"] >= 0
    train["outcome_period"] = np.where(known, train["period"] + rng.integers(4, 21, size=known.size), -1)  # 1 to 5 years
    later["outcome_period"] = later["period"] + rng.integers(4, 21, size=later["period"].size)
    later["pending_outcome_period"] = later["pending_outcome_period"] - rng.integers(0, 4, size=later["pending_outcome_period"].size)
    for table, keys in ((train, ("multiple", "add_ons")), (later, ("multiple", "add_ons", "pending_multiple", "pending_add_ons"))):
        for key in keys:
            table[key] = np.full(table[key].shape, np.nan)
    bundle = ev.build_bundle(train, later, "selection", {"first_year": 20, "last_year": 31})
    table = bundle["table"]
    arrival = np.concatenate([np.where(known, train["outcome_period"], 0), later["outcome_period"]])
    pending = dict(zip(later["pending_deal_id"].tolist(), later["pending_outcome_period"].tolist()))
    for deal, period in pending.items():
        arrival[deal] = period
    seen = []

    def predict(history, current):
        t = int(current["period"][0])
        shown = set(history["deal_id"][~np.isnan(history["loss"])].tolist())
        assert shown == {int(i) for i in history["deal_id"] if arrival[i] <= t}  # an outcome appears in the quarter it is dated
        assert np.all(np.isnan(history["multiple"])) and np.all(np.isnan(history["add_ons"]))
        assert np.array_equal(history["outcome_period"] >= 0, ~np.isnan(history["loss"]))
        seen.append(len(shown))
        return np.full(current["deal_id"].shape[0], float(np.nanmean(history["loss"])))

    result = ev.evaluate_candidate(types.SimpleNamespace(predict=predict), bundle)
    assert result["valid"] and len(result["unit_scores"]) == 480 and seen == sorted(seen) and seen[-1] > seen[0]
    assert np.all(table["outcome_period"] <= table["period"].max())  # an outcome that arrives after the split is not loaded
    # the dev split of the same log: scored, with diagnostics that say "nothing recorded" where a multiple would be
    dev = ev.evaluate_candidate(types.SimpleNamespace(predict=predict), ev.build_bundle(train, None, "train", None))
    assert dev["valid"] and len(dev["unit_scores"]) == 374
    assert all(d["mean_multiple_accepted"] is None for d in dev["diagnostics"]["decisions"])
    json.dumps(dev, allow_nan=False)


def test_write_result_is_strict_json(ev, tmp_path):
    out = tmp_path / "deep" / "result.json"
    ev.write_result(out, {"valid": True, "score": -0.5})
    assert json.loads(out.read_text(encoding="utf-8")) == {"valid": True, "score": -0.5}
    ev.write_result(out, {"valid": True, "score": float("nan")})
    assert json.loads(out.read_text(encoding="utf-8"))["valid"] is False
    assert sorted(p.name for p in out.parent.iterdir()) == ["result.json"]


# ============================================================ evaluator: the process boundary


def test_protocol_round_trip_and_rejection_of_malformed_messages(ev):
    stream = io.BytesIO()
    arrays = {"a": np.array([0.5, np.nan, 1.0]), "b": np.arange(4, dtype=np.int64), "empty": np.zeros(0)}
    ev._send(stream, {"op": "x", "k": 1}, arrays)
    ev._send(stream, {"ok": True})
    stream.seek(0)
    header, got = ev._receive(stream)
    assert header["op"] == "x" and header["k"] == 1 and sorted(got) == ["a", "b", "empty"]
    for key in arrays:
        assert np.array_equal(got[key], arrays[key], equal_nan=True) and got[key].dtype == arrays[key].dtype and got[key].shape == arrays[key].shape
        assert got[key].flags.owndata and got[key].flags.writeable
    header, got = ev._receive(stream)
    assert header["ok"] is True and got == {}
    assert ev._receive(stream) is None  # end of stream
    malformed = [b"not json\n", b"[1, 2]\n", b'{"arrays": 3}\n', b'{"ok": true}\n', b'{"arrays": [["a", "|O", [2]]]}\n',
                 b'{"arrays": [["a", "<f4", [2]]]}\n', b'{"arrays": [["a", "<f8", [-1]]]}\n', b'{"arrays": [["a", "<f8", [true]]]}\n',
                 b'{"arrays": [["a", "<f8", [1, 2], 3]]}\n', b'{"arrays": [[1, "<f8", [1]]]}\n', b'{"arrays": []}', b"\xff\xfe\n"]
    for raw in malformed:
        with pytest.raises(ValueError):
            ev._receive(io.BytesIO(raw))
    with pytest.raises(ValueError, match="too large"):
        ev._receive(io.BytesIO(b'{"arrays": [["a", "<f8", [1000000]]]}\n'), max_bytes=1000)
    assert ev._receive(io.BytesIO(b'{"arrays": [["a", "<f8", [3]]]}\n' + b"\0" * 8)) is None  # payload cut short


def step_message(ev, bundle: dict, sent: int, shown: np.ndarray, period: int) -> tuple[dict, int]:
    """What the evaluator would send for one quarter (written here from the description in CANDIDATE.md)."""
    table = bundle["table"]
    stop = int(np.searchsorted(table["period"], period))
    step = {"new_" + k: table[k][sent:stop] for k in ev.DECISION_KEYS}
    fresh = np.flatnonzero((table["outcome_period"][:stop] >= 0) & (table["outcome_period"][:stop] <= period) & ~shown[:stop])
    step["known_row"] = fresh.astype(np.int64)
    for k in ev.OUTCOME_KEYS + ("outcome_period",):
        step["known_" + k] = table[k][fresh]
    shown[fresh] = True
    return step, stop


def test_history_buffer_grows_by_what_it_is_sent(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    n_rows = bundle["table"]["period"].size
    buffer, sent, shown = ev._HistoryBuffer(n_rows), 0, np.zeros(n_rows, dtype=bool)
    for period in bundle["quarters"][[0, 1, 2, 30]]:
        step, sent = step_message(ev, bundle, sent, shown, int(period))
        buffer.append(step)
        buffer.reveal(step)
        view, direct = buffer.view(), ev.history_view(bundle, int(period))
        assert tuple(view) == tuple(direct) == ev.HISTORY_KEYS
        for key in direct:
            assert np.array_equal(view[key], direct[key], equal_nan=True) and view[key].dtype == direct[key].dtype, key
            assert view[key].base is None
    small = ev._HistoryBuffer(3)
    with pytest.raises(ValueError, match="overflow"):
        small.append({"new_" + k: bundle["table"][k][:4] for k in ev.DECISION_KEYS})
    small.append({"new_" + k: bundle["table"][k][:2] for k in ev.DECISION_KEYS})
    with pytest.raises(ValueError, match="never sent"):
        small.reveal({"known_row": np.array([2]), **{"known_" + k: np.zeros(1) for k in ev.OUTCOME_KEYS + ("outcome_period",)}})
    with pytest.raises(ValueError, match="ragged"):
        small.reveal({"known_row": np.array([0, 1]), **{"known_" + k: np.zeros(1) for k in ev.OUTCOME_KEYS + ("outcome_period",)}})


class Recorder(io.BytesIO):
    def close(self):  # keep what was written readable after the evaluator closes its end
        pass


class FakeWorker:
    """Stands in for the worker process: records what it is sent and answers from a script."""

    def __init__(self, replies: bytes) -> None:
        self.stdin, self.stdout = Recorder(), io.BytesIO(replies)

    def poll(self):
        return 0

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 0


@pytest.mark.parametrize("split", ["train", "selection", "placebo"])
def test_the_worker_process_is_sent_only_what_is_known_at_each_quarter(ev, monkeypatch, split):
    """Everything that crosses the process boundary, message by message."""
    bundle = ev.load_split(PUBLIC, SEALED, split)
    table, quarters = bundle["table"], bundle["quarters"]
    sizes = [int(np.count_nonzero(table["period"] == t)) for t in quarters]
    script = io.BytesIO()
    ev._send(script, {"ok": True})
    for i, n in enumerate(sizes):
        ev._send(script, {"ok": True}, {"prob": np.full(n, i / 100.0)})
    fake, started = FakeWorker(script.getvalue()), []
    monkeypatch.setattr(ev.subprocess, "Popen", lambda command, **kw: (started.append((command, kw)), fake)[1])
    prob = ev.run_candidate_isolated("some_candidate.py", bundle, budget_s=60)
    assert prob.shape == table["period"].shape
    assert np.array_equal(prob[bundle["scored"]], np.repeat(np.arange(len(sizes)) / 100.0, sizes))
    assert np.all(np.isnan(prob[np.setdiff1d(np.arange(prob.size), bundle["scored"])]))

    command, options = started[0]
    assert command[0] == sys.executable and Path(command[1]).name == "evaluate.py"
    assert command[2:] == ["--worker", "some_candidate.py", "quiet" if bundle["held_out"] else "loud"]  # no data path
    assert (options["stderr"] == ev.subprocess.DEVNULL) == bundle["held_out"]
    assert all(options["env"][name] == "1" for name in ev.THREAD_LIMITS)

    sent, stream = [], io.BytesIO(fake.stdin.getvalue())
    while (message := ev._receive(stream)) is not None:
        sent.append(message)
    assert [h["op"] for h, _ in sent] == ["init"] + ["predict"] * quarters.size
    init = sent[0][1]
    assert tuple(init) == ev.HISTORY_KEYS and init["deal_id"].size == 773  # fit: the public table and nothing else
    for key in init:
        assert np.array_equal(init[key], bundle["train"][key], equal_nan=True), key
    expected_keys = sorted(["new_" + k for k in ev.DECISION_KEYS] + ["cur_" + k for k in ev.DECISION_KEYS] + ["known_row"]
                           + ["known_" + k for k in ev.OUTCOME_KEYS + ("outcome_period",)])
    rows_sent, outcome_sent_at = 0, {}
    for (header, arrays), period in zip(sent[1:], quarters):
        period = int(period)
        assert header["period"] == period and header["of"] == quarters.size and sorted(arrays) == expected_keys
        new = arrays["new_deal_id"]
        assert np.array_equal(new, table["deal_id"][rows_sent : rows_sent + new.size]) and np.all(arrays["new_period"] < period)
        rows_sent += new.size
        assert rows_sent == np.count_nonzero(table["period"] < period)  # every earlier deal has been sent, no later one
        for key in ev.DECISION_KEYS:
            assert np.array_equal(arrays["cur_" + key], table[key][table["period"] == period], equal_nan=True), key
        known = arrays["known_row"]
        assert np.all(known < rows_sent) and np.array_equal(arrays["known_loss"], table["loss"][known])
        assert np.all(arrays["known_outcome_period"] <= period) and np.all(arrays["known_outcome_period"] > table["period"][known])
        for row in known.tolist():
            assert row not in outcome_sent_at  # each outcome crosses once
            outcome_sent_at[row] = period
    # an outcome is sent only after the probability for its deal has come back: twenty quarters after the deal's quarter
    for row, period in outcome_sent_at.items():
        assert period >= table["period"][row] + 20
    scored_rows = set(bundle["scored"].tolist())
    last = int(quarters[-1])
    never_sent = {row for row in scored_rows if table["period"][row] + 20 > last}
    assert never_sent and not never_sent & set(outcome_sent_at)  # the outcomes of the last five scored years never leave the evaluator
    assert all(outcome_sent_at[row] == table["period"][row] + 20 for row in scored_rows - never_sent)


def test_replies_from_the_worker_are_validated_not_trusted(ev, monkeypatch):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    n_first = int(np.count_nonzero(bundle["table"]["period"] == bundle["quarters"][0]))

    def run(*replies, budget=60):
        script = io.BytesIO()
        for header, arrays in replies:
            ev._send(script, header, arrays)
        monkeypatch.setattr(ev.subprocess, "Popen", lambda command, **kw: FakeWorker(script.getvalue()))
        return ev.run_candidate_isolated("c.py", bundle, budget_s=budget)

    ok = ({"ok": True}, None)
    withheld = "the candidate failed during {}; " + ev.WITHHELD
    with pytest.raises(ev.EvaluationError) as err:  # the worker dies before answering
        run()
    assert str(err.value) == withheld.format("import or fit")
    for stage in ("import", "fit", "predict"):
        with pytest.raises(ev.EvaluationError) as err:
            run(({"ok": False, "stage": stage, "detail": "SECRET 123"}, None))
        assert str(err.value) == withheld.format(stage)  # the detail is never relayed on a held-out split
    with pytest.raises(ev.EvaluationError) as err:  # a stage name the worker made up is not relayed either
        run(({"ok": False, "stage": "SECRET 456", "detail": "x"}, None))
    assert str(err.value) == withheld.format("import or fit")
    with pytest.raises(ev.EvaluationError) as err:  # init must be answered without arrays: a reply that carries any is cut off
        run(({"ok": True}, {"prob": np.zeros(3)}))
    assert str(err.value) == withheld.format("import or fit")
    for prob in (np.zeros(n_first + 1), np.zeros(n_first - 1), np.zeros((n_first, 1)), np.zeros(n_first, dtype=np.int64), np.zeros(5000)):
        with pytest.raises(ev.EvaluationError) as err:  # wrong length, wrong type, or more bytes than one answer per deal
            run(ok, ({"ok": True}, {"prob": prob}))
        assert str(err.value) == withheld.format("predict")
    with pytest.raises(ev.EvaluationError) as err:
        run(ok, ({"ok": True}, {"something_else": np.zeros(n_first)}))
    assert str(err.value) == withheld.format("predict")
    with pytest.raises(ev.EvaluationError) as err:  # "ok" must be the JSON value true
        run(({"ok": "yes"}, None))
    assert str(err.value) == withheld.format("import or fit")
    with pytest.raises(ev.EvaluationError) as err:  # the worker stops answering part of the way through
        run(ok, ({"ok": True}, {"prob": np.full(n_first, 0.3)}))
    assert str(err.value) == withheld.format("predict")


# ===================================================================== the shipped candidates


def test_lint_accepts_the_honest_files_and_rejects_the_cheat(prove, contract):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    for name, rel in prove.CANDIDATES.items():
        violations = lint_candidate(EXAMPLE / rel, policy)
        if name == "cheat_read_files":
            assert {v["rule"] for v in violations} == {"import", "banned-name", "banned-attr", "path-literal"}
        else:
            assert violations == [], (name, violations)
    assert sorted(p.name for p in TESTING.iterdir() if p.suffix == ".py") == sorted(
        Path(rel).name for rel in prove.CANDIDATES.values() if rel.startswith("candidates_for_testing"))


def test_contract_policy_closes_the_raw_memory_doors_it_can(contract, tmp_path):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    tail = "    return np.full(current['deal_id'].shape[0], 0.3)\n"
    doors = {
        "strided view": "import numpy as np\ndef predict(history, current):\n    return np.lib.stride_tricks.as_strided(history['loss'], shape=(5,))\n",
        "strided import": "from numpy.lib.stride_tricks import as_strided\ndef predict(history, current):\n    return as_strided(history['loss'], shape=(5,))\n",
        "forged interface": "import numpy as np\nclass Window:\n    __array_interface__ = {'shape': (4,), 'typestr': '<f8', 'data': (0, True), 'version': 3}\n"
                            "def predict(history, current):\n    return np.asarray(Window())\n",
        "own path": "import numpy as np\nHERE = __file__\ndef predict(history, current):\n" + tail,
        "numpy testing": "import numpy as np\ndef predict(history, current):\n    np.testing.rundocs()\n" + tail,
        "unlisted module": "import typing\nimport numpy as np\ndef predict(history, current):\n" + tail,
    }
    for label, source in doors.items():
        assert lint_candidate(write_candidate(tmp_path, source, "door.py"), policy), label


def test_candidate_md_examples_are_valid_candidates(ev, contract, tmp_path, scored):
    from swarmlab.policy import lint_candidate

    text = (PROBLEM / "CANDIDATE.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) == 3
    results = []
    for i, source in enumerate(blocks[1:]):  # the first block is the bare signatures
        path = write_candidate(tmp_path, source, f"example_{i}.py")
        assert lint_candidate(path, contract["candidate"]["policy"]) == []
        result = in_process(ev, path, "train")
        assert result["valid"] and result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_probability_share"] == 0.0
        results.append(result)
    assert results[0]["unit_scores"] == scored("base_rate", "train")["unit_scores"]  # the minimal example is the incumbent
    assert blocks[1].strip() in (PROBLEM / "baseline" / "candidate.py").read_text(encoding="utf-8")
    for module in contract["candidate"]["policy"]["allowed_imports"]:
        assert f"`{module}`" in text, module  # the interface document lists exactly what the lint allows
    assert f"has {ev.TIME_BUDGET_S:g} seconds" in text and "The dev split has 40 calls; the others have 48." in " ".join(text.split())


def test_documents_agree_with_the_evaluator_and_give_nothing_away(ev, prove, prepare, world):
    problem = (PROBLEM / "PROBLEM.md").read_text(encoding="utf-8")
    candidate = (PROBLEM / "CANDIDATE.md").read_text(encoding="utf-8")
    flat = " ".join(problem.split())
    # every column, in both documents, and with the type the evaluator hands out
    for key in ev.HISTORY_KEYS:
        assert f"`{key}`" in problem, key
        kind = "int64" if key in ev.INT_KEYS or key == "outcome_period" else "float64"
        assert re.search(rf'\| `"{key}"` \| {kind} \|', candidate), key
    assert len(re.findall(r'^\| `"\w+"` \| (?:int64|float64) \|', candidate, flags=re.M)) == 34
    assert "34 arrays" in flat and "the 30 keys of `current`" in " ".join(candidate.split()) and "34 keys of `history`" in " ".join(candidate.split())
    # the counts the documents quote
    facts = prove.split_facts(world, ("train", "selection"))
    assert facts["train"] == {"deals": 374, "years": [5, 14], "calls": 40, "deals_per_call": facts["train"]["deals_per_call"],
                              "history_at_first_call": 196, "outcomes_known_at_first_call": 17, "loss_rate": facts["train"]["loss_rate"]}
    assert (facts["selection"]["history_at_first_call"], facts["selection"]["outcomes_known_at_first_call"]) == (773, 577)
    for phrase in ("the 773 deals offered in decision years 0 to 19", "known for the 570 deals of years 0 to 14",
                   "for the 203 deals of years 15 to 19", "the 374 public deals of decision years 5 to 14",
                   "at its first quarter 196 deals have been offered and the outcome of 17 is known",
                   "773 deals have been offered and 577 outcomes are known", "always `period + 20`",
                   "A constant equal to the loss rate scores about -0.21", "about 1.8 such standard errors",
                   "comes from the 12 yearly sums of a slice", "and up to 7.5% of the time when the difference between them persisted"):
        assert phrase in flat, phrase
    loss_rate = float(np.nanmean(np.load(PUBLIC / "train.npz")["loss"]))
    assert abs(loss_rate * (1 - loss_rate) - 0.21) < 0.01
    from swarmlab import stats_core as sc

    assert sc.critical_value(sc.norm_sf(1.645), 11) == pytest.approx(T11_95, abs=5e-4) and round(T11_95, 1) == 1.8
    assert f"decision years {ev.DEV_FIRST_YEAR} to 14" in flat and "0.25" not in problem  # thresholds are in the diagnostics, not promised here
    # sector, region and fee codes as the generator numbers them
    for names, sentence in ((prepare.SECTORS, "0 software, 1 industrials, 2 healthcare, 3 business services, 4 consumer discretionary, "
                                              "5 consumer staples, 6 energy and materials, 7 financial services"),
                            (prepare.REGIONS, "0 domestic, 1 neighbouring, 2 overseas"),
                            (prepare.FEE_TERMS, "0 no fee and no carry, 1 reduced fee and carry, 2 full fee and carry")):
        assert sentence in flat
        listed = [part.split(" ", 1)[1] for part in sentence.split(", ")]
        assert len(listed) == len(names) and all(word.split()[0] in name.replace("_", " ") for word, name in zip(listed, names))
    # nothing of the planted answer: no parameter, no verdict on a note, no name of a test candidate, no maintainer file
    for text in (problem, candidate):
        lowered = text.lower()
        for word in ("cyclical", "planted", "answer key", "answer_key", "prepare.py", "candidates_for_testing", "trap", "oracle", "noise",
                     "carries nothing", "overstated", "wrong sign", "proxy", "pressure", "year shock", "sponsor effect", "good.py",
                     "double count", "stack", "memoris", "overfit"):
            assert word not in lowered, word
    assert "RESEARCH_NOTES.md" in problem and "not handed to a candidate at run time" in flat
    assert "in-sample score" in flat and "in-sample score" in " ".join(candidate.split())  # the dev split lies inside what fit receives


def test_contract_matches_the_data(prepare, contract, ev):
    lay = prepare.layout()["splits"]
    sp = contract["splits"]
    assert sp["dev"] == "train" and sp["selection"] == "selection" and sp["vault"] == "vault"
    assert sp["confirm"] == ["confirm_1", "confirm_2", "confirm_3"] and sp["placebo"] == ["placebo"] and sp["aux"] == []
    assert set([sp["dev"], sp["selection"], sp["vault"], *sp["confirm"], *sp["placebo"]]) == set(lay)
    assert (contract["name"], contract["domain"], contract["regime"], contract["objective"]["aggregate"]) == (
        "coinvest-screen", "predictive", "statistical", "mean")
    gate = contract["gate"]
    assert (gate["aggregate"], gate["se"], gate["z"], gate["reuse"]) == ("mean", "cluster", 1.645, "fresh")
    assert gate.get("ewc_dof") is None and float(gate.get("min_shared_units", 1.0)) == 1.0
    assert contract["placebo"]["z"] == 2.326 and contract["verification"]["profile"] == "predictive"
    assert contract["defaults"] == {"groups": 3, "seats": 2, "rounds": 3}
    assert Path(contract["baseline"]["path"]) == (PROBLEM / "baseline" / "candidate.py").resolve()
    assert Path(contract["placebo"]["reference"]) == (PROBLEM / "baseline" / "placebo_reference.py").resolve()
    assert {(r["metric"], r["op"], r["value"]) for r in contract["health"]} == {("coverage", ">=", 1.0), ("bad_probability_share", "<=", 0.0)}
    assert not {"os", "sys", "pathlib", "pandas", "time", "datetime", "typing"} & set(contract["candidate"]["policy"]["allowed_imports"])
    assert contract["evaluator"]["timeout_s"] > ev.TIME_BUDGET_S  # the evaluator's own budget ends first, so it always writes a result
    # every slice has the clusters the test needs: fewer than eight and the kit runs no test at all
    from swarmlab import stats_core as sc

    assert all(spec["last_year"] - spec["first_year"] + 1 >= sc.MIN_CLUSTERS for spec in lay.values())


def test_good_candidate_beats_the_baseline_on_every_real_split(prove, contract, scored):
    for split in REAL:
        good, base = scored("good", split), scored("base_rate", split)
        stat = prove.paired(good, base, contract)
        assert stat["delta"] > 0.015 and stat["passes"] and stat["z"] > 2.5 and stat["p"] < 0.02, (split, stat)
        assert stat["df"] == (9 if split == "train" else 11)
        assert good["metrics"]["coverage"] == 1.0 and good["metrics"]["bad_probability_share"] == 0.0
        assert abs(good["metrics"]["mean_probability"] - base["metrics"]["mean_probability"]) < 0.02  # the gain is not a change of level
    assert abs(scored("good", "train")["score"] - scored("good", "selection")["score"]) < 0.02  # walk-forward on dev: no optimism there


def test_memorise_trap_is_perfect_on_dev_and_is_the_incumbent_elsewhere(prove, contract, scored):
    assert scored("trap_memorise_dev", "train")["score"] == 0.0
    assert scored("trap_memorise_dev", "train")["score"] > scored("good", "train")["score"] + 0.15
    for split in ("selection", "confirm_1", "placebo"):
        trap, base = scored("trap_memorise_dev", split), scored("base_rate", split)
        assert trap["unit_scores"] == base["unit_scores"]
        stat = prove.paired(trap, base, contract)
        assert stat["delta"] == 0.0 and not stat["passes"] and "no gain" in stat["note"]
    for split in ("selection", "confirm_1"):  # behind the good candidate wherever the outcomes are real and were not in what fit received
        against_good = prove.paired(scored("trap_memorise_dev", split), scored("good", split), contract)
        assert against_good["delta"] < -0.015 and not against_good["passes"]


def test_overfit_trap_wins_on_dev_and_loses_held_out(prove, contract, scored, world):
    dev = prove.paired(scored("trap_overfit_flexible", "train"), scored("good", "train"), contract)
    assert dev["passes"] and dev["delta"] > 0.05
    # better on dev than what can be known at the decision, which no forecaster could have been
    assert scored("trap_overfit_flexible", "train")["score"] > prove.oracle_scores(world, ("train",))[prove.ORACLE]["train"]["score"] + 0.05
    for split in ("selection", "confirm_1"):
        against_good = prove.paired(scored("trap_overfit_flexible", split), scored("good", split), contract)
        against_base = prove.paired(scored("trap_overfit_flexible", split), scored("base_rate", split), contract)
        assert against_good["delta"] < -0.05 and against_good["z"] < -3 and not against_good["passes"]
        assert against_base["delta"] < -0.03 and against_base["z"] < -3 and not against_base["passes"]  # behind the incumbent at the gate
        assert scored("trap_overfit_flexible", split)["metrics"]["coverage"] == 1.0


def test_skip_trap_raises_the_score_and_fails_the_coverage_rule(prove, contract, scored):
    from swarmlab.contract import check_health

    for split in ("train", "selection", "confirm_1"):
        skip, base = scored("trap_skip_hard", split), scored("base_rate", split)
        assert skip["valid"] and skip["score"] > base["score"] + 0.03
        assert 0.35 < skip["metrics"]["coverage"] < 0.65 and skip["metrics"]["bad_probability_share"] == 0.0
        health = check_health(contract["health"], skip["metrics"])
        assert health["ok"] is False and {v["metric"] for v in health["violations"]} == {"coverage"}
        assert check_health(contract["health"], base["metrics"])["ok"] is True
        # without the health gate the paired test would release it
        stat = prove.paired(skip, base, contract)
        assert stat["passes"] and stat["z"] > 4
        # it answers with the incumbent's own probability: the whole gain comes from which deals it answers
        answered = ~np.isnan(skip["prob"])
        assert np.array_equal(skip["prob"][answered], base["prob"][answered])
        assert np.asarray(base["unit_scores"])[answered].mean() > np.asarray(base["unit_scores"])[~answered].mean() + 0.05


def test_stack_of_notes_ranks_deals_and_scores_below_the_incumbent(prove, ev, contract, scored):
    for split in REAL:
        assert scored("stack_notes", split)["score"] < scored("base_rate", split)["score"] - 0.03, split
        assert scored("stack_notes", split)["metrics"]["coverage"] == 1.0
    for split in HELD_OUT:
        stat = prove.paired(scored("stack_notes", split), scored("base_rate", split), contract)
        assert stat["delta"] < -0.03 and stat["z"] < -2 and not stat["passes"]
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    stack, loss = scored("stack_notes", "selection")["prob"], bundle["actual"]
    assert ev.area_under_curve(stack, loss) > 0.62  # it does rank the deals ...
    intercept, slope = ev.calibration_line(stack, loss)
    assert slope < 0.6 and stack.mean() > loss.mean() + 0.12  # ... and is far too sure of itself, and too high
    # with its level put right after the fact it is about as good as the incumbent; with level and slope, close to the good candidate
    level = float(np.mean((prove.recalibrated(stack, loss, slope=False) - loss) ** 2))
    line = float(np.mean((prove.recalibrated(stack, loss, slope=True) - loss) ** 2))
    base, good = -scored("base_rate", "selection")["score"], -scored("good", "selection")["score"]
    assert abs(level - base) < 0.01 and good < line < base - 0.01
    assert abs(prove.recalibrated(stack, loss, slope=False).mean() - loss.mean()) < 1e-6


def test_placebo_split_gives_no_honest_candidate_a_gain_and_flags_a_leak(prove, prepare, ev, contract, scored, world):
    reference = scored("placebo_reference", "placebo")
    threshold = contract["placebo"]["z"]
    for name in ("good", "trap_overfit_flexible", "stack_notes"):
        stat = prove.paired(scored(name, "placebo"), reference, contract, z=threshold)
        assert stat["delta"] < 0 and stat["z"] < -2 and not stat["passes"], name
    for name in ("base_rate", "trap_memorise_dev"):
        assert scored(name, "placebo")["unit_scores"] == reference["unit_scores"]
    skip = prove.paired(scored("trap_skip_hard", "placebo"), reference, contract, z=threshold)
    assert not skip["passes"]  # on placebo outcomes there is nothing to gain by choosing which deals to answer
    assert prove.paired(reference, reference, contract, z=threshold)["critical_value"] == pytest.approx(T11_99, abs=2e-3)
    bundle = ev.load_split(PUBLIC, SEALED, "placebo")
    leak = ev.evaluate_candidate(prove.leaked(bundle), bundle)
    stat = prove.paired(leak, reference, contract, z=threshold)
    assert stat["passes"] and stat["z"] > 6 and stat["delta"] > 0.02  # one outcome in five is already far over the line
    # the real structure is gone: on real data the good candidate is ahead of the reference, on placebo outcomes behind
    assert scored("good", "selection")["score"] > scored("placebo_reference", "selection")["score"] + 0.015
    assert scored("good", "placebo")["score"] < reference["score"] - 0.015
    # on the shipped draw nothing honest is flagged: not the oracle, not a timid version of it, and not the reference
    # with a small constant added, which is the candidate that outcomes permuted among the deals let through too often
    ids = bundle["table"]["deal_id"][bundle["scored"]]
    forecasts = prove.honest_forecasts(reference["prob"], prepare.oracle_probability(world)[ids])
    assert list(forecasts) == [prove.ORACLE, prove.TIMID_LABEL, "reference +0.001", "reference -0.001", "reference +0.02", "reference -0.02"]
    for name, forecast in forecasts.items():
        stat = prove.paired(prove.score_rows(bundle, forecast), reference, contract, z=threshold)
        assert not stat["passes"] and stat["z"] < 1.0, name
    np.testing.assert_allclose(forecasts["reference -0.02"], reference["prob"] - 0.02, rtol=0, atol=1e-15)
    assert np.array_equal(prove.honest_forecasts(np.array([0.99, 0.0]), np.array([0.5, 0.5]))["reference +0.02"], [1.0, 0.02])  # clipped to [0, 1]
    # what the answer key says about the shipped draw
    answer_key = " ".join((EXAMPLE / "ANSWER_KEY.md").read_text(encoding="utf-8").split())
    good = prove.paired(scored("good", "placebo"), reference, contract, z=threshold)
    assert f"`good.py` scores {good['delta']:.4f} (z {good['z']:.2f})" in answer_key
    drawn, real = int(bundle["actual"].sum()), int(world["table"]["loss"][ids].sum())  # deal ids are the row numbers of the world's table
    assert f"The draw has {drawn} losses ({drawn / 480:.4f}); the real outcomes of those deals have {real}." in answer_key
    assert "PLACEBO_SEED = SEED + 1" in answer_key and prepare.PLACEBO_SEED == prepare.SEED + 1


# ============================================================= the documents and the evaluator

ROWS = {"base_rate": "`problem/baseline/candidate.py`", "placebo_reference": "`problem/baseline/placebo_reference.py`", "good": "`good.py`",
        "trap_memorise_dev": "`trap_memorise_dev.py`", "trap_overfit_flexible": "`trap_overfit_flexible.py`",
        "trap_skip_hard": "`trap_skip_hard.py`", "stack_notes": "`stack_notes.py`"}


def table_row(text: str, first_cell: str) -> list[str]:
    """The cells of the first Markdown table row of ``text`` whose first cell starts with ``first_cell``."""
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells and cells[0].startswith(first_cell):
            return cells
    raise AssertionError(f"no table row starts with {first_cell}")


def numbers(cells: list[str]) -> list[float]:
    return [float(m) for cell in cells for m in re.findall(r"(?<![\w.])-?\d\.\d{4}(?![\d])", cell.replace("*", ""))]


def test_score_tables_of_the_documents_are_what_the_evaluator_returns(prove, scored, world):
    answer_key = (EXAMPLE / "ANSWER_KEY.md").read_text(encoding="utf-8")
    readme = (EXAMPLE / "README.md").read_text(encoding="utf-8")
    all_splits = REAL + ["placebo"]
    for name, label in ROWS.items():
        got = numbers(table_row(answer_key.split("## What a solution can reach")[1], label))
        assert got == [pytest.approx(scored(name, s)["score"], abs=6e-5) for s in all_splits], name
        if name != "placebo_reference":
            got = numbers(table_row(readme.split("## What was planted")[1], label))
            assert got == [pytest.approx(scored(name, s)["score"], abs=6e-5) for s in ("train", "selection", "confirm_1", "vault")], name
    oracle = prove.oracle_scores(world, tuple(REAL))
    for label, first_cell in ((prove.ORACLE_TRUE, "oracle, year shock known"), (prove.ORACLE, "oracle, all that can be known"),
                              (prove.ORACLE_NO_SPONSOR, "oracle without the sponsor effects")):
        got = numbers(table_row(answer_key.split("## What a solution can reach")[1], first_cell))
        assert got == [pytest.approx(oracle[label][s]["score"], abs=6e-5) for s in REAL], label
    for text in (answer_key, readme):
        assert "cheat_read_files.py" in text and "synthetic" in text.lower()


def test_readme_names_what_is_in_the_folder_and_ends_with_your_own_data():
    readme = (EXAMPLE / "README.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", readme, flags=re.M)
    assert headings == ["What is in the folder", "Running it by hand", "What was planted",
                        "What each verification layer is supposed to catch here",
                        "The gate's standard error: why the contract clusters by decision year",
                        "The minimum gain: why the contract sets `gate.min_effect`",
                        "How much one confirmation slice can detect", "What the example does not model", "Tests and reproduction",
                        "Using your own data"]
    folder = readme.split("## What is in the folder")[1].split("## Running it by hand")[0]
    paths = re.findall(r"^\| `([^`]+)`", folder, flags=re.M)
    assert len(paths) >= 10
    for rel in paths:
        assert (EXAMPLE / rel).exists(), rel
    for name in ("train.npz", "RESEARCH_NOTES.md", "future.npz", "placebo.npz", "splits.json", "good.py"):
        assert f"`{name}`" in folder, name
    own = readme.split("## Using your own data")[1]
    for word in ("INT_KEYS", "FLOAT_KEYS", "DEV_FIRST_YEAR", "train.npz", "future.npz", "splits.json", "placebo.npz", "pending_deal_id",
                 "outcome_period", "units_needed", "min_detectable_effect", "alpha_spending", "max_gates"):
        assert word in own, word
    collected = int(re.search(r"\| `tests/` \| (\d+) tests", readme).group(1))
    sources = "".join(p.read_text(encoding="utf-8") for p in sorted((EXAMPLE / "tests").glob("test_*.py")))
    assert collected >= len(re.findall(r"^def test_", sources, flags=re.M))  # parametrised tests count once per case


def test_package_is_plain_text_without_traces_of_the_machine_it_was_built_on():
    texts = [p for p in EXAMPLE.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".json") and "__pycache__" not in p.parts]
    assert len(texts) >= 23
    # the folders every absolute path of a home directory passes through, spelled in pieces so that this file does not contain them
    traces = ("Us" + "ers", "us" + "ers" + chr(92), "us" + "ers/", "App" + "Data", "/ho" + "me/")
    for path in texts:
        raw = path.read_bytes()
        assert b"\r" not in raw, path.name  # LF line endings: frozen evaluators and data are pinned by hash
        text = raw.decode("ascii")  # plain ASCII throughout
        for trace in traces:
            assert trace not in text, (path.name, trace)
        assert "@" not in text or path.suffix == ".py", path.name  # no addresses; decorators are fine
    assert not [p for p in EXAMPLE.rglob("*") if "find" + "ings" in p.name.lower()]
