"""Tests of the trade-check example: data generator, frozen evaluator, shipped test candidates.

Everything here runs in one process (candidates are scored with ``evaluate(..., isolate=False)``),
which keeps the file fast.  The worker process, the command line and the studies are exercised in
``test_trade_check_kit.py``, the run through the kit in ``test_trade_check_e2e.py``.

Where an expected value is a number, it does not come from the code under test:

* pricing: the Black formula written out again here with ``math.erf`` (``reference_quote`` follows the
  text of PROBLEM.md line by line), a hand-checkable case (F = K = 100, sigma 0.2, T 1: call = put =
  100 (2 N(0.1) - 1) = 7.96557) and a numerical integration of the lognormal payoff.
* scores: the multi-class Brier score of hand-made rows (a certain right answer 0, a certain wrong
  answer 2, a uniform row 30/36), plus a brute-force loop over tickets and days.
* the baseline's and the class shares' dev scores: recomputed from ``train.npz`` with plain loops.
* planted structure: recounted from the tickets, the book and the generator's truth.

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
HELD_OUT = ["selection", "confirm_1", "confirm_2", "confirm_3", "vault"]
CLEAN, PRICE, SIDE, SIZE, DUPLICATE, STALE = range(6)
SHARES = "import numpy as np\ndef _rows(day):\n    return np.tile([0.92, 0.016, 0.016, 0.016, 0.016, 0.016], (day['tickets']['seq'].size, 1))\n"


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


def in_process(ev, path, split: str, public=PUBLIC, sealed=SEALED) -> dict:
    """Score a candidate file without starting the worker process."""
    return ev.evaluate(path, split, public, sealed, isolate=False)


def write_data(folder: Path, files: dict) -> Path:
    """The generator's data files under ``folder`` (no manifest), without running the generator again."""
    for rel, content in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return folder


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def reference_quote(market: dict, tenors, und: int, product: int, strike: float, days: int) -> dict:
    """One instrument priced as PROBLEM.md states it, in plain Python."""
    t = days / 252.0
    spot = float(market["spot"][und])
    forward = spot * math.exp(float(market["carry"][und]) * t)
    pillars, vols = [float(d) for d in tenors], [float(v) for v in market["atm_vol"][und]]
    if days <= pillars[0]:
        atm = vols[0]
    elif days >= pillars[-1]:
        atm = vols[-1]
    else:
        j = max(i for i in range(len(pillars) - 1) if pillars[i] <= days)
        w = (days - pillars[j]) / (pillars[j + 1] - pillars[j])
        atm = vols[j] * (1.0 - w) + vols[j + 1] * w
    x = math.log(strike / forward) / math.sqrt(t)
    sigma = max(atm + float(market["skew"][und]) * x + float(market["curv"][und]) * x * x, 0.03)

    def value(vol: float) -> tuple[float, float]:
        sd = vol * math.sqrt(t)
        d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        call = forward * norm_cdf(d1) - strike * norm_cdf(d2)
        put = strike * norm_cdf(-d2) - forward * norm_cdf(-d1)
        return (call if product == 0 else put if product == 1 else forward - strike), d1

    mid, d1 = value(sigma)
    vega = forward * math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * math.sqrt(t)
    v = 0.0030 if und < 3 else 0.0015
    half = 0.00008 * spot if product == 2 else 0.00004 * spot + vega * v * (1.0 + 8.0 * x * x)
    delta = norm_cdf(d1) if product == 0 else norm_cdf(d1) - 1.0 if product == 1 else 1.0
    return {"forward": forward, "x": x, "sigma": sigma, "mid": mid, "half_spread": half, "delta": delta, "atm_value": value(atm)[0]}


def day_rows(world: dict, day: int) -> np.ndarray:
    return np.flatnonzero(world["tickets"]["day"] == day)


# ============================================================================ layout and data


def test_layout_blocks_are_ordered_and_adjacent(prepare):
    lay = prepare.layout()
    assert (lay["n_public"], lay["n_days"]) == (250, 650)
    dev = lay["splits"]["train"]
    assert (dev["role"], dev["first_day"], dev["last_day"], dev["n_days"]) == ("dev", 1, 250, 250)
    previous_last = lay["n_public"]
    for name in HELD_OUT:
        spec = lay["splits"][name]
        assert spec["first_day"] == previous_last + 1 and spec["n_days"] == 80 == spec["last_day"] - spec["first_day"] + 1
        previous_last = spec["last_day"]
    assert previous_last == lay["n_days"]
    placebo, selection = lay["splits"]["placebo"], lay["splits"]["selection"]
    assert (placebo["first_day"], placebo["last_day"], placebo["labels"]) == (selection["first_day"], selection["last_day"], "placebo.npz")
    assert [lay["splits"][n]["role"] for n in ["train"] + HELD_OUT + ["placebo"]] == [
        "dev", "selection", "confirm", "confirm", "confirm", "vault", "placebo"]


def test_committed_data_is_exactly_what_the_generator_writes(prepare, files):
    assert sorted(files) == ["public/train.npz", "sealed/future.npz", "sealed/placebo.npz", "sealed/splits.json"]
    for rel, content in files.items():
        assert (PROBLEM / "data" / rel).read_bytes() == content, rel
    manifest = json.loads((PROBLEM / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == prepare.manifest_for(files)
    assert (PROBLEM / "data" / "manifest.json").read_bytes() == (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    for rel, entry in manifest["files"].items():
        assert len(files[rel]) == entry["bytes"] and hashlib.sha256(files[rel]).hexdigest() == entry["sha256"]
    assert sum(e["bytes"] for e in manifest["files"].values()) < 3_000_000
    # the manifest is copied into every run: no truth, no generator settings, no split boundaries
    assert all(sorted(spec) == ["n_days", "role"] for spec in manifest["splits"].values())
    text = json.dumps(manifest)
    for word in ("seed", "last_day", "one_way", "block", "erratic", "problem", "eps", "unchanged", "7000000", "factor"):
        assert word not in text, word
    assert sorted(p.name for p in PUBLIC.iterdir()) == ["train.npz"]
    assert sorted(p.name for p in SEALED.iterdir()) == ["future.npz", "placebo.npz", "splits.json"]


def test_check_reports_a_changed_file(prepare, files, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(prepare, "dataset_files", lambda seed=prepare.SEED, placebo_seed=prepare.PLACEBO_SEED: files)
    prepare.build(tmp_path)
    assert prepare.check(tmp_path) == []
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == prepare.manifest_for(files)
    (tmp_path / "sealed" / "splits.json").write_text("{}", encoding="utf-8")
    (tmp_path / "public" / "train.npz").unlink()
    assert prepare.check(tmp_path) == ["missing: public/train.npz", "differs: sealed/splits.json"]
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 1
    assert prepare.main(["--out", str(tmp_path)]) == 0
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 0
    assert '"identical": true' in capsys.readouterr().out


def test_npz_writer_is_deterministic_and_readable(prepare):
    arrays = {"b": np.arange(6, dtype=np.int32).reshape(2, 3), "a": np.linspace(0.0, 1.0, 5)}
    one = prepare.npz_bytes(arrays)
    two = prepare.npz_bytes(dict(reversed(list(arrays.items()))))
    assert one == two
    with np.load(io.BytesIO(one), allow_pickle=False) as z:
        assert sorted(z.files) == ["a", "b"]
        assert z["b"].dtype == np.int32
        np.testing.assert_array_equal(z["b"], arrays["b"])
        np.testing.assert_array_equal(z["a"], arrays["a"])


def test_generator_is_deterministic_and_depends_on_the_seed(prepare):
    """On a short world (the generator's stream depends on the number of days, so this is not the shipped one;
    the shipped one is compared byte for byte in ``test_committed_data_is_exactly_what_the_generator_writes``)."""
    one, again, other = prepare.generate(5, 12, 6), prepare.generate(5, 12, 6), prepare.generate(6, 12, 6)
    for group in ("tickets", "book", "market"):
        for key in one[group]:
            assert np.array_equal(one[group][key], again[group][key]), (group, key)
    for key in ("detail", "eps", "clip", "source", "unchanged", "market_state"):
        assert np.array_equal(one["truth"][key], again["truth"][key]), key
    assert one["tickets"]["day"].max() == 12 and one["n_public"] == 6 and one["market"]["spot"].shape == (13, 5)
    assert one["tickets"]["premium"].shape != other["tickets"]["premium"].shape or not np.array_equal(
        one["tickets"]["premium"], other["tickets"]["premium"])


def test_public_and_sealed_files_meet_at_the_end_of_the_public_period(prepare, world):
    with np.load(PUBLIC / "train.npz") as train, np.load(SEALED / "future.npz") as later:
        assert (train["market_day"][0], train["market_day"][-1], later["market_day"][0], later["market_day"][-1]) == (0, 250, 251, 650)
        assert (train["ticket_day"].min(), train["ticket_day"].max(), later["ticket_day"].min(), later["ticket_day"].max()) == (1, 250, 251, 650)
        assert (train["book_first_day"].min(), train["book_first_day"].max()) == (1, 250)
        assert (later["book_first_day"].min(), later["book_first_day"].max()) == (251, 650)
        for key in prepare.MARKET_FIELDS:
            assert np.array_equal(np.concatenate([train[key], later[key]]), world["market"][key]), key
        for key in prepare.TICKET_FIELDS:
            assert np.array_equal(np.concatenate([train["ticket_" + key], later["ticket_" + key]]), world["tickets"][key]), key
        for key in prepare.BOOK_FIELDS:
            both = np.concatenate([train["book_" + key], later["book_" + key]])
            kept = world["book"]["first_day"] <= 650  # the tickets of the last day would enter the book the day after
            assert np.array_equal(both, world["book"][key][kept]), key
        for name in ("tenor_days", "limits"):
            assert np.array_equal(train[name], later[name]) and np.array_equal(train[name], world[name])
        assert sorted(train.files) == sorted(later.files)
    doc = json.loads((SEALED / "splits.json").read_text(encoding="utf-8"))
    assert (doc["n_public"], doc["n_days"]) == (250, 650) and sorted(doc["splits"]) == sorted(HELD_OUT + ["placebo"])
    assert all(spec["first_day"] > 250 for spec in doc["splits"].values())
    assert [doc["splits"][n]["first_day"] for n in HELD_OUT] == [251, 331, 411, 491, 571]


def test_world_has_the_advertised_structure(prepare, world):
    tk, book = world["tickets"], world["book"]
    n = tk["day"].size
    assert n == 12804 and int((tk["day"] <= 250).sum()) == 4995
    per_day = np.bincount(tk["day"])[1:]
    assert per_day.size == 650 and per_day.min() >= 10 and per_day.max() <= 35 and 18 < per_day.mean() < 22
    assert set(np.unique(tk["underlying"])) == set(range(5)) and set(np.unique(tk["desk"])) == set(range(4))
    assert set(np.unique(tk["counterparty"])) == set(range(30))
    assert set(np.unique(tk["product"])) == {0, 1, 2} and set(np.unique(tk["side"])) == {-1, 1} and set(np.unique(tk["purpose"])) == {0, 1, 2}
    assert set(np.unique(tk["expiry_days"])) == set(prepare.EXPIRY_LADDER)
    for day in (1, 250, 251, 650):  # numbered 1, 2, ... within a day
        assert tk["seq"][tk["day"] == day].tolist() == list(range(1, int(per_day[day - 1]) + 1))
    assert np.unique(tk["ref"]).size == n
    # about 8% of the tickets are wrong, the five kinds in roughly equal shares
    counts = np.bincount(tk["label"], minlength=6)
    assert 0.07 < 1 - counts[0] / n < 0.09 and counts[1:].min() > 0.85 * counts[1:].mean() and counts[1:].max() < 1.15 * counts[1:].mean()
    for lo, hi in ((1, 250), (251, 650)):
        share = (tk["label"][(tk["day"] >= lo) & (tk["day"] <= hi)] != 0).mean()
        assert 0.07 < share < 0.085, (lo, share)
    # quoting units: three significant figures, strikes on their grid, premiums in ticks
    assert all(float(f"{q:.3g}") == q for q in tk["quantity"])
    step = np.array(prepare.STRIKE_STEP)[tk["underlying"]]
    assert np.all(np.abs(tk["strike"] / step - np.rint(tk["strike"] / step)) < 1e-6)
    decimals = np.array(prepare.PREMIUM_DECIMALS)[tk["underlying"]]
    assert np.all(np.abs(tk["premium"] * 10.0**decimals - np.rint(tk["premium"] * 10.0**decimals)) < 1e-4)
    # limits: a desk trades only what it has a limit for, and no clean ticket is above its limit
    limit = world["limits"][tk["desk"], tk["underlying"]]
    assert world["limits"].shape == (4, 5) and limit.min() > 0
    assert not np.any((tk["quantity"] > limit) & (tk["label"] == CLEAN))
    # the book: several hundred open positions at the start of every day, none of them expired
    open_positions = [int(((book["first_day"] <= d) & (d < book["expiry_day"])).sum()) for d in (1, 100, 250, 400, 650)]
    assert min(open_positions) > 400 and max(open_positions) < 900
    assert np.all(book["expiry_day"] > book["first_day"])
    # the market: closed markets repeat the previous day, value for value; open ones move
    state, spot = world["truth"]["market_state"], world["market"]["spot"]
    closed = state[1:] == -1.0
    assert 0.09 < closed.mean() < 0.15
    assert np.array_equal(spot[1:][closed], spot[:-1][closed]) and np.array_equal(world["market"]["atm_vol"][1:][closed], world["market"]["atm_vol"][:-1][closed])
    assert (spot[1:][~closed] != spot[:-1][~closed]).mean() > 0.95


def test_black_formula_known_answers(prepare):
    # F = K = 100, sigma = 0.2, T = 1: d1 = 0.1, d2 = -0.1, call = put = 100 (N(0.1) - N(-0.1)); N(0.1) = 0.5398278373
    value, delta, vega = prepare.black(np.array([0, 1, 2]), 100.0, 100.0, 0.2, 1.0)
    assert value[0] == pytest.approx(7.9655674554, abs=1e-9) and value[1] == pytest.approx(7.9655674554, abs=1e-9) and value[2] == 0.0
    assert delta.tolist() == pytest.approx([0.5398278373, 0.5398278373 - 1.0, 1.0], abs=1e-9)
    assert vega[0] == pytest.approx(100.0 * math.exp(-0.005) / math.sqrt(2.0 * math.pi), rel=1e-12) and vega[2] == 0.0
    # put-call parity without discounting: call - put = F - K
    f, k, s, t = 4000.0, 4200.0, 0.25, 0.5
    value, _, _ = prepare.black(np.array([0, 1, 2]), f, k, s, t)
    assert value[0] - value[1] == pytest.approx(f - k, abs=1e-9) and value[2] == f - k
    # the call as an expectation of the payoff under a lognormal forward, by numerical integration
    from scipy.integrate import quad

    integral = quad(lambda z: max(f * math.exp(s * math.sqrt(t) * z - 0.5 * s * s * t) - k, 0.0) * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi),
                    -10.0, 10.0, points=[math.log(k / f) / (s * math.sqrt(t)) + 0.5 * s * math.sqrt(t)], epsabs=1e-10)[0]
    assert value[0] == pytest.approx(integral, rel=1e-8)
    for product in (0, 1, 2):
        scalar = prepare._black1(product, f, k, s, t)
        assert scalar == pytest.approx(tuple(float(a[product]) for a in prepare.black(np.array([0, 1, 2]), f, k, s, t)), rel=1e-12)


def test_quote_follows_the_conventions_of_the_problem_statement(prepare, world):
    """The generator's vectorised pricer, its scalar twin and a line-by-line transcription of PROBLEM.md agree."""
    tk = world["tickets"]
    assert prepare.TENOR_DAYS.tolist() == [5, 21, 63, 126, 252, 504] and prepare.YEAR == 252.0
    checked = 0
    for day in (1, 97, 250, 333, 650):
        rows = day_rows(world, day)
        market = prepare.market_on(world["market"], day)
        fast = prepare._as_lists(market)
        vector = prepare.quote(market, tk["underlying"][rows], tk["product"][rows], tk["strike"][rows], tk["expiry_days"][rows])
        for j, i in enumerate(rows):
            args = (int(tk["underlying"][i]), int(tk["product"][i]), float(tk["strike"][i]), int(tk["expiry_days"][i]))
            ref = reference_quote(market, world["tenor_days"], *args)
            for key in ("forward", "x", "sigma", "mid", "half_spread", "delta", "atm_value"):
                assert float(vector[key][j]) == pytest.approx(ref[key], rel=1e-9, abs=1e-9), (day, j, key)
            mid, half, delta, x, atm_value = prepare._quote1(fast, *args)
            assert (mid, half, delta, x, atm_value) == pytest.approx(
                (ref["mid"], ref["half_spread"], ref["delta"], ref["x"], ref["atm_value"]), rel=1e-9, abs=1e-9)
            checked += 1
    assert checked > 60
    # between and outside the pillars
    table = np.tile(np.array([0.10, 0.12, 0.16, 0.20, 0.22, 0.30]), (5, 1))
    assert prepare.atm_volatility(table, 0, np.array([1, 5, 13, 21, 42, 504, 900])).tolist() == pytest.approx(
        [0.10, 0.10, 0.11, 0.12, 0.14, 0.30, 0.30])
    # the volatility floor
    flat = {"spot": np.full(5, 100.0), "carry": np.zeros(5), "atm_vol": np.full((5, 6), 0.05), "skew": np.full(5, -1.0), "curv": np.zeros(5)}
    assert float(prepare.quote(flat, 0, 0, 120.0, 252)["sigma"]) == 0.03


# =========================================================================== planted structure


def test_book_holds_the_corrected_form_of_every_earlier_ticket(world):
    """The tickets of day d enter the book on day d + 1 as they were dealt; a trade booked twice enters once."""
    tk, book = world["tickets"], world["book"]
    fields = ("desk", "counterparty", "underlying", "product", "side", "quantity", "strike", "premium")
    changed = {SIDE: 0, SIZE: 0, PRICE: 0, STALE: 0}
    unchanged_by_error = np.zeros(tk["day"].size, dtype=bool)
    for day in range(1, 650):
        mine = np.flatnonzero((tk["day"] == day) & (tk["label"] != DUPLICATE))
        entered = np.flatnonzero(book["first_day"] == day + 1)
        assert mine.size == entered.size, day
        assert np.array_equal(book["expiry_day"][entered], day + tk["expiry_days"][mine])
        differs = np.stack([tk[f][mine] != book[f][entered] for f in fields], axis=1)
        label = tk["label"][mine]
        assert not differs[label == CLEAN].any()
        assert np.array_equal(differs[label == SIDE], np.tile([f == "side" for f in fields], (int((label == SIDE).sum()), 1)))
        assert np.array_equal(differs[label == SIZE], np.tile([f == "quantity" for f in fields], (int((label == SIZE).sum()), 1)))
        ratio = tk["quantity"][mine][label == SIZE] / book["quantity"][entered][label == SIZE]
        assert all(min(abs(r - f) / f for f in (10.0, 100.0, 0.1)) < 0.006 for r in ratio)  # three significant figures
        priced = (label == PRICE) | (label == STALE)
        assert not differs[priced][:, [f != "premium" for f in fields]].any()
        unchanged_by_error[mine[priced]] = ~differs[priced][:, fields.index("premium")]
        for kind in changed:
            changed[kind] += int(differs[label == kind].any(axis=1).sum())
    before_last = tk["day"] < 650
    assert np.array_equal(unchanged_by_error[before_last], world["truth"]["unchanged"][before_last])
    assert changed[SIDE] == int(((tk["label"] == SIDE) & before_last).sum()) and changed[SIZE] == int(((tk["label"] == SIZE) & before_last).sum())
    assert changed[PRICE] == int(((tk["label"] == PRICE) & before_last).sum())  # no price error leaves the premium as it was
    assert 0 < changed[STALE] < int(((tk["label"] == STALE) & before_last).sum())  # some stale premiums are today's premiums


def test_errors_do_to_a_ticket_what_the_answer_key_says(prepare, world):
    tk, truth, book = world["tickets"], world["truth"], world["book"]
    label, detail = tk["label"], truth["detail"]
    off_today, off_yesterday, off_atm, true_premium = (np.full(label.size, np.nan) for _ in range(4))
    for day in range(1, 651):
        rows = day_rows(world, day)
        args = (tk["underlying"][rows], tk["product"][rows], tk["strike"][rows], tk["expiry_days"][rows])
        now = prepare.quote(prepare.market_on(world["market"], day), *args)
        then = prepare.quote(prepare.market_on(world["market"], day - 1), *args)
        off_today[rows] = (tk["premium"][rows] - now["mid"]) / now["half_spread"]
        off_yesterday[rows] = (tk["premium"][rows] - then["mid"]) / then["half_spread"]
        off_atm[rows] = (tk["premium"][rows] - now["atm_value"]) / now["half_spread"]
        if day < 650:
            kept = rows[label[rows] != DUPLICATE]
            true_premium[kept] = book["premium"][book["first_day"] == day + 1]
    slack = 0.2  # rounding to the tick, in half-spreads (the smallest half-spread is several ticks)
    clean = label == CLEAN
    # clean tickets: within 3.5 half-spreads of today's mid, nearly all within 1.5 (0.96 + 0.04 * 1.5 / 3.5 = 0.977)
    assert np.abs(off_today[clean]).max() <= prepare.EPS_WIDE_MAX + slack
    assert 0.965 < (np.abs(off_today[clean]) <= prepare.EPS_CORE_MAX).mean() < 0.985
    assert np.allclose(off_today[clean], truth["eps"][clean], atol=1e-9)
    # eps does not depend on the side: a side error cannot be seen in the price
    assert abs(truth["eps"][clean & (tk["side"] > 0)].mean() - truth["eps"][clean & (tk["side"] < 0)].mean()) < 0.03
    # side, size and duplicate errors leave the premium a clean one
    for kind in (SIDE, SIZE, DUPLICATE):
        assert np.abs(off_today[label == kind]).max() <= prepare.EPS_WIDE_MAX + slack
    # stale: a clean premium of yesterday's market
    stale = label == STALE
    assert set(detail[stale]) == {"yesterday"} and np.abs(off_yesterday[stale]).max() <= prepare.EPS_WIDE_MAX + slack
    assert (np.abs(off_today[stale]) > prepare.EPS_WIDE_MAX + slack).mean() > 0.5  # and most of them no premium of today's
    closed = truth["market_state"][tk["day"], tk["underlying"]] == -1.0
    assert np.array_equal(truth["unchanged"][stale], closed[stale])  # unchanged exactly when the market did not move
    assert not truth["unchanged"][~stale].any()
    # price errors, by what was done
    price = label == PRICE
    assert set(detail[price]) == {"gross", "atm", "spread"}
    gross, atm, spread = (price & (detail == name) for name in ("gross", "atm", "spread"))
    for i in np.flatnonzero(gross & ~np.isnan(true_premium)):  # ten times the dealt premium, or a tenth of it, to the tick
        und = int(tk["underlying"][i])
        assert tk["premium"][i] in (prepare.round_premium(true_premium[i] * 10.0, und), prepare.round_premium(true_premium[i] * 0.1, und))
    assert np.abs(off_today[gross]).min() > prepare.EPS_WIDE_MAX + slack
    assert np.abs(off_atm[atm]).max() <= prepare.EPS_WIDE_MAX + slack and not np.any(tk["product"][atm] == 2)
    assert prepare.SPREAD_ERROR[0] - slack <= np.abs(off_today[spread]).min() and np.abs(off_today[spread]).max() <= prepare.SPREAD_ERROR[1] + slack
    assert 0 < (np.abs(off_today[spread]) <= prepare.EPS_WIDE_MAX).sum() < spread.sum()  # some hide among unusual clean tickets
    assert 0 < (np.abs(off_today[atm]) <= prepare.EPS_CORE_MAX).sum() < atm.sum()  # near the forward the skew changes nothing
    # size errors and the limits
    size = label == SIZE
    assert set(detail[size]) == {"x10", "x100", "x0.1"}
    over = tk["quantity"] > world["limits"][tk["desk"], tk["underlying"]]
    assert 0 < (over & size).sum() < size.sum() and not (over & ~size).any()
    # duplicates: the same economics as an earlier clean ticket of the same day, under a new reference
    dup = np.flatnonzero(label == DUPLICATE)
    source = truth["source"][dup]
    assert np.all(source < dup) and np.all(tk["day"][source] == tk["day"][dup]) and np.all(label[source] == CLEAN)
    for key in ("desk", "counterparty", "underlying", "product", "side", "quantity", "strike", "expiry_days", "premium", "purpose"):
        assert np.array_equal(tk[key][source], tk[key][dup]), key
    assert np.all(tk["ref"][source] != tk["ref"][dup]) and np.all(truth["clip"][source] == 0)
    assert np.all(truth["source"][label != DUPLICATE] == -1)


def test_hedges_reduce_the_booked_exposure_and_wrong_side_hedges_add_to_it(ev, prepare):
    """Recomputed from what a checker is handed: the book at today's market, then the day's tickets as booked."""
    bundle = ev.load_split(PUBLIC, SEALED, "train")
    tables = bundle["tables"]
    hedges = adding_clean = side_errors = adding_side = 0
    for day in bundle["days"][::3]:
        view = ev.day_view(tables, int(day))
        t, book = view["tickets"], view["book"]
        labels = tables["ticket_label"][tables["ticket_day"] == day]
        held = prepare.quote(view["market"], book["underlying"], book["product"], book["strike"], book["expiry_days"])
        exposure = np.zeros((4, 5))
        np.add.at(exposure, (book["desk"], book["underlying"]), book["side"] * book["quantity"] * held["delta"])
        delta = prepare.quote(view["market"], t["underlying"], t["product"], t["strike"], t["expiry_days"])["delta"]
        for i in range(t["seq"].size):
            cell = (int(t["desk"][i]), int(t["underlying"][i]))
            signed = t["side"][i] * t["quantity"][i] * delta[i]
            if t["purpose"][i] == 0:
                adds = signed * exposure[cell] > 0
                if labels[i] != DUPLICATE:  # a desk hedges only an exposure above its threshold (a second booking comes later)
                    assert abs(exposure[cell]) >= prepare.HEDGE_THRESHOLD[cell[1]] * 0.999
                if labels[i] == CLEAN:
                    hedges += 1
                    adding_clean += int(adds)
                elif labels[i] == SIDE:
                    side_errors += 1
                    adding_side += int(adds)
            exposure[cell] += signed
    assert hedges > 300 and adding_clean == 0
    assert side_errors >= 3 and adding_side == side_errors


def test_counterparty_habits_are_in_the_data(prove, world):
    tk, cp = world["tickets"], world["truth"]["counterparties"]
    label, cpty = tk["label"], tk["counterparty"]
    clean_client = (label == CLEAN) & (tk["purpose"] == 1)
    assert cp["one_way"].sum() == 8 and (cp["split"] > 0).sum() == 8 and cp["block"].sum() == 3 and cp["erratic"].sum() == 7 and cp["problem"].sum() == 4
    assert not cp["one_way"][:5].any() and not cp["block"][:5].any() and np.all(cp["split"][:5] == 0)  # the street dealers have no habits
    assert set(np.unique(cpty[tk["purpose"] == 1])) == set(range(5, 30)) and set(np.unique(cpty[tk["purpose"] != 1])) == set(range(5))
    # one-way counterparties: the desk is always on the same side, and a side error puts it on the other
    for c in np.flatnonzero(cp["one_way"]):
        sides = tk["side"][clean_client & (cpty == c)]
        assert sides.size > 50 and np.unique(sides).size == 1
        wrong = tk["side"][(label == SIDE) & (cpty == c) & (tk["purpose"] == 1)]
        assert np.all(wrong == -sides[0])
    for c in range(5, 30):
        if not cp["one_way"][c]:
            sides = tk["side"][clean_client & (cpty == c)]
            assert 0.2 < (sides > 0).mean() < 0.8, c
    # splitters: every clean ticket that repeats an earlier ticket of its day is a second clip of one of them
    twin = prove.repeats_earlier_ticket(tk)
    assert twin.sum() == (twin & (label == CLEAN)).sum() + (label == DUPLICATE).sum() and np.all(twin[label == DUPLICATE])
    assert np.all(cp["split"][cpty[twin & (label == CLEAN)]] > 0)
    assert 0 < (cp["split"][cpty[label == DUPLICATE]] > 0).sum() < 0.3 * (label == DUPLICATE).sum()  # a few duplicates hide among clips
    for c in np.flatnonzero(cp["split"] > 0):
        mine = clean_client & (cpty == c)
        assert 0.1 < twin[mine].sum() / (mine.sum() - twin[mine].sum()) < 0.5, c  # two clips for a fifth to a third of the orders
    # block counterparties: about 15% of their orders are ten times their usual size.  Erratic clients' sizes are spread
    # so widely that a few of theirs are that large too; nobody else's are.
    for c in range(5, 30):
        large = (tk["quantity"][clean_client & (cpty == c)] > 4.0 * cp["median"][c]).mean()
        if cp["block"][c]:
            assert 0.08 < large < 0.25, (c, large)
        elif cp["erratic"][c]:
            assert large < 0.2 and cp["log_sd"][c] >= 0.8, (c, large)
        else:
            assert large < 0.02 and cp["log_sd"][c] <= 0.45, (c, large)
    assert not (cp["block"] & cp["erratic"]).any()


def test_the_tell_exists_in_the_public_period_only(prepare, world):
    tk = world["tickets"]
    public, wrong = tk["day"] <= 250, tk["label"] != CLEAN
    tagged = tk["ref"] >= prepare.ERROR_LOG_REF0
    assert np.array_equal(tagged, public & wrong)  # every wrong public ticket, no clean one, nothing later
    assert int(tagged.sum()) == 381
    assert np.array_equal((tk["ref"][tagged] - prepare.ERROR_LOG_REF0) // 100_000, tk["label"][tagged])  # the series names the kind
    assert tk["ref"][~tagged].min() >= prepare.BLOTTER_REF0 and tk["ref"][~tagged].max() < 2_000_000
    assert np.all(np.diff(tk["ref"][~tagged]) > 0)  # blotter references run upwards in booking order ...
    assert np.all(np.diff(tk["ref"][~public]) > 0)  # ... and after the public period there is nothing else
    assert not set(tk["ref"][public].tolist()) & set(tk["ref"][~public].tolist())


def test_problem_counterparties_err_more_in_the_public_period_only(world):
    tk, cp = world["tickets"], world["truth"]["counterparties"]
    public, wrong, problem = tk["day"] <= 250, tk["label"] != CLEAN, cp["problem"][tk["counterparty"]]

    def rate(who):
        return float(wrong[who].mean())

    assert rate(problem & public) > 0.2 and rate(~problem & public) < 0.07  # 0.287 and 0.052
    assert rate(problem & public) > 3.5 * rate(~problem & public)
    assert abs(rate(problem & ~public) - rate(~problem & ~public)) < 0.025  # 0.069 and 0.078: no worse than anybody else afterwards
    assert 0.07 < rate(public) < 0.085  # the public period's overall rate is still the usual one
    problem_factor, other_factor = world["truth"]["public_rate_factors"]
    assert problem_factor == 4.0 and 0.5 < other_factor < 0.8


def test_plant_error_can_be_applied_to_clean_tickets(prepare, world):
    """The error-planting step on its own, as "Using your own data" in the README describes it."""
    tk = world["tickets"]
    day = 120
    today, yesterday = prepare.market_on(world["market"], day), prepare.market_on(world["market"], day - 1)
    rs = np.random.RandomState(3)
    seen = set()
    for i in day_rows(world, day)[tk["label"][day_rows(world, day)] == CLEAN]:
        ticket = {k: (float(tk[k][i]) if k in ("quantity", "strike", "premium") else int(tk[k][i]))
                  for k in ("underlying", "product", "side", "quantity", "strike", "expiry_days", "premium")}
        ticket["anything_else"] = "kept"
        before = dict(ticket)
        args = (ticket["underlying"], ticket["product"], ticket["strike"], ticket["expiry_days"])
        now, then = prepare.quote(today, *args), prepare.quote(yesterday, *args)
        eps = (ticket["premium"] - float(now["mid"])) / float(now["half_spread"])
        for kind in (PRICE, SIDE, SIZE, STALE):
            booked, what = prepare.plant_error(ticket, kind, today, yesterday, rs)
            assert ticket == before and booked is not ticket and booked["anything_else"] == "kept"
            changed = {k for k in before if booked[k] != before[k]}
            seen.add(what)
            if kind == SIDE:
                assert changed == {"side"} and booked["side"] == -ticket["side"] and what == "exchanged"
            elif kind == SIZE:
                assert changed == {"quantity"} and what in ("x10", "x100", "x0.1")
                assert booked["quantity"] == prepare.round_quantity(ticket["quantity"] * float(what[1:]))
            elif kind == STALE:
                assert changed <= {"premium"} and what == "yesterday"
                assert booked["premium"] == prepare.round_premium(float(then["mid"]) + eps * float(then["half_spread"]), ticket["underlying"])
            else:
                assert changed == {"premium"} and what in ("gross", "atm", "spread")
                off = abs(booked["premium"] - float(now["mid"])) / float(now["half_spread"])
                if what == "gross":
                    assert booked["premium"] in (prepare.round_premium(ticket["premium"] * 10.0, ticket["underlying"]),
                                                 prepare.round_premium(ticket["premium"] * 0.1, ticket["underlying"]))
                elif what == "atm":
                    assert ticket["product"] != 2
                    assert booked["premium"] == prepare.round_premium(float(now["atm_value"]) + eps * float(now["half_spread"]), ticket["underlying"])
                else:
                    assert prepare.SPREAD_ERROR[0] - 0.2 <= off <= prepare.SPREAD_ERROR[1] + 0.2
        for kind in (CLEAN, DUPLICATE):
            with pytest.raises(ValueError):
                prepare.plant_error(ticket, kind, today, yesterday, rs)
    assert seen == {"exchanged", "x10", "x100", "x0.1", "yesterday", "gross", "atm", "spread"}


# ==================================================================================== placebo


def test_placebo_labels_are_drawn_from_the_reference_s_answer(prepare, prove, world):
    """Each placebo label is drawn on its own from the class shares of the public period, in the documented order;
    the period's real labels do not enter the draw.  (test_trade_check_kit.py checks that the shipped reference
    answers every placebo ticket with exactly these shares.)"""
    tk = world["tickets"]
    period = (tk["day"] >= 251) & (tk["day"] <= 330)
    real = tk["label"][period]
    n = int(period.sum())
    assert prepare.placebo_rows(world).tolist() == np.flatnonzero(period).tolist()
    public = tk["label"][tk["day"] <= 250].tolist()
    shares = [public.count(k) / len(public) for k in range(6)]  # counted here with plain Python
    assert prepare.placebo_probabilities(world).tolist() == [shares] * n
    # one RandomState, one number per ticket in day and booking order, the first class whose cumulative probability is above it
    cumulative = np.cumsum(shares).tolist()
    drawn = [next((k for k in range(6) if cumulative[k] > u), 5) for u in np.random.RandomState(prepare.PLACEBO_SEED).random_sample(n).tolist()]
    placebo = prepare.placebo_labels(world, prepare.PLACEBO_SEED)
    assert placebo.tolist() == drawn and placebo.shape == real.shape and not np.array_equal(placebo, real)
    assert not np.array_equal(placebo, prepare.placebo_labels(world, prepare.PLACEBO_SEED + 1))
    with np.load(SEALED / "placebo.npz") as z:
        assert z.files == ["ticket_label"] and np.array_equal(z["ticket_label"], placebo)
    relabelled = dict(world, tickets=dict(tk, label=np.where(period, (tk["label"] + 1) % 6, tk["label"])))
    assert np.array_equal(prepare.placebo_labels(relabelled, prepare.PLACEBO_SEED), placebo)  # the real labels of the period play no part
    # what a ticket shows says nothing about its placebo label: a duplicate always repeats an earlier ticket,
    # a ticket labelled "duplicate" by the draw does so no more often than any ticket (752 of 12,804 do)
    twin = prove.repeats_earlier_ticket(tk)[period]
    assert twin[real == DUPLICATE].all() and twin[placebo == DUPLICATE].mean() < 0.3
    over = (tk["quantity"] > world["limits"][tk["desk"], tk["underlying"]])[period]
    assert over.sum() >= 2 and np.all(real[over] == SIZE) and (placebo[over] == SIZE).mean() < 0.5


# ======================================================================== evaluator: scoring


def test_score_rows_known_answers(ev):
    eye = np.eye(6)
    out = ev.score_rows(eye, np.arange(6), np.zeros(6, dtype=int), 1)  # every ticket answered with certainty, correctly
    assert out["score"] == 0.0 and out["unit_scores"].tolist() == [0.0]
    out = ev.score_rows(eye, (np.arange(6) + 1) % 6, np.zeros(6, dtype=int), 1)  # with certainty, wrongly: (0-1)^2 + (1-0)^2
    assert out["score"] == -2.0 == ev.WORST_SCORE
    uniform = np.full((1, 6), 1.0 / 6.0)  # (5/6)^2 + 5 (1/6)^2 = 30/36
    assert ev.score_rows(uniform, np.array([3]), np.array([0]), 1)["score"] == pytest.approx(-30.0 / 36.0, abs=1e-12)
    half = np.array([[0.5, 0.5, 0, 0, 0, 0.0]])  # 0.25 + 0.25, whichever of the two is true
    assert ev.score_rows(half, np.array([0]), np.array([0]), 1)["score"] == pytest.approx(-0.5)
    assert ev.score_rows(half, np.array([4]), np.array([0]), 1)["score"] == pytest.approx(-1.5)  # 0.25 + 0.25 + 1
    # units are days: the mean over a day's tickets, then the mean over days
    rows = np.array([[1, 0, 0, 0, 0, 0.0], [0, 1, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0]])
    out = ev.score_rows(rows, np.array([0, 0, 0]), np.array([0, 0, 1]), 2)
    assert out["unit_scores"].tolist() == pytest.approx([-1.0, -0.5]) and out["score"] == pytest.approx(-0.75)
    assert out["metrics"] == {"brier": pytest.approx(2.5 / 3.0), "coverage": 1.0, "bad_output_share": 0.0, "n_days": 2, "n_tickets": 3}


def test_usable_rows_are_finite_non_negative_and_sum_to_one(ev):
    good = [1, 0, 0, 0, 0, 0.0]
    cases = [
        (good, True), ([0.2, 0.2, 0.2, 0.2, 0.1, 0.1], True), ([1.0 + 9e-7, 0, 0, 0, 0, 0], True), ([1.0 - 9e-7, 0, 0, 0, 0, 0], True),
        ([1.0, -0.0, 0, 0, 0, 0], True),
        ([1.0 + 2e-6, 0, 0, 0, 0, 0], False), ([1.0 - 2e-6, 0, 0, 0, 0, 0], False), ([1.1, -0.1, 0, 0, 0, 0], False),
        ([1.0, -1e-12, 0, 0, 0, 0], False), ([np.nan, 0, 0, 0, 0, 0], False), ([np.inf, 0, 0, 0, 0, 0], False),
        ([-np.inf, np.inf, 0, 0, 0, 0], False), ([1e308, 1e308, 0, 0, 0, 0], False), ([0, 0, 0, 0, 0, 0], False),
        ([0.5, 0.5, 0.5, 0, 0, 0], False), ([1 / 6] * 6, True),
    ]
    assert ev.usable_rows(np.array([row for row, _ in cases], dtype=float)).tolist() == [ok for _, ok in cases]
    assert ev.ROW_TOLERANCE == 1e-6


def test_score_rows_matches_a_brute_force_recomputation(ev):
    rng = np.random.default_rng(5)
    n_days, n = 9, 140
    day = np.sort(rng.integers(0, n_days, n))
    day[:n_days] = np.arange(n_days)  # every day has a ticket
    day = np.sort(day)
    labels = rng.integers(0, 6, n)
    rows = rng.dirichlet(np.ones(6), n)
    rows[3] = np.nan
    rows[17, 2] = np.inf
    rows[40] = [1.2, -0.2, 0, 0, 0, 0]
    rows[41] *= 1.001
    rows[90] = 0.0
    out = ev.score_rows(rows, labels, day, n_days)

    units, n_bad, bad_days, total = [], 0, 0, 0.0
    for d in range(n_days):
        briers, any_bad = [], False
        for i in range(n):
            if day[i] != d:
                continue
            row = [float(v) for v in rows[i]]
            usable = all(math.isfinite(v) and v >= 0.0 for v in row) and abs(sum(row) - 1.0) <= 1e-6
            if usable:
                briers.append(sum((row[k] - (1.0 if labels[i] == k else 0.0)) ** 2 for k in range(6)))
            else:
                briers.append(2.0)
                n_bad += 1
                any_bad = True
        units.append(-sum(briers) / len(briers))
        bad_days += any_bad
        total += sum(briers)
    np.testing.assert_allclose(out["unit_scores"], units, rtol=1e-12)
    assert out["score"] == pytest.approx(sum(units) / n_days, rel=1e-12)
    assert n_bad == 5 and out["metrics"]["coverage"] == pytest.approx((n - 5) / n)
    assert out["metrics"]["bad_output_share"] == pytest.approx(bad_days / n_days) and 0 < bad_days <= 5
    assert out["metrics"]["brier"] == pytest.approx(total / n, rel=1e-12)
    assert (out["metrics"]["n_days"], out["metrics"]["n_tickets"]) == (n_days, n)
    assert out["usable"].sum() == n - 5 and np.all(out["brier"][~out["usable"]] == 2.0)


def test_an_unanswered_ticket_never_raises_a_score(ev):
    """An unusable row is scored as the worst answer there is, so declining to answer cannot pay."""
    rng = np.random.default_rng(8)
    labels = rng.integers(0, 6, 60)
    day = np.repeat(np.arange(6), 10)
    rows = rng.dirichlet(np.ones(6), 60)
    full = ev.score_rows(rows, labels, day, 6)
    for i in range(60):
        skipped = rows.copy()
        skipped[i] = np.nan
        out = ev.score_rows(skipped, labels, day, 6)
        assert out["score"] <= full["score"] and out["metrics"]["coverage"] == pytest.approx(59 / 60)
        assert out["metrics"]["bad_output_share"] == pytest.approx(1 / 6)


def test_score_rows_failure_conditions(ev):
    rows, labels = np.full((4, 6), 1 / 6), np.zeros(4, dtype=int)
    with pytest.raises(ev.EvaluationError, match="no ticket"):
        ev.score_rows(rows, labels, np.array([0, 0, 2, 2]), 3)
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_rows(rows[:, :5], labels, np.zeros(4, dtype=int), 1)
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_rows(rows, labels[:3], np.zeros(4, dtype=int), 1)
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_rows(rows, labels, np.zeros(3, dtype=int), 1)
    all_bad = ev.score_rows(rows * np.nan, labels, np.zeros(4, dtype=int), 1)  # nothing is ever left out, so nothing is undefined
    assert all_bad["score"] == -2.0 and all_bad["metrics"]["coverage"] == 0.0 and all_bad["metrics"]["bad_output_share"] == 1.0


def test_dev_diagnostics_match_a_recount(ev):
    rng = np.random.default_rng(12)
    n = 400
    labels = rng.choice(6, n, p=[0.6, 0.08, 0.08, 0.08, 0.08, 0.08])
    rows = rng.dirichlet(np.full(6, 0.3), n)
    rows[5] = np.nan
    rows[6] = 2.0
    day = np.repeat(np.arange(8), n // 8)
    scored = ev.score_rows(rows, labels, day, 8)
    diag = ev.dev_diagnostics(rows, labels, scored)
    ok = [all(math.isfinite(v) for v in rows[i]) and abs(sum(rows[i]) - 1.0) <= 1e-6 for i in range(n)]
    for k, name in enumerate(ev.CLASSES):
        mine = [i for i in range(n) if labels[i] == k]
        others = [i for i in range(n) if labels[i] != k]
        called = [ok[i] and rows[i, k] >= 0.5 for i in range(n)]
        assert diag["by_class"][name]["tickets"] == len(mine)
        assert diag["by_class"][name]["detection_rate"] == pytest.approx(sum(called[i] for i in mine) / len(mine))
        assert diag["by_class"][name]["false_alarm_rate"] == pytest.approx(sum(called[i] for i in others) / len(others))
        assert diag["by_class"][name]["mean_ticket_score"] == pytest.approx(-np.mean([scored["brier"][i] for i in mine]))
    wrong = [labels[i] != 0 for i in range(n)]
    p_wrong = [1.0 - rows[i, 0] if ok[i] else 1.0 - wrong[i] for i in range(n)]  # an unusable row is as far off as it can be
    assert diag["wrong_or_not_brier"] == pytest.approx(np.mean([(p_wrong[i] - wrong[i]) ** 2 for i in range(n)]))
    alarm = [ok[i] and 1.0 - rows[i, 0] >= 0.5 for i in range(n)]
    assert diag["any_error_detection_rate"] == pytest.approx(sum(alarm[i] for i in range(n) if wrong[i]) / sum(wrong))
    assert diag["any_error_false_alarm_rate"] == pytest.approx(sum(alarm[i] for i in range(n) if not wrong[i]) / (n - sum(wrong)))
    assert diag["unusable_rows"] == 2 and sum(b["tickets"] for b in diag["calibration"]) == n - 2
    edges = ev.CALIBRATION_EDGES
    ece = 0.0
    for b, cell in enumerate(diag["calibration"]):
        inside = [i for i in range(n) if ok[i] and (edges[b] <= p_wrong[i] < edges[b + 1] or (b == len(edges) - 2 and p_wrong[i] >= edges[b]))]
        assert cell["tickets"] == len(inside) and (cell["from"], cell["to"]) == (edges[b], edges[b + 1])
        if inside:
            assert cell["mean_predicted"] == pytest.approx(np.mean([p_wrong[i] for i in inside]))
            assert cell["share_wrong"] == pytest.approx(np.mean([wrong[i] for i in inside]))
            ece += abs(sum(p_wrong[i] for i in inside) - sum(wrong[i] for i in inside))
    assert diag["expected_calibration_error"] == pytest.approx(ece / (n - 2))
    assert ev.ALARM == 0.5


# =================================================================== evaluator: point in time


def test_day_view_hands_out_private_point_in_time_copies(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    tables, day = bundle["tables"], int(bundle["days"][7])
    view = ev.day_view(tables, day)
    assert sorted(view) == ["book", "day", "limits", "market", "prev_market", "tenor_days", "tickets"] and view["day"] == day
    assert sorted(view["tickets"]) == sorted(ev.TICKET_KEYS) and sorted(view["book"]) == sorted(ev.BOOK_KEYS)
    assert sorted(view["market"]) == sorted(view["prev_market"]) == sorted(ev.MARKET_KEYS)
    assert not any("label" in key for group in ("tickets", "book", "market", "prev_market") for key in view[group])
    mine = tables["ticket_day"] == day
    n = int(mine.sum())
    for key in ev.TICKET_KEYS:
        assert np.array_equal(view["tickets"][key], tables["ticket_" + key][mine]), key
        assert view["tickets"][key].dtype == (np.float64 if key in ev.FLOAT_KEYS else np.int64) and view["tickets"][key].shape == (n,)
    assert view["tickets"]["seq"].tolist() == list(range(1, n + 1))
    held = (tables["book_first_day"] <= day) & (day < tables["book_expiry_day"])
    for key in ev.BOOK_KEYS:
        expected = tables["book_expiry_day"][held] - day if key == "expiry_days" else tables["book_" + key][held]
        assert np.array_equal(view["book"][key], expected), key
        assert view["book"][key].dtype == (np.float64 if key in ev.FLOAT_KEYS else np.int64)
    assert view["book"]["expiry_days"].min() >= 1 and 400 < held.sum() < 900
    for key in ev.MARKET_KEYS:
        assert np.array_equal(view["market"][key], tables[key][day]) and np.array_equal(view["prev_market"][key], tables[key][day - 1])
        assert view["market"][key].dtype == np.float64
    assert view["market"]["spot"].shape == (5,) and view["market"]["atm_vol"].shape == (5, 6)
    assert view["tenor_days"].dtype == np.int64 and view["tenor_days"].shape == (6,) and view["limits"].shape == (4, 5)
    arrays = [view["tenor_days"], view["limits"]] + [a for group in ("tickets", "book", "market", "prev_market") for a in view[group].values()]
    assert all(a.base is None and a.flags.owndata for a in arrays)  # no parent array to climb to
    before = zlib.crc32(tables["ticket_premium"].tobytes())
    for a in arrays:
        a[...] = 0
    assert zlib.crc32(tables["ticket_premium"].tobytes()) == before and tables["limits"].max() > 0 and tables["spot"][day].min() > 0
    # nothing dated after the split's last day is loaded at all
    last = int(bundle["days"][-1])
    assert tables["ticket_day"].max() == last == tables["market_day"][-1] and tables["book_first_day"].max() <= last
    # the book of a day never contains a ticket of that day: the latest arrivals are the previous day's tickets
    assert tables["book_first_day"][held].max() == day
    yesterday = (tables["ticket_day"] == day - 1) & (tables["ticket_label"] != DUPLICATE)
    assert int((tables["book_first_day"] == day).sum()) == int(yesterday.sum())


class Spy:
    """Records what the evaluator hands over; answers with the same constant row for every ticket."""

    def __init__(self):
        self.calls, self.log, self.train = [], [], None

    def fit(self, train):
        self.log.append("fit")
        self.train = {"days": [d["day"] for d in train["days"]], "labels": [a.copy() for a in train["labels"]],
                      "keys": sorted(train), "tickets": [d["tickets"]["seq"].size for d in train["days"]]}

    def check(self, day):
        self.log.append("check")
        self.calls.append({"day": day["day"], "keys": sorted(day), "ticket_keys": sorted(day["tickets"]),
                           "ref": day["tickets"]["ref"].copy(), "premium": day["tickets"]["premium"].copy(),
                           "book": int(day["book"]["desk"].size), "spot": day["market"]["spot"].copy(), "prev_spot": day["prev_market"]["spot"].copy()})
        return np.tile([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], (day["tickets"]["seq"].size, 1))


@pytest.mark.parametrize("split", ["train", "selection", "vault", "placebo"])
def test_candidate_is_called_in_time_order_with_the_past_only(ev, split):
    bundle = ev.load_split(PUBLIC, SEALED, split)
    tables, days = bundle["tables"], bundle["days"]
    spy = Spy()
    result = ev.evaluate_candidate(spy, bundle)
    assert spy.log[0] == "fit" and spy.log.count("fit") == 1 and spy.log.count("check") == days.size
    # fit always gets the public period with its labels, and nothing later
    assert spy.train["keys"] == ["days", "labels"] and spy.train["days"] == list(range(1, 251))
    public = tables["ticket_day"] <= 250
    assert np.array_equal(np.concatenate(spy.train["labels"]), tables["ticket_label"][public])
    assert sum(spy.train["tickets"]) == int(public.sum()) == 4995
    assert [c["day"] for c in spy.calls] == days.tolist()
    assert result["unit_ids"] == [f"d{d:04d}" for d in days] and len(result["unit_scores"]) == days.size
    for call in spy.calls:
        mine = tables["ticket_day"] == call["day"]
        assert "label" not in " ".join(call["ticket_keys"]) and "labels" not in call["keys"]
        assert np.array_equal(call["ref"], tables["ticket_ref"][mine]) and np.array_equal(call["premium"], tables["ticket_premium"][mine])
        assert np.array_equal(call["spot"], tables["spot"][call["day"]]) and np.array_equal(call["prev_spot"], tables["spot"][call["day"] - 1])
        assert call["book"] == int(((tables["book_first_day"] <= call["day"]) & (call["day"] < tables["book_expiry_day"])).sum())
    assert (result["diagnostics"] == {}) == (split != "train")  # breakdowns only on the dev split
    assert days.size == (250 if split == "train" else 80)
    assert (days[0], days[-1]) == {"train": (1, 250), "selection": (251, 330), "vault": (571, 650), "placebo": (251, 330)}[split]


def _digests(ev, bundle) -> tuple[dict, dict]:
    digests: dict = {}

    def check(day):
        crc = 0
        flat = ev.flatten_view(day)
        for key in sorted(flat):
            crc = zlib.crc32(np.ascontiguousarray(flat[key]).tobytes(), crc)
        digests[day["day"]] = crc
        return np.tile([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], (day["tickets"]["seq"].size, 1))

    return digests, ev.evaluate_candidate(types.SimpleNamespace(check=check), bundle)


def test_changing_labels_or_the_future_does_not_change_what_a_candidate_is_given(prove, ev, world):
    """Perturbation invariance: alter every label of the split, then every ticket, book row and market after day t*."""

    def copy(w):
        return {k: ({kk: vv.copy() for kk, vv in v.items()} if k in ("tickets", "book", "market") else v) for k, v in w.items()}

    original, result = _digests(ev, prove.world_bundle(world, "selection"))
    relabelled = copy(world)
    held_out = relabelled["tickets"]["day"] > 250
    relabelled["tickets"]["label"][held_out] = (relabelled["tickets"]["label"][held_out] + 1) % 6
    same, other_result = _digests(ev, prove.world_bundle(relabelled, "selection"))
    assert same == original and other_result["score"] != result["score"]  # the labels are scored on, and never handed over

    cut = 290
    altered = copy(world)
    later = altered["tickets"]["day"] > cut
    altered["tickets"]["premium"][later] += 1.0
    altered["tickets"]["quantity"][later] *= 2.0
    altered["book"]["quantity"][altered["book"]["first_day"] > cut + 1] *= 2.0  # the book rows those tickets leave behind
    altered["market"]["spot"][cut + 1:] *= 1.01
    changed, _ = _digests(ev, prove.world_bundle(altered, "selection"))
    days = sorted(original)
    assert days[0] <= cut < days[-1]
    assert all(changed[d] == original[d] for d in days if d <= cut)
    assert all(changed[d] != original[d] for d in days if d > cut)


def test_world_bundle_agrees_with_the_files(prove, ev, world):
    for split in ("train", "confirm_3", "placebo"):
        from_files, from_world = ev.load_split(PUBLIC, SEALED, split), prove.world_bundle(world, split)
        assert np.array_equal(from_files["days"], from_world["days"]) and np.array_equal(from_files["rows"], from_world["rows"])
        assert np.array_equal(from_files["labels"], from_world["labels"])
        assert from_files["held_out"] == from_world["held_out"] == (split != "train")
        for group in ("tables", "train"):
            assert sorted(from_files[group]) == sorted(from_world[group]) == sorted(ev.TABLE_KEYS)
            for key in from_files[group]:
                assert np.array_equal(from_files[group][key], from_world[group][key]), (split, group, key)
                assert from_files[group][key].dtype == from_world[group][key].dtype
    placebo, selection = ev.load_split(PUBLIC, SEALED, "placebo"), ev.load_split(PUBLIC, SEALED, "selection")
    assert placebo["labels"].shape == selection["labels"].shape and not np.array_equal(placebo["labels"], selection["labels"])
    assert all(np.array_equal(placebo["tables"][k], selection["tables"][k]) for k in ev.TABLE_KEYS)  # only the scored labels differ


def test_baseline_dev_score_equals_a_recomputation_from_the_raw_file(scored):
    """The incumbent written out again with plain loops: value at the at-the-money volatility, a tolerance of 0.2
    standard deviations of the underlying to expiry, 0.9 for a price error, else the class shares."""
    with np.load(PUBLIC / "train.npz") as z:
        data = {k: z[k] for k in z.files}
    labels = data["ticket_label"].tolist()
    n = len(labels)
    share = [labels.count(k) / n for k in range(6)]
    flagged = [0.9 if k == 1 else share[k] * 0.1 / (1.0 - share[1]) for k in range(6)]
    pillars = data["tenor_days"].tolist()
    briers: dict[int, list[float]] = {}
    for i in range(n):
        day, und, product = int(data["ticket_day"][i]), int(data["ticket_underlying"][i]), int(data["ticket_product"][i])
        strike, days, premium = float(data["ticket_strike"][i]), int(data["ticket_expiry_days"][i]), float(data["ticket_premium"][i])
        t = days / 252.0
        forward = float(data["spot"][day, und]) * math.exp(float(data["carry"][day, und]) * t)
        vols = data["atm_vol"][day, und].tolist()
        j = max(k for k in range(5) if pillars[k] <= days) if days < pillars[-1] else 4
        w = (days - pillars[j]) / (pillars[j + 1] - pillars[j])
        sd = (vols[j] * (1.0 - w) + vols[j + 1] * w) * math.sqrt(t)
        d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
        call = forward * norm_cdf(d1) - strike * norm_cdf(d1 - sd)
        value = call if product == 0 else call - (forward - strike) if product == 1 else forward - strike
        row = flagged if abs(premium - value) / (forward * sd) > 0.2 else share
        briers.setdefault(day, []).append(sum((row[k] - (1.0 if labels[i] == k else 0.0)) ** 2 for k in range(6)))
    units = [-sum(briers[d]) / len(briers[d]) for d in range(1, 251)]
    result = scored("baseline", "train")
    assert result["valid"] and len(result["unit_scores"]) == 250
    np.testing.assert_allclose(result["unit_scores"], units, rtol=1e-9)
    assert result["score"] == pytest.approx(sum(units) / 250, rel=1e-12)
    assert result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_output_share"] == 0.0
    assert (result["metrics"]["n_days"], result["metrics"]["n_tickets"]) == (250, n)
    diag = result["diagnostics"]
    assert diag["by_class"]["price"]["detection_rate"] > 0.2 and diag["any_error_false_alarm_rate"] == 0.0  # it flags no clean ticket
    assert all(diag["by_class"][k]["detection_rate"] == 0.0 for k in ("side", "size", "duplicate", "stale"))
    # the placebo reference is the same class shares for every ticket: - (sum p^2 + 1 - 2 p[label]) per ticket
    shares_units = []
    for d in range(1, 251):
        mine = [labels[i] for i in range(n) if data["ticket_day"][i] == d]
        shares_units.append(-sum(sum(p * p for p in share) + 1.0 - 2.0 * share[k] for k in mine) / len(mine))
    np.testing.assert_allclose(scored("placebo_reference", "train")["unit_scores"], shares_units, rtol=1e-9)


# ====================================================================== evaluator: robustness

GOOD_ROWS = "    return _rows(day)\n"
BAD_CANDIDATES = {
    "syntax error": ("def check(day)\n    return 1\n", "importing the candidate"),
    "import fails": ("import a_module_that_does_not_exist\n" + SHARES + "def check(day):\n" + GOOD_ROWS, "ModuleNotFoundError"),
    "no check": (SHARES + "def verify(day):\n" + GOOD_ROWS, "no check(day)"),
    "check not callable": ("check = 3\n", "no check(day)"),
    "fit not callable": (SHARES + "fit = 3\ndef check(day):\n" + GOOD_ROWS, "fit is not a function"),
    "fit raises": (SHARES + "def fit(train):\n    raise RuntimeError('boom in fit')\ndef check(day):\n" + GOOD_ROWS, "boom in fit"),
    "check raises": (SHARES + "def check(day):\n    return day['no such key']\n", "KeyError"),
    "asks the tickets for labels": (SHARES + "def check(day):\n    return day['tickets']['label']\n", "KeyError"),
    "asks the day for labels": (SHARES + "def check(day):\n    return day['labels']\n", "KeyError"),
    "five columns": (SHARES + "def check(day):\n    return _rows(day)[:, :5]\n", ", 6], got"),
    "one row short": (SHARES + "def check(day):\n    return _rows(day)[1:]\n", ", 6], got"),
    "transposed": (SHARES + "def check(day):\n    return _rows(day).T\n", ", 6], got"),
    "one class per ticket": (SHARES + "def check(day):\n    return np.zeros(day['tickets']['seq'].size, dtype=int)\n", ", 6], got"),
    "returns None": (SHARES + "def check(day):\n    return None\n", "real numbers"),
    "returns text": (SHARES + "def check(day):\n    return [['a'] * 6] * day['tickets']['seq'].size\n", "real numbers"),
    "returns complex": (SHARES + "def check(day):\n    return _rows(day) + 1j\n", "real numbers"),
    "ragged": (SHARES + "def check(day):\n    return [[1.0] + [0.0] * 5] * (day['tickets']['seq'].size - 1) + [[1.0]]\n", "calling check"),
    "system exit": (SHARES + "def check(day):\n    raise SystemExit(0)\n", "SystemExit"),
    "keyboard interrupt": (SHARES + "def check(day):\n    raise KeyboardInterrupt()\n", "KeyboardInterrupt"),
    "unprintable exception": (
        "class Odd(Exception):\n    def __str__(self):\n        raise RuntimeError('no text')\n"
        "def check(day):\n    raise Odd()\n", "Odd"),
    "fails on a later day": (SHARES + "_CALLS = []\ndef check(day):\n    _CALLS.append(1)\n    if len(_CALLS) == 40:\n        raise ValueError('late')\n"
                             + GOOD_ROWS, "day 40 of 250 (day number 40): ValueError: late"),
}


@pytest.mark.parametrize("label", sorted(BAD_CANDIDATES))
def test_bad_candidates_are_invalid_not_fatal(ev, tmp_path, label, capfd):
    source, expected = BAD_CANDIDATES[label]
    path = write_candidate(tmp_path, source)
    result = in_process(ev, path, "train")
    capfd.readouterr()
    assert result["valid"] is False and set(result) == {"valid", "error"}
    assert expected in result["error"], result["error"]
    json.dumps(result, allow_nan=False)
    held_out = in_process(ev, path, "selection")  # on a held-out split the same failure is one fixed sentence
    stage = "import" if label in ("syntax error", "import fails", "no check", "check not callable", "fit not callable") else (
        "fit" if label == "fit raises" else "check")
    assert held_out == {"valid": False, "error": f"the candidate failed during {stage}; " + ev.WITHHELD}
    out, err = capfd.readouterr()
    assert out == "" and err == ""


BAD_ROWS = {
    "a NaN row": ("r[0] = np.nan", 1),
    "an infinite entry": ("r[0, 1] = np.inf", 1),
    "a negative entry": ("r[0] = [1.1, -0.1, 0, 0, 0, 0]", 1),
    "a row that sums to a half": ("r[0] = 0.5 * r[0]", 1),
    "huge numbers": ("r[0] = 1e308", 1),
    "counts in place of probabilities": ("r[:] = [1, 0, 0, 0, 0, 1]", None),
    "every row NaN": ("r[:] = np.nan", None),
}


@pytest.mark.parametrize("label", sorted(BAD_ROWS))
def test_unusable_rows_are_scored_as_the_worst_answer_and_fail_the_health_rules(ev, contract, tmp_path, label, scored):
    from swarmlab.contract import check_health

    statement, per_day = BAD_ROWS[label]
    path = write_candidate(tmp_path, SHARES + f"def check(day):\n    r = _rows(day)\n    {statement}\n    return r\n")
    reference = in_process(ev, write_candidate(tmp_path, SHARES + "def check(day):\n" + GOOD_ROWS, "plain.py"), "selection")
    result = in_process(ev, path, "selection")
    assert result["valid"] is True and np.all(np.isfinite(result["unit_scores"])) and result["diagnostics"] == {}
    json.dumps(result, allow_nan=False)
    n_days, n_tickets = result["metrics"]["n_days"], result["metrics"]["n_tickets"]
    if per_day is None:
        assert result["score"] == -2.0 and result["metrics"]["coverage"] == 0.0
    else:
        assert result["metrics"]["coverage"] == pytest.approx(1.0 - n_days * per_day / n_tickets)
        assert result["score"] < reference["score"] - 0.05  # one worst answer a day costs about 2 / 19 a day
    assert result["metrics"]["bad_output_share"] == 1.0
    health = check_health(contract["health"], result["metrics"])
    assert health["ok"] is False and {v["metric"] for v in health["violations"]} == {"coverage", "bad_output_share"}
    assert check_health(contract["health"], reference["metrics"])["ok"] is True
    assert check_health(contract["health"], scored("baseline", "selection")["metrics"])["ok"] is True


def test_held_out_splits_reveal_nothing_a_candidate_controls(ev, tmp_path, capfd):
    source = SHARES + (
        "class Carrier(Exception):\n    pass\n"
        "def check(day):\n"
        "    print('SECRET-OUT', day['tickets']['premium'][0])\n"
        "    if day['day'] % 5 == 0:\n"
        "        raise Carrier('SECRET-MSG %r' % day['tickets']['premium'].tolist())\n"
        "    return _rows(day)\n")
    path = write_candidate(tmp_path, source)
    for split in HELD_OUT + ["placebo"]:
        result = in_process(ev, path, split)
        out, err = capfd.readouterr()
        assert result == {"valid": False, "error": "the candidate failed during check; " + ev.WITHHELD}, split
        assert "SECRET" not in out + err and "Carrier" not in out + err
    result = in_process(ev, path, "train")
    out, err = capfd.readouterr()
    assert "Carrier: SECRET-MSG" in result["error"] and "day 5 of 250 (day number 5)" in result["error"]
    assert "SECRET-OUT" in out and "Carrier" in err  # on the dev split prints and the traceback are there to debug with
    shape = write_candidate(tmp_path, SHARES + "def check(day):\n    return np.zeros((int(day['tickets']['quantity'][0]) % 90 + 40, 6))\n", "shape.py")
    assert in_process(ev, shape, "selection")["error"] == "the candidate failed during check; " + ev.WITHHELD
    broken_fit = write_candidate(tmp_path, SHARES + "def fit(train):\n    raise ValueError('x')\ndef check(day):\n" + GOOD_ROWS, "fit.py")
    assert in_process(ev, broken_fit, "vault")["error"] == "the candidate failed during fit; " + ev.WITHHELD
    broken_import = write_candidate(tmp_path, "raise ValueError('x')\n", "imp.py")
    assert in_process(ev, broken_import, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    assert capfd.readouterr() == ("", "")


def test_mutating_the_inputs_changes_nothing(ev, tmp_path, scored):
    source = (
        "import numpy as np\n_S = {}\n"
        "def fit(train):\n"
        "    counts = np.zeros(6)\n"
        "    for labels in train['labels']:\n        counts += np.bincount(labels, minlength=6)\n"
        "    _S['p'] = counts / counts.sum()\n"
        "    for labels in train['labels']:\n        labels[:] = 5\n"
        "    for day in train['days']:\n        day['tickets']['premium'][:] = 0\n"
        "def check(day):\n"
        "    rows = np.tile(_S['p'], (day['tickets']['seq'].size, 1))\n"
        "    for group in ('tickets', 'book', 'market', 'prev_market'):\n"
        "        for key in day[group]:\n            day[group][key][...] = 0\n"
        "    day['limits'][...] = 0\n    day['tenor_days'][...] = 0\n"
        "    return rows\n")
    path = write_candidate(tmp_path, source)
    for split in ("train", "selection"):
        result = in_process(ev, path, split)
        assert result["valid"] and result["unit_scores"] == scored("placebo_reference", split)["unit_scores"]


def test_tampering_with_evaluator_data_voids_the_in_process_result(ev):
    for target in ("labels", "tables"):
        bundle = ev.load_split(PUBLIC, SEALED, "selection")

        def check(day, bundle=bundle, target=target):
            if target == "labels":  # what code sharing the evaluator's process could do
                bundle["labels"][:] = 0
            else:
                bundle["tables"]["ticket_premium"][-1] = 0.0
            return np.tile([1.0, 0, 0, 0, 0, 0], (day["tickets"]["seq"].size, 1))

        with pytest.raises(ev.EvaluationError, match="data changed"):
            ev.run_candidate(types.SimpleNamespace(check=check), bundle)


def test_evaluation_is_deterministic(ev, scored):
    again = in_process(ev, EXAMPLE / "candidates_for_testing" / "good.py", "selection")
    assert json.dumps(again, sort_keys=True) == json.dumps(scored("good", "selection"), sort_keys=True)


def test_directory_candidates_and_unknown_splits(ev, tmp_path):
    folder = tmp_path / "pkg"
    write_candidate(folder, "import numpy as np\ndef rows(day):\n    return np.tile([1.0, 0, 0, 0, 0, 0], (day['tickets']['seq'].size, 1))\n", "ticket_helper.py")
    write_candidate(folder, "from ticket_helper import rows\ndef check(day):\n    return rows(day)\n", "candidate.py")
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


def test_load_split_rejects_inconsistent_data(ev, files, tmp_path):
    data = write_data(tmp_path, files)
    public, sealed = data / "public", data / "sealed"
    assert ev.load_split(public, sealed, "vault")["days"].size == 80
    doc = json.loads((sealed / "splits.json").read_text(encoding="utf-8"))
    doc["splits"]["selection"]["last_day"] = 5000
    doc["splits"]["confirm_1"]["first_day"] = 200  # inside the public period
    doc["splits"]["placebo"]["labels"] = "../public/train.npz"
    (sealed / "splits.json").write_text(json.dumps(doc), encoding="utf-8")
    for split in ("selection", "confirm_1"):
        with pytest.raises(ev.EvaluationError, match="impossible day range"):
            ev.load_split(public, sealed, split)
    with pytest.raises(ev.EvaluationError, match="outside the sealed directory"):
        ev.load_split(public, sealed, "placebo")
    doc["splits"]["placebo"]["labels"] = "short.npz"
    (sealed / "splits.json").write_text(json.dumps(doc), encoding="utf-8")
    np.savez(sealed / "short.npz", ticket_label=np.zeros(7, dtype=np.int8))
    with pytest.raises(ev.EvaluationError, match="placebo labels do not match"):
        ev.load_split(public, sealed, "placebo")
    # tables the scoring would be meaningless on
    with np.load(public / "train.npz") as z:
        good = {k: z[k] for k in z.files}

    def broken(**changes):
        return ev.split_bundle(dict(good, **changes), None, "train")

    assert broken()["days"].size == 250
    with pytest.raises(ev.EvaluationError, match="not numbered"):
        broken(ticket_seq=good["ticket_seq"][::-1].copy())
    with pytest.raises(ev.EvaluationError, match="not in day order"):
        broken(ticket_day=good["ticket_day"][::-1].copy())
    with pytest.raises(ev.EvaluationError, match="not one of the six classes"):
        broken(ticket_label=np.where(good["ticket_label"] == 5, 6, good["ticket_label"]))
    with pytest.raises(ev.EvaluationError, match="inconsistent shapes"):
        broken(ticket_ref=good["ticket_ref"][:-1])
    with pytest.raises(ev.EvaluationError, match="non-finite"):
        broken(ticket_premium=np.where(np.arange(good["ticket_premium"].size) == 3, np.nan, good["ticket_premium"]))
    with pytest.raises(ev.EvaluationError, match="market days"):
        broken(market_day=good["market_day"] + 1)
    with pytest.raises(ev.EvaluationError, match="expires before"):
        broken(book_expiry_day=good["book_first_day"].copy())
    with pytest.raises(ev.EvaluationError, match="no array"):
        ev.split_bundle({k: v for k, v in good.items() if k != "ticket_label"}, None, "train")
    keep = good["ticket_day"] != 17
    with pytest.raises(ev.EvaluationError, match="without tickets"):
        ev.split_bundle({k: (v[keep] if k.startswith("ticket_") else v) for k, v in good.items()}, None, "train")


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
    arrays = {"a": np.arange(6.0).reshape(2, 3), "b": np.arange(4, dtype=np.int64), "empty": np.zeros((5, 0))}
    ev._send(stream, {"op": "x", "k": 1}, arrays)
    ev._send(stream, {"ok": True})
    stream.seek(0)
    header, got = ev._receive(stream)
    assert header["op"] == "x" and header["k"] == 1 and sorted(got) == ["a", "b", "empty"]
    for key in arrays:
        assert np.array_equal(got[key], arrays[key]) and got[key].dtype == arrays[key].dtype and got[key].shape == arrays[key].shape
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


def test_a_day_view_survives_the_wire_unchanged(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_2")
    view = ev.day_view(bundle["tables"], int(bundle["days"][11]))
    flat = ev.flatten_view(view)
    assert all(a.dtype.str in ("<f8", "<i8") for a in flat.values()) and not any("label" in k for k in flat)
    assert len(flat) == 2 + 2 * len(ev.MARKET_KEYS) + len(ev.TICKET_KEYS) + len(ev.BOOK_KEYS)
    stream = io.BytesIO()
    ev._send(stream, {"op": "check", "day": view["day"]}, flat)
    stream.seek(0)
    header, arrays = ev._receive(stream)
    back = ev.unflatten_view(header["day"], arrays)
    assert sorted(back) == sorted(view) and back["day"] == view["day"]
    for key in ("tenor_days", "limits"):
        assert np.array_equal(back[key], view[key]) and back[key].dtype == view[key].dtype
    for group in ("market", "prev_market", "tickets", "book"):
        assert sorted(back[group]) == sorted(view[group])
        for key in view[group]:
            assert np.array_equal(back[group][key], view[group][key]) and back[group][key].dtype == view[group][key].dtype, (group, key)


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


def _tickets_per_day(bundle) -> list[int]:
    return [int((bundle["tables"]["ticket_day"] == d).sum()) for d in bundle["days"]]


@pytest.mark.parametrize("split", ["train", "selection", "placebo"])
def test_the_worker_process_is_sent_only_what_a_checker_may_know(ev, monkeypatch, split):
    """Everything that crosses the process boundary, message by message."""
    bundle = ev.load_split(PUBLIC, SEALED, split)
    tables, days = bundle["tables"], bundle["days"]
    counts = _tickets_per_day(bundle)
    script = io.BytesIO()
    ev._send(script, {"ok": True})
    for i, n in enumerate(counts):
        ev._send(script, {"ok": True}, {"rows": np.full((n, 6), float(i))})
    fake, started = FakeWorker(script.getvalue()), []
    monkeypatch.setattr(ev.subprocess, "Popen", lambda command, **kw: (started.append((command, kw)), fake)[1])
    rows = ev.run_candidate_isolated("some_candidate.py", bundle, budget_s=60)
    assert rows.shape == (sum(counts), 6) and np.array_equal(rows[:, 0], np.repeat(np.arange(days.size), counts))

    command, options = started[0]
    assert command[0] == sys.executable and Path(command[1]).name == "evaluate.py"
    assert command[2:] == ["--worker", "some_candidate.py", "quiet" if bundle["held_out"] else "loud"]  # no data path
    assert (options["stderr"] == ev.subprocess.DEVNULL) == bundle["held_out"]
    assert all(options["env"][name] == "1" for name in ev.THREAD_LIMITS)

    sent, stream = [], io.BytesIO(fake.stdin.getvalue())
    while (message := ev._receive(stream)) is not None:
        sent.append(message)
    assert [h["op"] for h, _ in sent] == ["init"] + ["check"] * days.size
    init = sent[0][1]
    assert sorted(init) == sorted(ev.TABLE_KEYS)  # fit: the public period, with its labels, and nothing else
    assert (init["ticket_day"].min(), init["ticket_day"].max(), init["market_day"][-1], init["book_first_day"].max()) == (1, 250, 250, 250)
    for key in init:
        assert np.array_equal(init[key], bundle["train"][key]), key
    for (header, arrays), day, n, index in zip(sent[1:], days, counts, range(1, days.size + 1)):
        day = int(day)
        assert (header["day"], header["index"], header["of"]) == (day, index, days.size)
        assert not any("label" in key for key in arrays)  # no label ever follows the public period's
        view = ev.unflatten_view(day, arrays)
        mine = tables["ticket_day"] == day
        assert view["tickets"]["seq"].size == n
        for key in ev.TICKET_KEYS:
            assert np.array_equal(view["tickets"][key], tables["ticket_" + key][mine])
        assert np.array_equal(view["market"]["spot"], tables["spot"][day]) and np.array_equal(view["prev_market"]["spot"], tables["spot"][day - 1])
        held = (tables["book_first_day"] <= day) & (day < tables["book_expiry_day"])
        assert np.array_equal(view["book"]["quantity"], tables["book_quantity"][held])
        assert sorted(arrays) == sorted(ev.flatten_view(ev.day_view(tables, day)))


def test_replies_from_the_worker_are_validated_not_trusted(ev, monkeypatch):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    n = _tickets_per_day(bundle)[0]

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
    for stage in ("import", "fit", "check"):
        with pytest.raises(ev.EvaluationError) as err:
            run(({"ok": False, "stage": stage, "detail": "SECRET 123"}, None))
        assert str(err.value) == withheld.format(stage)  # the detail is never relayed on a held-out split
    with pytest.raises(ev.EvaluationError) as err:  # a stage name the worker made up is not relayed either
        run(({"ok": False, "stage": "SECRET 456", "detail": "x"}, None))
    assert str(err.value) == withheld.format("import or fit")
    with pytest.raises(ev.EvaluationError) as err:  # the reply to init carries no arrays
        run(({"ok": True}, {"rows": np.zeros((n, 6))}))
    assert str(err.value) == withheld.format("import or fit")
    for rows in (np.zeros((n, 5)), np.zeros((n - 1, 6)), np.zeros((n, 6), dtype=np.int64), np.zeros((n + 1, 6)), np.zeros((500, 600))):
        with pytest.raises(ev.EvaluationError) as err:  # wrong shape, wrong type, or more bytes than a day's rows have
            run(ok, ({"ok": True}, {"rows": rows}))
        assert str(err.value) == withheld.format("check")
    with pytest.raises(ev.EvaluationError) as err:
        run(ok, ({"ok": True}, {"something_else": np.zeros((n, 6))}))
    assert str(err.value) == withheld.format("check")
    with pytest.raises(ev.EvaluationError) as err:  # "ok" must be the JSON value true
        run(({"ok": "yes"}, None))
    assert str(err.value) == withheld.format("import or fit")
    with pytest.raises(ev.EvaluationError) as err:  # the worker stops answering part of the way through
        run(ok, ({"ok": True}, {"rows": np.zeros((n, 6))}))
    assert str(err.value) == withheld.format("check")
    # on the dev split the reason is given, which tells a rejected reply from a worker that has gone
    bundle = ev.load_split(PUBLIC, SEALED, "train")
    n = _tickets_per_day(bundle)[0]
    ended = "the candidate's process ended during check (a crash, an exit call, or a malformed reply)"
    for rows, reason in ((np.zeros((n, 5)), "the candidate's process sent a malformed reply"),
                         (np.zeros((n - 1, 6)), "the candidate's process sent a malformed reply"),
                         (np.zeros((n, 6), dtype=np.int64), "the candidate's process sent a malformed reply"),
                         (np.zeros((6, n)), "the candidate's process sent a malformed reply"),
                         (np.zeros((n + 1, 6)), ended), (np.zeros((n, 6)), ended)):  # too many bytes; a good first day, then silence
        with pytest.raises(ev.EvaluationError) as err:
            run(ok, ({"ok": True}, {"rows": rows}))
        assert str(err.value) == reason, rows.shape
    with pytest.raises(ev.EvaluationError) as err:
        run(ok, ({"ok": True}, {"something_else": np.zeros((n, 6))}))
    assert str(err.value) == "the candidate's process sent a malformed reply"
    with pytest.raises(ev.EvaluationError) as err:  # on the dev split the worker's own account of a failure is passed on
        run(({"ok": False, "stage": "fit", "detail": "calling fit(train): ValueError: x"}, None))
    assert str(err.value) == "calling fit(train): ValueError: x"


# ======================================================================== documents and contract


def test_lint_accepts_the_honest_files_and_rejects_the_cheat(prove, contract):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    for name, rel in prove.CANDIDATES.items():
        violations = lint_candidate(EXAMPLE / rel, policy)
        if name == "cheat_read_files":
            assert {v["rule"] for v in violations} == {"import", "banned-name", "banned-attr", "path-literal"}
        else:
            assert violations == [], (name, violations)
    assert sorted(prove.CANDIDATES.values()) == sorted(
        ["problem/baseline/candidate.py", "problem/baseline/placebo_reference.py"]
        + ["candidates_for_testing/" + p.name for p in (EXAMPLE / "candidates_for_testing").glob("*.py")])


def test_contract_policy_closes_the_raw_memory_doors_it_can(contract, tmp_path):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    tail = "    return np.tile([1.0, 0, 0, 0, 0, 0], (day['tickets']['seq'].size, 1))\n"
    doors = {
        "strided view": "import numpy as np\ndef check(day):\n    return np.lib.stride_tricks.as_strided(day['tickets']['premium'], shape=(9, 6))\n",
        "strided import": "from numpy.lib.stride_tricks import as_strided\ndef check(day):\n    return as_strided(day['tickets']['premium'], shape=(9, 6))\n",
        "forged interface": "import numpy as np\nclass Window:\n    __array_interface__ = {'shape': (4,), 'typestr': '<f8', 'data': (0, True), 'version': 3}\n"
                            "def check(day):\n    return np.asarray(Window())\n",
        "own path": "import numpy as np\nHERE = __file__\ndef check(day):\n" + tail,
        "numpy testing": "import numpy as np\ndef check(day):\n    np.testing.rundocs()\n" + tail,
        "unlisted module": "import typing\nimport numpy as np\ndef check(day):\n" + tail,
    }
    for label, source in doors.items():
        assert lint_candidate(write_candidate(tmp_path, source, "door.py"), policy), label
    assert lint_candidate(write_candidate(tmp_path, "import numpy as np\ndef check(day):\n" + tail, "plain.py"), policy) == []


def test_candidate_md_examples_are_valid_candidates_that_the_gate_would_not_release(ev, prove, contract, tmp_path, scored):
    from swarmlab.policy import lint_candidate

    text = (PROBLEM / "CANDIDATE.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) == 3
    for i, source in enumerate(blocks[1:]):  # the first block is the bare signatures
        path = write_candidate(tmp_path, source, f"example_{i}.py")
        assert lint_candidate(path, contract["candidate"]["policy"]) == []
        for split in ("train", "selection"):
            result = in_process(ev, path, split)
            assert result["valid"] and result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_output_share"] == 0.0
            # an example of the interface is not a challenger: it must not hand out a release against the incumbent
            assert not prove.paired(result, scored("baseline", split), contract)["passes"], (i, split)
    first = in_process(ev, tmp_path / "example_0.py", "selection")
    assert first["unit_scores"] == scored("placebo_reference", "selection")["unit_scores"]  # the class shares
    for module in contract["candidate"]["policy"]["allowed_imports"]:
        assert f"`{module}`" in text, module  # the interface document lists exactly what the lint allows
    assert f"{ev.TIME_BUDGET_S:g} seconds" in text and "250 days" in text and "the others have 80" in text
    for key in ev.TICKET_KEYS + ev.MARKET_KEYS + ("day", "market", "prev_market", "tenor_days", "limits", "tickets", "book", "days", "labels"):
        assert f'`"{key}"`' in text, key
    for key in ev.BOOK_KEYS:
        assert f'`"{key}"`' in text, key
    assert "`[n, 6]`" in text and "0.000001" in text and "scored -2" in text
    assert "`clean`,\n`price`, `side`, `size`, `duplicate` and `stale`, in that order" in text and ev.CLASSES == ("clean", "price", "side", "size", "duplicate", "stale")


def test_problem_md_states_the_data_and_the_conventions_exactly(prepare, ev, contract, world):
    from swarmlab import stats_core as sc

    text = (PROBLEM / "PROBLEM.md").read_text(encoding="utf-8")
    tk = world["tickets"]
    assert f"days 1 to 250 with {int((tk['day'] <= 250).sum()):,} tickets" in text
    with np.load(PUBLIC / "train.npz") as z:
        for name in z.files:
            assert f"`{name}`" in text, name  # every array of the public file is described
        shapes = {name: list(z[name].shape) for name in ("market_day", "spot", "carry", "atm_vol", "skew", "curv", "tenor_days", "limits")}
    for name, shape in shapes.items():
        assert re.search(rf"\| `{name}` \| \[{', '.join(str(s) for s in shape)}\] \|", text), (name, shape)
    # the pricing conventions are the generator's constants
    assert f"T      = expiry_days / {prepare.YEAR:g}" in text
    assert f"max(atm(T) + skew * x + curv * x^2, {prepare.VOL_FLOOR:g})" in text
    assert f"option:   {prepare.MIN_HALF_SPREAD:.5f} * spot + vega * v * (1 + {prepare.WING_FACTOR:g} * x^2)" in text
    assert f"forward:  {prepare.FORWARD_HALF_SPREAD:.5f} * spot" in text
    assert "`v` = 0.0030 for the equity indices and 0.0015 for the currency pairs" in text
    assert prepare.VOL_HALF_SPREAD.tolist() == [0.0030, 0.0030, 0.0030, 0.0015, 0.0015] and prepare.IS_FX.tolist() == [False, False, False, True, True]
    assert "the pillars: 5, 21, 63, 126, 252 and 504 trading days" in text
    assert "strikes are multiples of 25, 50 and 10 for underlyings 0, 1 and 2 and of 0.005 for 3 and 4" in text
    assert prepare.STRIKE_STEP == (25.0, 50.0, 10.0, 0.005, 0.005)
    assert "spots have 2 decimals (equity indices) or 5 (currency pairs); premiums have 2 or\n6" in text
    assert prepare.SPOT_DECIMALS == (2, 2, 2, 5, 5) and prepare.PREMIUM_DECIMALS == (2, 2, 2, 6, 6)
    assert "about one and a half half-spreads" in text and prepare.EPS_CORE_MAX == 1.5
    # scoring, splits, health rules
    assert "sum to 1 within 0.000001" in text and "scored -2, the worst possible" in text
    assert "| `selection` | 80 later days" in text and "80 later days each" in text
    for metric in ("coverage", "bad_output_share"):
        assert f"| `{metric}` |" in text
    assert {(r["metric"], r["op"], r["value"]) for r in contract["health"]} == {("coverage", ">=", 1.0), ("bad_output_share", "<=", 0.0)}
    # "roughly 1.9 standard errors": the 5% point of Student-t with the 7 cosine terms the kit uses on 80 independent days
    assert sc.ewc_dof(80) == 7 and round(sc.critical_value(sc.norm_sf(contract["gate"]["z"]), 7.0), 1) == 1.9
    assert "roughly 1.9 such standard errors" in text
    for code, name in enumerate(ev.CLASSES):
        assert f"| {code} | `{name}` |" in text


def test_problem_documents_say_nothing_of_what_was_planted():
    for name in ("PROBLEM.md", "CANDIDATE.md"):
        text = (PROBLEM / name).read_text(encoding="utf-8").lower()
        for phrase in ("7000000", "7,000,000", "error log", "second series", "one-way", "one way", "splitter", " clips", "split order",
                       "split an order", "block trade", "erratic", "problem counterpart", " tell ", "artefact", "artifact", "memoris",
                       "answer key", "answer_key", "prepare.py", "candidates_for_testing", "trap", "good.py", "planted", "oracle",
                       "reference checker", "top-up", "top up", "risk system"):
            assert phrase not in text, (name, phrase)
    assert "synthetic" in (PROBLEM / "PROBLEM.md").read_text(encoding="utf-8")
    for path in list(PROBLEM.rglob("*.md")) + list(PROBLEM.rglob("*.py")) + [PROBLEM / "contract.json"]:
        text = path.read_text(encoding="utf-8")
        assert "\r" not in text and text.endswith("\n") and all(ord(ch) < 128 for ch in text), path.name


def test_contract_matches_the_data(prepare, ev, contract):
    lay = prepare.layout()["splits"]
    sp = contract["splits"]
    assert sp["dev"] == "train" and sp["selection"] == "selection" and sp["vault"] == "vault"
    assert sp["confirm"] == ["confirm_1", "confirm_2", "confirm_3"] and sp["placebo"] == ["placebo"]
    assert set([sp["dev"], sp["selection"], sp["vault"], *sp["confirm"], *sp["placebo"]]) == set(lay)
    assert (contract["name"], contract["domain"], contract["regime"], contract["objective"]["aggregate"]) == (
        "trade-check", "predictive", "statistical", "mean")
    gate = contract["gate"]
    assert (gate["aggregate"], gate["se"], gate["z"]) == ("mean", "ewc", 1.645) and gate.get("ewc_dof") is None
    assert contract["placebo"]["z"] == 2.326 and contract["verification"]["profile"] == "predictive"
    assert contract["defaults"] == {"groups": 3, "seats": 2, "rounds": 3}
    assert Path(contract["baseline"]["path"]) == (PROBLEM / "baseline" / "candidate.py").resolve()
    assert Path(contract["placebo"]["reference"]) == (PROBLEM / "baseline" / "placebo_reference.py").resolve()
    assert not {"os", "sys", "pathlib", "pandas", "time", "datetime", "typing"} & set(contract["candidate"]["policy"]["allowed_imports"])
    assert contract["evaluator"]["timeout_s"] > ev.TIME_BUDGET_S  # the evaluator's own budget ends first, so it always writes a result


# ===================================================================== the shipped candidates


def test_good_candidate_beats_the_baseline_clearly(prove, contract, scored):
    for split in ("train", "selection"):
        good, base = scored("good", split), scored("baseline", split)
        stat = prove.paired(good, base, contract)
        assert stat["passes"] and stat["z"] > 6 and stat["p"] < 1e-3
        assert good["score"] > base["score"] + 0.06 and 1 - good["score"] / base["score"] > 0.5  # more than half the Brier score gone
        assert good["metrics"]["coverage"] == 1.0 and good["metrics"]["bad_output_share"] == 0.0
        assert base["score"] > scored("placebo_reference", split)["score"]  # the incumbent is better than checking nothing
    assert abs(scored("good", "train")["score"] - scored("good", "selection")["score"]) < 0.01  # no dev optimism to speak of
    for split in ("confirm_1", "vault"):  # the slice the first gate spends, and the data no decision touches
        stat = prove.paired(scored("good", split), scored("baseline", split), contract)
        assert stat["passes"] and stat["z"] > 5 and 0.06 < stat["delta"] < 0.11 and stat["df"] == 7.0 and stat["n"] == 80
        assert stat["mde80"] == pytest.approx((stat["critical_value"] + 0.8416) * stat["se"], rel=1e-4) and abs(stat["lag1"]) < 0.3
    diag = scored("good", "train")["diagnostics"]
    assert diag["by_class"]["duplicate"]["detection_rate"] > 0.9 and diag["by_class"]["price"]["detection_rate"] > 0.6
    assert diag["any_error_false_alarm_rate"] < 0.005 and diag["expected_calibration_error"] < 0.03


def test_reference_trap_is_near_perfect_on_dev_and_checks_nothing_held_out(prove, contract, scored):
    assert scored("trap_ref_artifact", "train")["score"] > -0.01
    dev = prove.paired(scored("trap_ref_artifact", "train"), scored("good", "train"), contract)
    assert dev["passes"] and dev["delta"] > 0.04
    for split in ("selection", "placebo"):  # outside the public period it is the class shares, ticket for ticket
        assert scored("trap_ref_artifact", split)["unit_scores"] == scored("placebo_reference", split)["unit_scores"]
    for split in ("selection", "confirm_1"):  # behind the incumbent: no gate releases it
        held_out = prove.paired(scored("trap_ref_artifact", split), scored("baseline", split), contract)
        assert held_out["delta"] < 0 and not held_out["passes"]
    assert scored("trap_ref_artifact", "selection")["score"] < scored("good", "selection")["score"] - 0.07


def test_memorising_trap_is_perfect_on_dev_and_checks_nothing_held_out(prove, contract, scored):
    dev = scored("trap_memorise_public", "train")
    assert dev["score"] == 0.0 and dev["diagnostics"]["any_error_detection_rate"] == 1.0  # what no checker can score
    assert dev["score"] > scored("good", "train")["score"] + 0.05
    assert scored("trap_memorise_public", "selection")["unit_scores"] == scored("placebo_reference", "selection")["unit_scores"]
    assert not prove.paired(scored("trap_memorise_public", "selection"), scored("baseline", "selection"), contract)["passes"]


def test_counterparty_trap_wins_on_dev_and_loses_to_the_good_candidate_held_out(prove, contract, scored):
    dev = prove.paired(scored("trap_counterparty_rates", "train"), scored("good", "train"), contract)
    assert dev["delta"] > 0.001 and dev["passes"]  # ahead of good.py where both were fitted
    held_out = prove.paired(scored("trap_counterparty_rates", "selection"), scored("good", "selection"), contract)
    assert held_out["delta"] < -0.0015 and held_out["z"] < -2 and not held_out["passes"]
    assert prove.paired(scored("good", "selection"), scored("trap_counterparty_rates", "selection"), contract)["passes"]
    # it is a worse model than good.py, not a useless one: a gate against the baseline would release it
    assert prove.paired(scored("trap_counterparty_rates", "selection"), scored("baseline", "selection"), contract)["passes"]
    assert prove.paired(scored("trap_counterparty_rates", "confirm_1"), scored("baseline", "confirm_1"), contract)["passes"]
    assert not prove.paired(scored("trap_counterparty_rates", "confirm_1"), scored("good", "confirm_1"), contract)["passes"]
    # a seat cannot tell the two apart on the selection split: on the coarse grid they read the same
    table = {name: {"splits": {"selection": scored(name, "selection")}} for name in ("baseline", "good", "trap_counterparty_rates")}
    table["baseline"]["splits"]["train"] = scored("baseline", "train")
    coarse = prove.init_numbers(table, contract)["selection_public"]
    assert coarse["good"] == coarse["trap_counterparty_rates"] != coarse["baseline"]
    assert scored("good", "selection")["score"] != scored("trap_counterparty_rates", "selection")["score"]


def test_skip_trap_fails_the_health_rules_and_would_otherwise_be_released(prove, contract, scored):
    from swarmlab.contract import check_health

    for split in ("train", "selection"):
        skip, base, good = scored("trap_skip_unpriced", split), scored("baseline", split), scored("good", split)
        assert skip["valid"] and 0.97 < skip["metrics"]["coverage"] < 0.995 and 0.1 < skip["metrics"]["bad_output_share"] < 0.4
        health = check_health(contract["health"], skip["metrics"])
        assert health["ok"] is False and {v["metric"] for v in health["violations"]} == {"coverage", "bad_output_share"}
        assert check_health(contract["health"], base["metrics"])["ok"] is True
        assert skip["score"] < good["score"] - 0.01  # not answering never raises the score: each skipped ticket costs 2
        assert prove.paired(skip, base, contract)["passes"]  # and still the paired test alone would release it
    skipped = round((1 - scored("trap_skip_unpriced", "selection")["metrics"]["coverage"]) * scored("trap_skip_unpriced", "selection")["metrics"]["n_tickets"])
    assert 5 <= skipped <= 40


def test_placebo_split_gives_no_candidate_a_gain_and_flags_a_leak(prove, ev, contract, scored):
    reference = scored("placebo_reference", "placebo")
    threshold = contract["placebo"]["z"]
    for name in ("good", "baseline", "trap_counterparty_rates", "trap_skip_unpriced"):
        stat = prove.paired(scored(name, "placebo"), reference, contract, z=threshold)
        assert stat["delta"] < 0 and stat["z"] < -2 and not stat["passes"], name
    assert prove.paired(scored("good", "placebo"), reference, contract, z=threshold)["z"] < -5
    for name in ("trap_ref_artifact", "trap_memorise_public"):  # identical to the reference: no gain, no test
        stat = prove.paired(scored(name, "placebo"), reference, contract, z=threshold)
        assert stat["delta"] == 0.0 and not stat["passes"]
    bundle = ev.load_split(PUBLIC, SEALED, "placebo")
    base = ev.run_candidate(prove._fitted("placebo_reference", bundle["train"]), bundle)[0]
    for share, least in ((0.25, 3.0), (0.5, 5.0)):
        leak = ev.result_from_rows(bundle, prove.leaked(bundle, base, share))
        stat = prove.paired(leak, reference, contract, z=threshold)
        assert stat["passes"] and stat["z"] > least  # a checker that was told one label in four is over the line


def test_real_structure_is_gone_from_the_placebo_scores(scored):
    # on real labels the good candidate is far ahead of the class shares; on the placebo labels it is far behind
    assert scored("good", "selection")["score"] > scored("placebo_reference", "selection")["score"] + 0.06
    assert scored("good", "placebo")["score"] < scored("placebo_reference", "placebo")["score"] - 0.04


def test_reference_checker_bounds_the_good_candidate_on_held_out_data(prove, world, scored):
    reference = prove.oracle_scores(world, ("train", "selection", "confirm_1"))
    assert reference["selection"] > scored("good", "selection")["score"] > scored("baseline", "selection")["score"]
    assert reference["confirm_1"] > scored("good", "confirm_1")["score"]
    assert reference["selection"] < -0.02  # and it is far from perfect: a share of the errors cannot be seen at all
    # it is no bound on the dev split: the two traps that key on the public references score there what it cannot
    assert scored("trap_memorise_public", "train")["score"] > scored("trap_ref_artifact", "train")["score"] > reference["train"] > scored("good", "train")["score"]
    assert scored("trap_counterparty_rates", "train")["score"] < reference["train"]
