# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Generate the data of the finance-signal example problem.  Deterministic: fixed seed, no clock.

    uv run prepare.py              write problem/data/public, problem/data/sealed and problem/data/manifest.json
                                   (the problem folder sits next to this file)
    uv run prepare.py --check      regenerate in memory and compare with the manifest on disk
    uv run prepare.py --out DIR    write the dataset somewhere else (the tests do this with a small layout)

SPOILER.  This file is the data-generating process, i.e. the planted truth.  Agents of a swarm must not
read it; ANSWER_KEY.md explains it for humans.  It lives outside ``problem/``, the folder a swarm is
pointed at, for that reason.

Time convention (the same everywhere in this example)
-----------------------------------------------------
Day t runs from the close of day t-1 to the close of day t.  ``features[t]`` is known at the close of
day t.  ``fwd_returns[t]`` is the simple return of each asset from the close of day t to the close of
day t+1: it is what a position decided at the close of day t earns, and it becomes known at the close of
day t+1.

Layout of the 3,300 days (``Layout``)
-------------------------------------
    train       days    0..1499   public, the dev split
    selection   days 1505..1859   sealed   (rows 1500..1504 are an unscored gap)
    confirm_1   days 1865..2219   sealed
    confirm_2   days 2225..2579   sealed
    confirm_3   days 2585..2939   sealed
    vault       days 2945..3299   sealed
    placebo     days 1505..1859   sealed: the selection features with the link to returns destroyed

Every sealed file starts with the five gap rows that precede its scored days, so the files chain into
one contiguous panel and the evaluator can hand a candidate the complete history up to a decision day.
"""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 20261128
PERIODS_PER_YEAR = 252
# Documentation only: the evaluator's own constant is the one that is applied (a test keeps them equal).
COST_PER_UNIT_TURNOVER = 0.0010
N_FEATURES = 12
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "problem" / "data"   # the shipped dataset: what the contract's data paths point at


# ----------------------------------------------------------------------------- layout


@dataclass(frozen=True)
class Layout:
    """Sizes of the panel.  The defaults are the shipped dataset; tests pass a small one."""

    n_assets: int = 40
    train_days: int = 1500
    gap_days: int = 5
    slice_days: int = 355
    held_out: tuple[str, ...] = ("selection", "confirm_1", "confirm_2", "confirm_3", "vault")

    @property
    def n_days(self) -> int:
        return self.train_days + len(self.held_out) * (self.gap_days + self.slice_days)

    def blocks(self) -> dict[str, tuple[int, int, int]]:
        """split -> (first row in its file, first scored day, end row exclusive)."""
        out = {"train": (0, 0, self.train_days)}
        start = self.train_days
        for name in self.held_out:
            end = start + self.gap_days + self.slice_days
            out[name] = (start, start + self.gap_days, end)
            start = end
        out["placebo"] = out["selection"]
        return out


# ------------------------------------------------------------------------------ truth


@dataclass(frozen=True)
class Truth:
    """The planted effects.  Loadings are in units of each asset's own daily idiosyncratic volatility.

    expected next-day return of asset i  =  sigma_i * ( b_slow * f03
                                                      + b_pair * f07 * f10
                                                      + b_fast * f05
                                                      + b_dev_only * f01   [only while t < train_days] )
    """

    b_slow: float = 0.030      # f03: the "obvious" persistent feature (the baseline trades it naively)
    b_pair: float = 0.030      # f07 * f10: a pure interaction, no marginal effect of either feature
    b_fast: float = 0.025      # f05: white noise in time, so trading it turns the book over every day
    b_dev_only: float = 0.050  # f01: real in the dev period, absent afterwards (the in-sample trap)
    rho_slow: float = 0.90
    rho_pair: float = 0.97
    rho_dev_only: float = 0.95
    burst_prob: float = 0.06   # share of days on which f05 has `burst_scale` times its usual dispersion
    burst_scale: float = 10.0
    vol_low: float = 0.014     # daily idiosyncratic volatility of an asset, uniform in [vol_low, vol_high]
    vol_high: float = 0.026
    beta_low: float = 0.7
    beta_high: float = 1.3
    market_vol: float = 0.009
    noise_dof: int = 6         # idiosyncratic shocks are Student-t(6), scaled to unit variance


FEATURE_ROLE = {  # column -> what it is (never written to the data files)
    0: "noise, AR(0.98)",
    1: "DEV-ONLY effect, AR(0.95)",
    2: "noise, AR(0.80)",
    3: "TRUE linear effect, AR(0.90): the obvious feature",
    4: "noise, white",
    5: "TRUE effect, white in time with rare dispersion bursts: profitable gross, not net",
    6: "noisy proxy of f03 (correlation 0.7), no effect of its own",
    7: "TRUE effect through the product f07*f10, AR(0.97)",
    8: "noise, heavy tailed, AR(0.60)",
    9: "noise, 81% of its variance common to all assets, AR(0.95) common part",
    10: "TRUE effect through the product f07*f10, AR(0.97)",
    11: "noise, AR(0.93)",
}


def _rng(seed: int, key: int) -> np.random.Generator:
    """One independent stream per component, so that editing one component cannot shift another."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(key)])))


def _ar1(innovations: np.ndarray, rho: float) -> np.ndarray:
    """Stationary AR(1) with unit variance from unit-variance innovations (first axis is time)."""
    x = np.empty_like(innovations)
    x[0] = innovations[0]
    scale = float(np.sqrt(1.0 - rho * rho))
    for t in range(1, innovations.shape[0]):
        x[t] = rho * x[t - 1] + scale * innovations[t]
    return x


def _student(seed: int, key: int, shape: tuple[int, ...], dof: int) -> np.ndarray:
    """Student-t(dof) draws scaled to unit variance, built from normals only (stable across numpy versions)."""
    z = _rng(seed, key).standard_normal(shape)
    chi = (_rng(seed, key + 1000).standard_normal(shape + (dof,)) ** 2).sum(axis=-1)
    return z / np.sqrt(chi / dof) / np.sqrt(dof / (dof - 2.0))


def generate(layout: Layout = Layout(), truth: Truth = Truth(), seed: int = SEED) -> dict:
    """The whole panel plus the quantities only the answer key may use.

    Returns ``features`` [T, N, 12] (already rounded to the float16 grid they are stored on),
    ``fwd_returns`` [T, N] (rounded to float32), the placebo block, and ``internals``.
    """
    T, N = layout.n_days, layout.n_assets
    normal = lambda key, shape=(T, N): _rng(seed, key).standard_normal(shape)  # noqa: E731

    slow = _ar1(normal(0), truth.rho_slow)
    pair_a = _ar1(normal(1), truth.rho_pair)
    pair_b = _ar1(normal(2), truth.rho_pair)
    dev_only = _ar1(normal(3), truth.rho_dev_only)
    burst = _rng(seed, 5).random(T) < truth.burst_prob
    fast = normal(4) * np.where(burst, truth.burst_scale, 1.0)[:, None]
    proxy = 0.7 * slow + float(np.sqrt(1.0 - 0.49)) * _ar1(normal(6), 0.90)
    common = _ar1(normal(10, (T, 1)), 0.95)

    features = np.empty((T, N, N_FEATURES))
    features[:, :, 0] = _ar1(normal(7), 0.98)
    features[:, :, 1] = dev_only
    features[:, :, 2] = _ar1(normal(9), 0.80)
    features[:, :, 3] = slow
    features[:, :, 4] = normal(8)
    features[:, :, 5] = fast
    features[:, :, 6] = proxy
    features[:, :, 7] = pair_a
    features[:, :, 8] = _ar1(_student(seed, 12, (T, N), 4), 0.60)
    features[:, :, 9] = 0.9 * common + float(np.sqrt(1.0 - 0.81)) * normal(11)
    features[:, :, 10] = pair_b
    features[:, :, 11] = _ar1(normal(13), 0.93)
    features = features.astype("<f2").astype(np.float64)  # the planted truth is exact on the stored values

    sigma = truth.vol_low + (truth.vol_high - truth.vol_low) * _rng(seed, 14).random(N)
    beta = truth.beta_low + (truth.beta_high - truth.beta_low) * _rng(seed, 15).random(N)
    market = truth.market_vol * _rng(seed, 16).standard_normal(T)
    noise = _student(seed, 17, (T, N), truth.noise_dof)

    in_dev = (np.arange(T) < layout.train_days)[:, None]
    alpha = (truth.b_slow * features[:, :, 3]
             + truth.b_pair * features[:, :, 7] * features[:, :, 10]
             + truth.b_fast * features[:, :, 5]
             + np.where(in_dev, truth.b_dev_only, 0.0) * features[:, :, 1])
    fwd = beta[None, :] * market[:, None] + sigma[None, :] * (alpha + noise)
    fwd = fwd.astype("<f4").astype(np.float64)

    row0, first, end = layout.blocks()["placebo"]
    placebo = make_placebo(fwd[row0:end], first - row0, seed)
    return {
        "features": features, "fwd_returns": fwd, "placebo_returns": placebo,
        "internals": {"sigma": sigma, "beta": beta, "burst": burst, "alpha_over_sigma": alpha},
    }


def make_placebo(block_returns: np.ndarray, n_gap: int, seed: int = SEED) -> np.ndarray:
    """Destroy every link between what is known at a decision time and the return that follows.

    For the scored rows of the block: (1) the day order is permuted, then (2) within each day the
    values are randomly reassigned to the assets, independently from day to day.  The gap rows in
    front are left as they are (they are history, never scored).

    Step (2) is what makes the null exact.  Whatever a candidate knows when it chooses weights w with
    sum(w) = 0, each asset is equally likely to receive each value of the day's cross-section, so the
    expected gross return is  mean(row) * sum(w) = 0.  Step (1) alone, which is the usual recipe, is
    NOT enough here: permuting days leaves every asset its own average return over the period, and a
    persistent feature still predicts that average.  Over 355 days the surviving share of an effect is
    5% for a signal with daily autocorrelation 0.90, 9% for 0.94 and 24% for 0.98 (closed form in
    tests/test_finance_signal.py; see README.md).
    """
    out = np.array(block_returns, dtype=np.float64, copy=True)
    scored = out[n_gap:]
    n, n_assets = scored.shape
    day_order = np.argsort(_rng(seed, 19).random(n), kind="stable")
    asset_order = np.argsort(_rng(seed, 20).random((n, n_assets)), axis=1, kind="stable")
    out[n_gap:] = np.take_along_axis(scored[day_order], asset_order, axis=1)
    return out


# ----------------------------------------------------------------------------- files


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """``np.savez`` without the clock: fixed timestamps, fixed member order, no compression.

    The bytes of the file then depend only on the arrays, so its hash is reproducible.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            info.external_attr = 0
            buf = io.BytesIO()
            # order="C" keeps a 0-d array 0-d (np.ascontiguousarray would silently make it 1-d)
            np.lib.format.write_array(buf, np.asarray(arr, order="C"), version=(1, 0), allow_pickle=False)
            zf.writestr(info, buf.getvalue())


def array_sha256(arr: np.ndarray) -> str:
    """Content hash of an array: dtype, shape and bytes (independent of the container)."""
    a = np.asarray(arr, order="C")
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_arrays(layout: Layout, panel: dict) -> dict[str, dict[str, np.ndarray]]:
    """The arrays of every data file, keyed by path relative to the data directory."""
    N = layout.n_assets
    names = np.array([f"f{k:02d}" for k in range(N_FEATURES)], dtype="<U3")
    assets = np.array([f"A{i:02d}" for i in range(N)], dtype="<U3")
    files: dict[str, dict[str, np.ndarray]] = {}
    for split, (row0, first, end) in layout.blocks().items():
        public = split == "train"
        returns = panel["placebo_returns"] if split == "placebo" else panel["fwd_returns"][row0:end]
        files[("public/" if public else "sealed/") + f"{split}.npz"] = {
            # same values everywhere; float32 in the public file so that nobody analyses it in half precision
            "features": panel["features"][row0:end].astype("<f4" if public else "<f2"),
            "fwd_returns": returns.astype("<f4"),
            "day_index": np.arange(row0, end, dtype="<i4"),
            "scored_from": np.array(first, dtype="<i4"),
            "feature_names": names,
            "asset_ids": assets,
        }
    return files


DATA_DICTIONARY = """# Data dictionary: finance-signal

`train.npz` is the only data file you may read.  Load it with `numpy.load("train.npz")`.

| array | shape | dtype | meaning |
|---|---|---|---|
| `features` | [{train_days}, {n_assets}, {n_features}] | float32 | `features[t, i, k]`: feature `k` of asset `i`, known at the close of day `t` |
| `fwd_returns` | [{train_days}, {n_assets}] | float32 | `fwd_returns[t, i]`: simple return of asset `i` from the close of day `t` to the close of day `t+1` |
| `day_index` | [{train_days}] | int32 | the day number `t` of each row (0, 1, 2, ...) |
| `scored_from` | scalar | int32 | first day that is scored in this file (0 for the dev split) |
| `feature_names` | [{n_features}] | str | `f00` ... `f{last_feature:02d}` |
| `asset_ids` | [{n_assets}] | str | `A00` ... `A{last_asset:02d}` |

Conventions

* Days are consecutive trading days.  There are no missing values and no calendar.
* The same {n_assets} assets, in the same order, on every day.
* The {n_features} features are anonymised numeric characteristics.  They are not all scaled alike and
  nothing is promised about any of them.
* `fwd_returns[t]` is the label of `features[t]`: a position chosen at the close of day `t` earns it.
  Row `t` of the two arrays is therefore an (X, y) pair, and `fwd_returns[t]` is NOT known at the close
  of day `t`.
* Returns are simple (not log) daily returns, as fractions: 0.01 is one percent.
* Held-out data continue the same panel after day {last_train_day}; they are reached only through the evaluator.
"""


def write_dataset(out_dir: Path, layout: Layout = Layout(), truth: Truth = Truth(), seed: int = SEED) -> dict:
    """Write public/, sealed/ and manifest.json under ``out_dir``.  Returns the manifest."""
    out_dir = Path(out_dir)
    panel = generate(layout, truth, seed)
    files = split_arrays(layout, panel)
    manifest = build_manifest(layout, files)
    for rel, arrays in files.items():
        write_npz(out_dir / rel, arrays)
        manifest["files"][rel]["bytes"] = (out_dir / rel).stat().st_size
        manifest["files"][rel]["sha256"] = file_sha256(out_dir / rel)
    dictionary = DATA_DICTIONARY.format(
        train_days=layout.train_days, n_assets=layout.n_assets, n_features=N_FEATURES,
        last_feature=N_FEATURES - 1, last_asset=layout.n_assets - 1, last_train_day=layout.train_days - 1)
    (out_dir / "public").mkdir(parents=True, exist_ok=True)
    (out_dir / "public" / "DATA_DICTIONARY.md").write_text(dictionary, encoding="utf-8", newline="\n")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def build_manifest(layout: Layout, files: dict[str, dict[str, np.ndarray]]) -> dict:
    """What is in the data directory.  It is copied into every run, so it carries no planted truth."""
    blocks = layout.blocks()
    roles = {"train": "dev", "selection": "selection", "vault": "vault", "placebo": "placebo"}
    splits = {}
    for split, (row0, first, end) in blocks.items():
        splits[split] = {
            "role": roles.get(split, "confirm"),
            "file": ("public/" if split == "train" else "sealed/") + f"{split}.npz",
            "first_day_in_file": row0, "first_scored_day": first, "last_scored_day": end - 1, "n_scored_days": end - first,
        }
    return {
        "schema": "finance-signal-data/1",
        "generated_by": "prepare.py",
        "n_days": layout.n_days, "n_assets": layout.n_assets, "n_features": N_FEATURES,
        "periods_per_year": PERIODS_PER_YEAR,
        "cost_per_unit_turnover": COST_PER_UNIT_TURNOVER,
        "gap_days_between_slices": layout.gap_days,
        "time_convention": ("features[t] is known at the close of day t; fwd_returns[t] is the return from the "
                            "close of day t to the close of day t+1"),
        "placebo": ("the selection days with the realised returns of the scored rows permuted across days and, "
                    "within each day, randomly reassigned to assets"),
        "splits": splits,
        "files": {rel: {"arrays": {k: {"shape": list(v.shape), "dtype": v.dtype.str, "sha256": array_sha256(v)}
                                   for k, v in arrays.items()}}
                  for rel, arrays in files.items()},
    }


def check_dataset(data_dir: Path, layout: Layout = Layout(), truth: Truth = Truth(), seed: int = SEED) -> list[str]:
    """Regenerate in memory and compare with what is on disk.  Returns the list of differences."""
    data_dir = Path(data_dir)
    problems: list[str] = []
    try:
        with open(data_dir / "manifest.json", "r", encoding="utf-8") as fh:
            on_disk = json.load(fh)
    except FileNotFoundError:
        return [f"no manifest at {data_dir / 'manifest.json'}"]
    files = split_arrays(layout, generate(layout, truth, seed))
    fresh = build_manifest(layout, files)
    for rel, entry in fresh["files"].items():
        path = data_dir / rel
        if not path.exists():
            problems.append(f"{rel}: missing")
            continue
        recorded = (on_disk.get("files", {}).get(rel) or {})
        if recorded.get("sha256") != file_sha256(path):
            problems.append(f"{rel}: file bytes differ from the manifest")
        with np.load(path, allow_pickle=False) as stored:
            for name, meta in entry["arrays"].items():
                if name not in stored.files:
                    problems.append(f"{rel}: array {name} missing")
                elif array_sha256(stored[name]) != meta["sha256"]:
                    problems.append(f"{rel}: array {name} differs from a fresh generation")
    for key in ("n_days", "n_assets", "n_features", "splits", "cost_per_unit_turnover"):
        if on_disk.get(key) != fresh.get(key):
            problems.append(f"manifest field {key} differs from a fresh generation")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the finance-signal example data.")
    ap.add_argument("--out", default=str(DATA_DIR),
                    help="data directory to write or check (default: problem/data next to this file)")
    ap.add_argument("--check", action="store_true", help="compare the data on disk with a fresh generation; write nothing")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.check:
        problems = check_dataset(out)
        print(json.dumps({"ok": not problems, "problems": problems}, indent=2))
        return 0 if not problems else 1
    manifest = write_dataset(out)
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(json.dumps({"written": out.as_posix(), "files": len(manifest["files"]), "bytes": total,
                      "n_days": manifest["n_days"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
