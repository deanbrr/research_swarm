# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Generate the data of the demand-forecast example (fully synthetic, fixed seed).

    uv run prepare.py            rewrite problem/data/public, problem/data/sealed and problem/data/manifest.json
    uv run prepare.py --check    regenerate in memory and compare with the files on disk

The world (everything a forecaster could hope to learn is planted here; see ANSWER_KEY.md):

    log m[s,t] = log L_s + g_s * t/365 + r_s * 1{t >= tau_s}            level, trend, regime shift
                 + w_s[dow(t)]                                          weekly profile
                 + b_s * promo[s,t]                                     promotion lift
                 - e_s * log(price[s,t] / base_price_s)                 price elasticity
                 + h_s * holiday[t]                                     holiday effect
    x[s,t]     = a[s,t] + k_s * c[t]                                    AR(1) series state + common AR(1) factor
    regular series       demand = round(exp(log m + x + sd[s,t] * eps)),  sd[s,t] = sd_s * (1 + 0.5 * promo[s,t])
    intermittent series  demand ~ Poisson(exp(log m + x))
    shipped[s,t] ~ Binomial(demand[s,t], q_s)                           same-day proxy of the target

``promo``, ``price`` and ``holiday`` are known in advance; ``demand`` and ``shipped`` are not.

Random numbers come from ``numpy.random.RandomState``: its streams are frozen by NumPy's
compatibility policy (NEP 19), so the same seed gives the same data under every NumPy version.
The files are written as uncompressed ``.npz`` archives with fixed timestamps, so regenerating
reproduces them byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

SEED = 20261128
PLACEBO_SEED = 20261129
N_SERIES = 50
HORIZON = 7
SEASON = 7
N_TRAIN = 728  # the public dev period: days 0..727 (104 weeks)
DEV_FIRST_TARGET = 364  # dev-split origins roll over the second year, so history is never shorter than 52 weeks
GAP = 7  # days between the target blocks of adjacent splits (never scored, visible as history)
HELD_OUT_BLOCKS = (("selection", 84), ("confirm_1", 77), ("confirm_2", 77), ("confirm_3", 77), ("vault", 84))
PLACEBO_SPLIT = "placebo"
PLACEBO_MIRRORS = "selection"  # the placebo split replays this split's calendar with shuffled targets

N_CATEGORIES = 5
# log-factors Monday..Sunday (centred per series after scaling)
CATEGORY_WEEKLY = np.array([
    [-0.15, -0.18, -0.12, 0.00, 0.27, 0.48, 0.08],
    [0.22, 0.27, 0.22, 0.18, 0.08, -0.68, -0.82],
    [-0.38, -0.33, -0.22, -0.08, 0.30, 0.68, 0.52],
    [0.03, 0.00, -0.03, 0.00, 0.05, 0.08, -0.06],
    [-0.08, 0.15, 0.30, 0.18, 0.00, -0.22, -0.38],
])
CATEGORY_PROMO_LIFT = np.array([0.55, 0.30, 0.70, 0.45, 0.40])  # log multiplier on promotion days
CATEGORY_ELASTICITY = np.array([1.2, 0.7, 1.8, 1.0, 1.5])  # demand ~ price ** -elasticity
CATEGORY_HOLIDAY = np.array([0.35, -0.60, 0.50, 0.10, -0.25])  # log multiplier on holidays
HOLIDAY_OFFSETS = (0, 45, 95, 120, 149, 185, 247, 284, 315, 329, 358)  # day of a 365-day year
INTERMITTENT_SHARE = 0.16
REGIME_SHIFT_SHARE = 0.24
PROMO_NOISE = 0.5  # promotion days are noisier: sd * (1 + PROMO_NOISE)
COMMON_PHI = 0.92
COMMON_SD = 0.06


# ------------------------------------------------------------------------------ layout


def layout() -> dict:
    """Day ranges of every split.  ``first_target``/``last_target`` are inclusive day indices.

    A split's forecast origins are ``first_target - 1 .. last_target - HORIZON``: every origin's
    seven target days lie inside the block.  Adjacent blocks are ``GAP`` days apart, so no target day
    is shared between splits and each block starts at least one horizon after the previous one ended.
    """
    splits = {"train": {"role": "dev", "first_target": DEV_FIRST_TARGET, "last_target": N_TRAIN - 1}}
    start = N_TRAIN + GAP
    for name, length in HELD_OUT_BLOCKS:
        role = "selection" if name == "selection" else ("vault" if name == "vault" else "confirm")
        splits[name] = {"role": role, "first_target": start, "last_target": start + length - 1}
        start += length + GAP
    n_days = start - GAP
    mirror = splits[PLACEBO_MIRRORS]
    splits[PLACEBO_SPLIT] = {"role": "placebo", "first_target": mirror["first_target"],
                             "last_target": mirror["last_target"], "targets": "placebo.npz"}
    for spec in splits.values():
        spec["n_origins"] = spec["last_target"] - spec["first_target"] - HORIZON + 2
    return {"n_days": n_days, "n_train": N_TRAIN, "horizon": HORIZON, "season": SEASON, "gap": GAP, "splits": splits}


N_DAYS = layout()["n_days"]


# --------------------------------------------------------------------------- generator


def _campaigns(rs: np.random.RandomState, hazard: np.ndarray, min_len: int, max_len: int, n_days: int) -> list[tuple[int, int, int]]:
    """(series, first day, length) of campaigns that start at ``hazard`` per free day.

    At least one free day separates two campaigns of a series.  The uniform and length matrices are
    drawn in full so that the stream position does not depend on how many campaigns occur.
    """
    n_series = hazard.shape[0]
    starts = rs.random_sample((n_series, n_days)) < hazard[:, None]
    lengths = rs.randint(min_len, max_len + 1, size=(n_series, n_days))
    out: list[tuple[int, int, int]] = []
    for s in range(n_series):
        t = 0
        while t < n_days:
            if starts[s, t]:
                length = int(lengths[s, t])
                out.append((s, t, min(length, n_days - t)))
                t += length + 1
            else:
                t += 1
    return out


def _ar1(rs: np.random.RandomState, phi: np.ndarray, sd: np.ndarray, n_days: int) -> np.ndarray:
    """Stationary Gaussian AR(1) paths, one row per entry of ``phi``; marginal sd is ``sd``."""
    z = rs.standard_normal((phi.shape[0], n_days))
    out = np.empty_like(z)
    out[:, 0] = sd * z[:, 0]
    innovation_sd = sd * np.sqrt(1.0 - phi**2)
    for t in range(1, n_days):
        out[:, t] = phi * out[:, t - 1] + innovation_sd * z[:, t]
    return out


def generate(seed: int = SEED, n_series: int = N_SERIES, n_days: int = N_DAYS) -> dict:
    """One synthetic world: the observable arrays plus ``truth`` (parameters and latent states)."""
    rs = np.random.RandomState(seed)
    S, T = int(n_series), int(n_days)
    day = np.arange(T, dtype=np.int64)
    dow = day % 7

    # ---- which series are which
    order = rs.permutation(S)
    intermittent = np.zeros(S, dtype=bool)
    intermittent[order[: int(round(INTERMITTENT_SHARE * S))]] = True
    shift_series = np.sort(rs.permutation(S)[: int(round(REGIME_SHIFT_SHARE * S))])
    category = rs.randint(0, N_CATEGORIES, size=S)

    # ---- level, trend, regime shift
    base_level = np.where(intermittent, np.exp(rs.uniform(np.log(0.25), np.log(1.2), S)),
                          np.exp(rs.uniform(np.log(20.0), np.log(400.0), S)))
    growth = np.clip(rs.normal(0.04, 0.08, S), -0.12, 0.20)
    shift_day = np.full(S, T + 1, dtype=np.int64)  # T + 1 = never
    shift_log = np.zeros(S)
    edges = np.linspace(180.0, T - 60.0, shift_series.size + 1)
    jitter = rs.uniform(0.0, 1.0, shift_series.size)
    sign = np.where(rs.random_sample(shift_series.size) < 0.6, 1.0, -1.0)
    size = rs.uniform(0.35, 0.65, shift_series.size)
    slots = rs.permutation(shift_series.size)  # which stratum of the timeline each shifting series gets
    for i, s in enumerate(shift_series):
        k = slots[i]
        shift_day[s] = int(edges[k] + jitter[i] * (edges[k + 1] - edges[k]))
        shift_log[s] = sign[i] * size[i]

    # ---- structural effects: category mean plus a series deviation
    weekly = CATEGORY_WEEKLY[category] * rs.uniform(0.7, 1.3, S)[:, None] + rs.normal(0.0, 0.04, (S, 7))
    weekly -= weekly.mean(axis=1, keepdims=True)
    promo_lift = np.clip(CATEGORY_PROMO_LIFT[category] + rs.normal(0.0, 0.08, S), 0.10, None)
    elasticity = np.clip(CATEGORY_ELASTICITY[category] + rs.normal(0.0, 0.20, S), 0.30, None)
    holiday_effect = CATEGORY_HOLIDAY[category] + rs.normal(0.0, 0.08, S)

    # ---- noise
    noise_sd = np.where(intermittent, 0.0, np.clip(0.10 + 0.9 / np.sqrt(base_level), 0.12, 0.32))
    phi = rs.uniform(0.88, 0.97, S)
    state_sd = rs.uniform(0.10, 0.22, S)
    loading = rs.uniform(0.5, 1.5, S)
    ship_rate = rs.uniform(0.93, 0.99, S)

    # ---- known-in-advance covariates
    holiday = np.zeros(T, dtype=np.int8)
    for year in range(T // 365 + 1):
        for offset in HOLIDAY_OFFSETS:
            if year * 365 + offset < T:
                holiday[year * 365 + offset] = 1
    promo = np.zeros((S, T), dtype=np.int8)
    for s, t0, length in _campaigns(rs, rs.uniform(0.012, 0.030, S), 3, 9, T):
        promo[s, t0 : t0 + length] = 1

    base_price = np.round(np.exp(rs.uniform(np.log(2.0), np.log(60.0), S)), 2)
    change = rs.random_sample((S, T)) < 1.0 / 90.0
    change[:, 0] = False
    log_list = np.cumsum(rs.normal(0.01, 0.05, (S, T)) * change, axis=1)
    depth = np.zeros((S, T))
    markdowns = _campaigns(rs, np.full(S, 1.0 / 70.0), 5, 14, T)
    depths = rs.uniform(0.10, 0.30, len(markdowns))
    for (s, t0, length), d in zip(markdowns, depths):
        depth[s, t0 : t0 + length] = d
    price = np.maximum(np.round(base_price[:, None] * np.exp(log_list) * (1.0 - depth), 2), 0.05)
    log_rel_price = np.log(price / base_price[:, None])

    # ---- latent states and demand
    common = _ar1(rs, np.array([COMMON_PHI]), np.array([COMMON_SD]), T)[0]
    own = _ar1(rs, phi, state_sd, T)
    log_m = (np.log(base_level)[:, None] + growth[:, None] * (day[None, :] / 365.0)
             + shift_log[:, None] * (day[None, :] >= shift_day[:, None])
             + weekly[:, dow] + promo_lift[:, None] * promo - elasticity[:, None] * log_rel_price
             + holiday_effect[:, None] * holiday[None, :])
    state = own + loading[:, None] * common[None, :]
    eps = rs.standard_normal((S, T))
    regular = np.rint(np.exp(log_m + state + noise_sd[:, None] * (1.0 + PROMO_NOISE * promo) * eps))
    counts = rs.poisson(np.exp(log_m + state))
    demand = np.where(intermittent[:, None], counts, regular).astype(np.int64)
    shipped = rs.binomial(demand, ship_rate[:, None]).astype(np.int64)

    truth = {
        "intermittent": intermittent, "base_level": base_level, "growth": growth, "shift_day": shift_day,
        "shift_log": shift_log, "weekly": weekly, "promo_lift": promo_lift, "elasticity": elasticity,
        "holiday_effect": holiday_effect, "noise_sd": noise_sd, "phi": phi, "state_sd": state_sd,
        "loading": loading, "ship_rate": ship_rate, "base_price": base_price, "own_state": own,
        "common_state": common, "log_m": log_m,
    }
    return {"day": day, "dow": dow.astype(np.int64), "holiday": holiday, "category": category.astype(np.int64),
            "demand": demand, "shipped": shipped, "promo": promo, "price": price, "truth": truth}


def placebo_targets(world: dict, seed: int = PLACEBO_SEED, split: str = PLACEBO_MIRRORS) -> tuple[np.ndarray, np.ndarray]:
    """Demand and shipped of days ``0 .. last``, each series' days permuted among themselves, where
    ``last`` is the last target day of ``split`` (the period the placebo split mirrors).

    One ``RandomState(seed)`` draws one uniform permutation of the ``last + 1`` days per series, in
    series order.  The two columns move together, so ``shipped`` is still a same-day proxy of
    ``demand``; the covariates stay where they were.  After the shuffle the value on a day is
    exchangeable with the value on any other of those days, so neither the calendar, nor the
    covariates, nor the order of the history says anything about a future value.  The only
    information left is the set of values itself.  Later days (the gap after ``split``, the
    confirmation slices and the vault) take no part: the arrays are [n_series, last + 1] and hold no
    value of theirs.
    """
    days = layout()["splits"][split]["last_target"] + 1
    rs = np.random.RandomState(seed)
    perm = np.stack([rs.permutation(days) for _ in range(world["demand"].shape[0])])
    return (np.take_along_axis(world["demand"][:, :days], perm, axis=1),
            np.take_along_axis(world["shipped"][:, :days], perm, axis=1))


# ------------------------------------------------------------------------------ oracle


def oracle_median(world: dict, origin: int, horizon: int = HORIZON, nodes: int = 40) -> np.ndarray:
    """Conditional median of ``demand[:, origin+1 .. origin+horizon]`` for a forecaster who knows the truth.

    The oracle knows every parameter, the latent states ``a[s, origin]`` and ``c[origin]``, whether a
    regime shift has already happened by the origin, and the known-in-advance covariates.  It does not
    know future noise or a regime shift that has not happened yet.  h steps ahead the state is Gaussian:

        x[s, origin+h] ~ N( phi_s^h a + k_s phi_c^h c ,  sd_a^2 (1 - phi_s^(2h)) + k_s^2 sd_c^2 (1 - phi_c^(2h)) )

    Regular series: log demand is then Gaussian, so the median is round(exp(log m + E[x])) exactly
    (rounding is monotone).  Intermittent series: demand is a Poisson-lognormal mixture; its CDF is
    computed with Gauss-Hermite quadrature (``nodes`` points) and the median is the smallest k with
    CDF(k) >= 1/2.  Under absolute error no forecast has a lower expected loss than this one, so its
    score bounds what any candidate can achieve.  Returns an array [n_series, horizon].
    """
    tr = world["truth"]
    t = int(origin)
    days = np.arange(t + 1, t + 1 + horizon)
    if t < 0 or days[-1] >= world["demand"].shape[1]:
        raise ValueError("origin leaves no room for the horizon")
    h = np.arange(1, horizon + 1, dtype=float)
    shift_now = tr["shift_log"] * (t >= tr["shift_day"])  # a shift after the origin is not foreseeable
    shift_then = tr["shift_log"][:, None] * (days[None, :] >= tr["shift_day"][:, None])
    log_m = tr["log_m"][:, days] - shift_then + shift_now[:, None]
    mean_x = (tr["own_state"][:, t, None] * tr["phi"][:, None] ** h[None, :]
              + tr["loading"][:, None] * tr["common_state"][t] * COMMON_PHI ** h[None, :])
    var_x = (tr["state_sd"][:, None] ** 2 * (1.0 - tr["phi"][:, None] ** (2.0 * h[None, :]))
             + tr["loading"][:, None] ** 2 * COMMON_SD**2 * (1.0 - COMMON_PHI ** (2.0 * h[None, :])))
    out = np.rint(np.exp(log_m + mean_x))
    rows = np.flatnonzero(tr["intermittent"])
    if rows.size:
        z, w = np.polynomial.hermite.hermgauss(nodes)
        lam = np.exp((log_m + mean_x)[rows][:, :, None] + np.sqrt(2.0 * var_x[rows])[:, :, None] * z[None, None, :])
        weight = w / np.sqrt(np.pi)
        pmf = np.exp(-lam)
        cdf = (pmf * weight).sum(axis=2)
        median = np.zeros(cdf.shape)
        k = 0
        while np.any(cdf < 0.5):
            k += 1
            pmf = pmf * lam / k
            median = np.where(cdf < 0.5, float(k), median)
            cdf = cdf + (pmf * weight).sum(axis=2)
            if k > 100000:
                raise RuntimeError("Poisson-lognormal median did not converge")
        out[rows] = median
    return out


# ------------------------------------------------------------------------------- files


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """An uncompressed ``.npz`` archive with fixed member timestamps (identical bytes on every run)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), version=(1, 0), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 0  # zipfile fills this in from the operating system; pin it, or the bytes differ off Windows
            info.external_attr = 0o644 << 16
            archive.writestr(info, member.getvalue())
    return buffer.getvalue()


def dataset_files(seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> dict[str, bytes]:
    """Relative path -> file content for everything under ``problem/data/`` except the manifest."""
    lay = layout()
    world = generate(seed, N_SERIES, lay["n_days"])
    n = lay["n_train"]
    demand_p, shipped_p = placebo_targets(world, placebo_seed)

    def cut(lo: int, hi: int) -> dict[str, np.ndarray]:
        return {
            "day": world["day"][lo:hi].astype(np.int32), "dow": world["dow"][lo:hi].astype(np.int8),
            "holiday": world["holiday"][lo:hi].astype(np.int8), "category": world["category"].astype(np.int8),
            "demand": world["demand"][:, lo:hi].astype(np.int32), "shipped": world["shipped"][:, lo:hi].astype(np.int32),
            "promo": world["promo"][:, lo:hi].astype(np.int8), "price": world["price"][:, lo:hi].astype(np.float64),
        }

    sealed_splits = {name: {k: spec[k] for k in ("first_target", "last_target", "targets") if k in spec}
                     for name, spec in lay["splits"].items() if name != "train"}
    splits_doc = {"horizon": HORIZON, "n_train": n, "n_days": lay["n_days"], "splits": sealed_splits}
    return {
        "public/train.npz": npz_bytes(cut(0, n)),
        "sealed/future.npz": npz_bytes(cut(n, lay["n_days"])),
        "sealed/placebo.npz": npz_bytes({"demand": demand_p.astype(np.int32), "shipped": shipped_p.astype(np.int32)}),
        "sealed/splits.json": (json.dumps(splits_doc, indent=2) + "\n").encode("utf-8"),
    }


def manifest_for(files: dict[str, bytes]) -> dict:
    """What was generated: hashes, shapes and unit counts.

    The manifest is copied into every run directory, where agents can read it, so it carries nothing
    about the planted truth: no parameters, no generator settings, no split boundaries.
    """
    lay = layout()
    entries = {}
    for rel in sorted(files):
        entry: dict = {"bytes": len(files[rel]), "sha256": hashlib.sha256(files[rel]).hexdigest()}
        if rel.endswith(".npz"):
            with np.load(io.BytesIO(files[rel]), allow_pickle=False) as z:
                entry["arrays"] = {k: {"dtype": str(z[k].dtype), "shape": list(z[k].shape)} for k in sorted(z.files)}
        entries[rel] = entry
    return {
        "schema": "demand-forecast-data/1",
        "n_series": N_SERIES, "n_days_public": lay["n_train"], "horizon": HORIZON, "season": SEASON,
        "splits": {name: {"role": spec["role"], "n_origins": spec["n_origins"]} for name, spec in lay["splits"].items()},
        "files": entries,
    }


def build(data_dir: Path, seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> dict:
    """Write ``public/``, ``sealed/`` and ``manifest.json`` under ``data_dir``; returns the manifest."""
    files = dataset_files(seed, placebo_seed)
    manifest = manifest_for(files)
    for rel, content in files.items():
        path = Path(data_dir) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    with open(Path(data_dir) / "manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check(data_dir: Path, seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> list[str]:
    """Differences between a fresh in-memory generation and the files on disk (empty = identical)."""
    problems = []
    for rel, content in dataset_files(seed, placebo_seed).items():
        path = Path(data_dir) / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif path.read_bytes() != content:
            problems.append(f"differs: {rel}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the demand-forecast example data.")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "problem" / "data"), help="data directory to write")
    ap.add_argument("--check", action="store_true", help="compare a fresh generation with the files on disk")
    args = ap.parse_args(argv)
    if args.check:
        problems = check(Path(args.out))
        print(json.dumps({"identical": not problems, "problems": problems}, indent=2))
        return 1 if problems else 0
    manifest = build(Path(args.out))
    print(json.dumps({"written": sorted(manifest["files"]) + ["manifest.json"],
                      "bytes": sum(f["bytes"] for f in manifest["files"].values())}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
