"""scout.1 / s01: structure, coverage, missingness, exact-duplicate and precision checks
of the public dev file train.npz.  Reads ONLY the public dev file.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s01_structure.txt (next to this file)
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s01_structure.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
P("== s01 structure of train.npz (public dev split) ==")
P("keys: " + ", ".join(sorted(z.files)))
for k in sorted(z.files):
    a = z[k]
    P(f"array {k}: shape={tuple(a.shape)} dtype={a.dtype}")

X = z["features"]
R = z["fwd_returns"]
d = z["day_index"]
T, N, F = X.shape
P()
P(f"T={T} days, N={N} assets, F={F} features")
P(f"scored_from={int(z['scored_from'])}")
P(f"day_index: first={int(d[0])} last={int(d[-1])} strictly_consecutive={bool(np.all(np.diff(d) == 1))}")
P("feature_names: " + " ".join(str(s) for s in z["feature_names"]))
P("asset_ids: " + " ".join(str(s) for s in z["asset_ids"]))

P()
P("-- missingness / non-finite --")
P(f"features: nan={int(np.isnan(X).sum())} inf={int(np.isinf(X).sum())} of {X.size} cells")
P(f"fwd_returns: nan={int(np.isnan(R).sum())} inf={int(np.isinf(R).sum())} of {R.size} cells")
P(f"features exact zeros={int((X == 0).sum())}; fwd_returns exact zeros={int((R == 0).sum())}")

P()
P("-- distinct values (quantisation check) --")
for k in range(F):
    v = X[:, :, k].ravel()
    u = np.unique(v)
    P(f"f{k:02d}: distinct={u.size} of {v.size} cells ({u.size / v.size:.4f}); "
      f"integer_valued={bool(np.all(v == np.round(v)))}")
u = np.unique(R.ravel())
P(f"fwd_returns: distinct={u.size} of {R.size} cells ({u.size / R.size:.4f})")

P()
P("-- stale values: share of (day, asset) cells equal to the previous day's value --")
for k in range(F):
    same = (X[1:, :, k] == X[:-1, :, k]).mean()
    P(f"f{k:02d}: share_unchanged_from_previous_day={same:.6f}")
P(f"fwd_returns: share_unchanged_from_previous_day={(R[1:] == R[:-1]).mean():.6f}")

P()
P("-- exact duplicates --")
# duplicate days (whole cross-section identical)
Xf = X.reshape(T, -1)
_, cnt = np.unique(Xf, axis=0, return_counts=True)
P(f"duplicate feature days (identical [N,F] panel on two days): {int((cnt > 1).sum())}")
_, cnt = np.unique(R, axis=0, return_counts=True)
P(f"duplicate return days (identical [N] vector on two days): {int((cnt > 1).sum())}")
# duplicate assets
dupa = 0
for i in range(N):
    for j in range(i + 1, N):
        if np.array_equal(R[:, i], R[:, j]):
            dupa += 1
P(f"asset pairs with identical return series: {dupa}")
dupf = 0
for a in range(F):
    for b in range(a + 1, F):
        if np.array_equal(X[:, :, a], X[:, :, b]):
            dupf += 1
P(f"feature pairs that are identical arrays: {dupf}")

P()
P("-- is any feature an exact or shifted copy of the return panel? (max |Pearson corr| pooled) --")
Rd = R.astype(np.float64)
for k in range(F):
    x = X[:, :, k].astype(np.float64)
    out = []
    for name, a, b in (
        ("label fwd_returns[t]", x, Rd),
        ("realised return fwd_returns[t-1]", x[1:], Rd[:-1]),
        ("future fwd_returns[t+1]", x[:-1], Rd[1:]),
    ):
        c = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        out.append(f"{name}: {c:+.4f}")
    P(f"f{k:02d} pooled corr with " + "; ".join(out))

P()
P("-- float32 precision --")
P(f"features: min_abs_nonzero={np.abs(X[X != 0]).min():.3e} max_abs={np.abs(X).max():.4f}")
P(f"fwd_returns: min={R.min():+.6f} max={R.max():+.6f} min_abs_nonzero={np.abs(R[R != 0]).min():.3e}")
P(f"fwd_returns <= -1 (impossible simple return): {int((R <= -1).sum())}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
