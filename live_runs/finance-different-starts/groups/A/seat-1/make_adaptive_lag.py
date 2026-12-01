"""Derive the red-team (one more day of lag) variant of an evaluated adaptive candidate file.

  uv run --no-project --python 3.12 python make_adaptive_lag.py cand/adaptive_f01_f03_m125.py

Writes <name>_lag1.py next to it.  The only change is that every feature row is one day older: the
book of day s is built from feature rows 0..s-1 (day 0 has no older row and uses row 0).  The pairing
of each book with the return it earned is unchanged.
"""

import pathlib
import sys

OLD = "        books = _books(features_hist[:, :, k], memory + 1)          # days t-memory .. t\n"
NEW = ("        x = features_hist[:, :, k]\n"
       "        x = np.concatenate([x[:1], x[:-1]])                         # red team: every feature row one day older\n"
       "        books = _books(x, memory + 1)                               # days t-memory .. t\n")


def main():
    src_path = pathlib.Path(sys.argv[1]).resolve()
    src = src_path.read_text()
    assert src.count(OLD) == 1, "the line to replace was not found exactly once"
    out = src_path.with_name(src_path.stem + "_lag1.py")
    text = src.replace(OLD, NEW)
    if out.exists() and out.read_bytes() != text.encode():
        raise SystemExit(f"refusing to overwrite {out.name}: it exists with other content")
    out.write_text(text, newline="\n")
    print(out.as_posix())


if __name__ == "__main__":
    main()
