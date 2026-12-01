"""Write one candidate file from cand/ema_rank_template.py.

  uv run --no-project --python 3.12 python make_cand2.py <feature> <half_life> <lag>
writes cand/ema_f<feature>_h<half_life>[_lag<lag>].py (LF line endings) and prints its path.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main():
    feature, half_life, lag = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    src = (HERE / "cand" / "ema_rank_template.py").read_text()
    src = (src.replace("__FEATURE__", str(feature)).replace("__HALF_LIFE__", repr(half_life))
           .replace("__LAG__", str(lag)))
    tag = ("%g" % half_life).replace(".", "p")
    name = f"ema_f{feature:02d}_h{tag}" + (f"_lag{lag}" if lag else "") + ".py"
    out = HERE / "cand" / name
    # Never replace an existing candidate file with other content: the f01 files written by
    # make_cand.py (ema_f01_h<h>.py) were evaluated and are cited by posted messages.
    if out.exists() and out.read_bytes() != src.encode():
        raise SystemExit(f"refusing to overwrite {out.name}: it exists with other content")
    out.write_text(src, newline="\n")
    print(out.as_posix())


if __name__ == "__main__":
    main()
