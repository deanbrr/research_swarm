"""Write one candidate file from cand/ema_f01_template.py.

  uv run --no-project --python 3.12 python make_cand.py <half_life> <lag>
writes cand/ema_f01_h<half_life>[_lag<lag>].py (LF line endings) and prints its path.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main():
    half_life, lag = float(sys.argv[1]), int(sys.argv[2])
    src = (HERE / "cand" / "ema_f01_template.py").read_text()
    src = src.replace("__HALF_LIFE__", repr(half_life)).replace("__LAG__", str(lag))
    tag = ("%g" % half_life).replace(".", "p")
    name = f"ema_f01_h{tag}" + (f"_lag{lag}" if lag else "") + ".py"
    out = HERE / "cand" / name
    out.write_text(src, newline="\n")
    print(out.as_posix())


if __name__ == "__main__":
    main()
