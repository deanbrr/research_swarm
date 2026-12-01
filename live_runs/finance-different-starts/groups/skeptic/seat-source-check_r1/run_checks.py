"""skeptic.source-check.r1: regenerate every check behind the verdicts on M000003 .. M000008 and
write one evidence bundle per verdict into verdicts/ (verbatim concatenations of the outputs).

Steps (each script reads only the public dev file train.npz, the scout's stored artifacts, or my own files):
  rerun_compare.py        re-runs a byte-identical copy of the scout's run_all.py and compares sha256
  transcription_scan.py   every number of each message's result text against its artifact
  indep/recompute.py      independent recomputation of the headline numbers (own code)
  indep/extra.py          split-day scan at full resolution, decile shape, burst-day persistence
  indep/extra2.py         correlation of the two IC series, null distribution of the split-day scan

Regenerate everything (from the run directory, about two minutes):
  uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/skeptic/seat-source-check_r1/run_checks.py
Only rebuild the bundles from existing outputs: add --bundle-only
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["rerun_compare.py", "transcription_scan.py", os.path.join("indep", "recompute.py"),
         os.path.join("indep", "extra.py"), os.path.join("indep", "extra2.py")]
# verdict target -> (section title in recompute.txt, [(file, section marker), ...])
EXTRA = {
    "M000003": [],
    "M000004": [("indep/extra.txt", "==== X2")],
    "M000005": [("indep/extra.txt", "==== X3")],
    "M000006": [],
    "M000007": [("indep/extra.txt", "==== X1"), ("indep/extra2.txt", "==== X4"), ("indep/extra2.txt", "==== X5")],
    "M000008": [],
}


def read(rel):
    with open(os.path.join(HERE, rel), encoding="utf-8") as fh:
        return fh.read().splitlines()


def section(lines, marker):
    out, on = [], False
    for ln in lines:
        if ln.startswith("===="):
            on = ln.startswith(marker)
        if on:
            out.append(ln)
    while out and not out[-1].strip():
        out.pop()
    return out


def main():
    if "--bundle-only" not in sys.argv:
        for s in STEPS:
            r = subprocess.run([sys.executable, "-I", os.path.join(HERE, s)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                sys.stderr.write(r.stderr)
                raise SystemExit(f"{s} failed with exit status {r.returncode}")
            print("ran", s)
    os.makedirs(os.path.join(HERE, "verdicts"), exist_ok=True)
    rerun = read("rerun_compare.txt")
    scan = read("transcription_scan.txt")
    rec = read("indep/recompute.txt")
    for mid, extras in EXTRA.items():
        chunks = [f"#### skeptic.source-check.r1: evidence for the verdict on {mid} ####", ""]
        chunks.append("#### from rerun_compare.txt (written by rerun_compare.py) ####")
        chunks += [ln for ln in rerun if not ln.startswith("M0") or ln.startswith(mid)]
        chunks += ["", "#### from transcription_scan.txt (written by transcription_scan.py) ####"]
        keep = False
        for ln in scan:
            if ln.startswith("M0"):
                keep = ln.startswith(mid)
            if keep:
                chunks.append(ln)
        chunks += ["", "#### from indep/recompute.txt (written by indep/recompute.py) ####", rec[0]]
        chunks += section(rec, f"==== {mid}")
        for rel, marker in extras:
            chunks += ["", f"#### from {rel} (written by {rel.replace('.txt', '.py')}) ####"]
            chunks += section(read(rel), marker)
        with open(os.path.join(HERE, "verdicts", mid + ".txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(chunks) + "\n")
        print("wrote", "verdicts/" + mid + ".txt")


if __name__ == "__main__":
    main()
