"""scout.1: regenerate every output of the data reconnaissance and the evidence bundles.

Runs s01 ... s15 (each reads ONLY the public dev file train.npz and writes out/<name>.txt),
then writes one evidence bundle per blackboard message into facts/: each bundle is the verbatim
concatenation of the outputs that back that message.

Regenerate everything:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "s01_structure", "s02_distributions", "s03_time_dependence", "s04_feature_return",
    "s05_anomalies", "s06_f05_bursts", "s07_regimes", "s08_cross_section", "s09_leakage",
    "s10_shape", "s11_interaction", "s12_late_and_residual", "s13_misc", "s14_scans", "s15_regime_c", "s16_f02",
]
BUNDLES = {
    "F1_structure_quality.txt": ["s01_structure", "s02_distributions", "s13_misc", "s07_regimes", "s05_anomalies"],
    "F2_returns.txt": ["s02_distributions", "s03_time_dependence", "s08_cross_section", "s13_misc", "s12_late_and_residual"],
    "F3_feature_persistence.txt": ["s03_time_dependence", "s10_shape"],
    "F4_feature_label_relation.txt": ["s04_feature_return", "s08_cross_section", "s10_shape", "s12_late_and_residual"],
    "F5_f05_burst_days.txt": ["s06_f05_bursts", "s05_anomalies"],
    "F6_f07_f10_interaction.txt": ["s11_interaction", "s14_scans"],
    "F7_stability_regimes.txt": ["s07_regimes", "s12_late_and_residual", "s15_regime_c", "s10_shape", "s14_scans", "s16_f02"],
    "F8_leakage.txt": ["s09_leakage", "s04_feature_return"],
    "F9_negative_scans.txt": ["s14_scans", "s11_interaction", "s10_shape", "s07_regimes", "s08_cross_section", "s03_time_dependence", "s05_anomalies", "s13_misc", "s16_f02", "s12_late_and_residual"],
}


def main():
    only_bundle = "--bundle-only" in sys.argv
    if not only_bundle:
        for s in SCRIPTS:
            path = os.path.join(HERE, s + ".py")
            r = subprocess.run([sys.executable, "-I", path], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                sys.stderr.write(r.stderr)
                raise SystemExit(f"{s} failed with exit status {r.returncode}")
            print("ran", s)
    os.makedirs(os.path.join(HERE, "facts"), exist_ok=True)
    for name, parts in BUNDLES.items():
        chunks = []
        for p in parts:
            with open(os.path.join(HERE, "out", p + ".txt"), encoding="utf-8") as fh:
                chunks.append(f"#### from out/{p}.txt (written by {p}.py) ####\n" + fh.read().rstrip("\n") + "\n")
        with open(os.path.join(HERE, "facts", name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(chunks))
        print("wrote", name)


if __name__ == "__main__":
    main()
