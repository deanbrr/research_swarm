"""Seat B.2: concatenate output files into one artifact per blackboard fact (the host checks quotes against one file).
Usage: python -I build_facts.py F1     (or F2, ...)
"""
import sys

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"

SETS = {
    "F1": ("facts/F1_prediction_solver_at_my_regime.txt",
           ["s00_regime.txt", "s01_solver_phi0.94_c1.80.txt", "s01_solver_phi0.94_c1.50.txt", "s01_solver_phi0.94_c2.10.txt",
            "s01_solver_phi0.92_c1.80.txt", "s01_solver_phi0.96_c1.80.txt", "s01_solver_phi0.94_c0.75.txt"]),
    "F2": ("facts/F2_replica_decomposition.txt", ["s02_scan_arms.txt", "s03_decompose.txt"]),
}

for key in sys.argv[1:]:
    dst, parts = SETS[key]
    chunks = []
    for p in parts:
        with open(SEAT + "/" + p, encoding="utf-8") as fh:
            chunks.append("#### from %s ####\n" % p + fh.read().rstrip("\n") + "\n")
    with open(SEAT + "/" + dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(chunks))
    print("wrote", dst)
