"""Test 4b: which configuration does each walk-forward variant hold at the end of dev (the state in which a rule
without hindsight would enter the days after dev)?   Usage: python -I t4b_wf_last.py <train.npz> <wf.py> [...]
Describes the variant's choices; no score is computed or reported."""
import importlib.util, sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=False)
F = np.asarray(z["features"], dtype=np.float64); R = np.asarray(z["fwd_returns"], dtype=np.float64)
T = F.shape[0]
for path in sys.argv[2:]:
    spec = importlib.util.spec_from_file_location("wf", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    picks = []
    for t in range(T):
        mod.positions(F[:t + 1], R[:t])
        picks.append(mod._CONFIGS[mod._choice(t)])
    name = path.replace("\\", "/").split("/")[-1]
    first_snapshot = next((t for t in range(T) if picks[t] == ("linear", 3.0)), None)
    last_other = max((t for t in range(T) if not (picks[t][0] == "linear" and 2.0 <= picks[t][1] <= 4.0)), default=None)
    print("%s: configuration held on day 1499: %s h=%g ; on days 1490-1499: %s" % (name, picks[-1][0], picks[-1][1], sorted(set("%s h=%g" % p for p in picks[1490:]))))
    print("%s: first day on which (linear, h=3) is held: %s ; last day on which anything outside linear h=2..4 is held: %s ; days on (linear, h=3): %d of %d"
          % (name, first_snapshot, last_other, sum(1 for p in picks if p == ("linear", 3.0)), T))
