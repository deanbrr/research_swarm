"""Seat B.1: one line per evaluator reply (out/eval_<arm>.json), copied from the reply, nothing computed
except the ratio to the reference reply's score.

usage: uv run python summ.py <reference reply json> <reply json> [...]
"""
import json
import pathlib
import sys

ref = json.loads(pathlib.Path(sys.argv[1]).read_text())
print("EVALUATOR REPLIES (dev split, SW eval). reference = %s score %.6f" % (ref["id"], ref["public_score"]))
for p in sys.argv[1:]:
    r = json.loads(pathlib.Path(p).read_text())
    if "public_score" not in r or r.get("public_score") is None:
        print(pathlib.Path(p).name, "NO SCORE:", json.dumps(r)[:600])
        continue
    m = r["public_metrics"]
    dg = r.get("diagnostics", {})
    th = dg.get("net_sharpe_by_third", [])
    rt = ref["diagnostics"]["net_sharpe_by_third"]
    cm = dg.get("net_sharpe_at_cost_multiple", {})
    print("%s %-22s valid=%s health_ok=%s score=%.4f se=%.4f vs_ref=%+.2f%% gross_sharpe=%.4f turnover=%.4f gross_exposure=%.4f active_fraction=%.4f thirds=%s thirds_vs_ref=%s cost_x0123=%s violations=%s" % (
        r["id"], pathlib.Path(p).stem.replace("eval_", ""), r["valid"], r["health"]["ok"], r["public_score"], r["score_se"],
        100 * (r["public_score"] / ref["public_score"] - 1), m["gross_sharpe"], m["turnover"], m["gross_exposure"], m["active_fraction"],
        "/".join("%.3f" % x for x in th), "/".join("%+.1f%%" % (100 * (x / y - 1)) for x, y in zip(th, rt)),
        "/".join("%.2f" % cm[k] for k in ("0", "1", "2", "3")) if cm else "",
        json.dumps(r["health"].get("violations", []))))
