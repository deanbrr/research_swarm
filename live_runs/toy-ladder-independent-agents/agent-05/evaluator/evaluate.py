"""Scores a candidate's predictions with negative squared error per row.  Standard library only."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--candidate"); ap.add_argument("--split"); ap.add_argument("--out")
ap.add_argument("--public"); ap.add_argument("--sealed")
a = ap.parse_args()
try:
    folder = a.public if a.split == "train" else a.sealed
    rows = json.loads((Path(folder) / f"{a.split}.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("candidate", a.candidate)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    inputs = [{"a": r["a"], "b": r["b"], "c": r["c"]} for r in rows]   # the outcome is never handed over
    pred = mod.predict(inputs)
    if not isinstance(pred, (list, tuple)) or len(pred) != len(rows):
        raise ValueError(f"predict must return a list of {len(rows)} numbers")
    pred = [float(p) for p in pred]
    if not all(math.isfinite(p) for p in pred):
        raise ValueError("predictions must be finite")
    units = [-(r["y"] - p) ** 2 for r, p in zip(rows, pred)]
    mse = -sum(units) / len(units)
    res = {"valid": True, "score": -mse, "unit_ids": [r["id"] for r in rows], "unit_scores": units,
           "metrics": {"mse": mse, "max_abs_prediction": max(abs(p) for p in pred)},
           "diagnostics": {"rmse": math.sqrt(mse), "mean_prediction": sum(pred) / len(pred)}}
except Exception as exc:
    res = {"valid": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
Path(a.out).write_text(json.dumps(res), encoding="utf-8")
