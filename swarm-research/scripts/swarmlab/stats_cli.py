"""`swarm stats`: the verification statistics as a calculator.

Any function of the statistics modules can be called by name with a JSON object of keyword
arguments.  This is how a skeptic agent, or a person auditing somebody else's backtest, gets a
deflated Sharpe ratio or a Diebold-Mariano test without writing code:

    swarm stats list
    swarm stats help  --json '{"name": "dsr"}'
    swarm stats dsr   --json '{"sr": 0.158, "n": 1250, "skew": -3, "kurt": 10, "n_trials": 100, "var_trials": 0.002}'
    swarm stats wilcoxon_signed_rank --file diffs.json

Arrays are JSON lists.  A value of the form {"@file": "path.json"} is replaced by the JSON content
of that file, and {"@csv": "path.csv", "column": "name"} by a numeric column, so large series never
have to be pasted onto a command line.
"""

from __future__ import annotations

import csv
import importlib
import inspect
from pathlib import Path
from typing import Any, Callable

from .util import SwarmError, read_json

MODULES = ("stats_core", "stats_finance", "stats_predictive", "opt_verify")


def registry() -> dict[str, Callable]:
    out: dict[str, Callable] = {}
    for name in MODULES:
        try:
            mod = importlib.import_module(f"swarmlab.{name}")
        except ModuleNotFoundError:
            continue
        for fname, fn in inspect.getmembers(mod, inspect.isfunction):
            if fname.startswith("_") or fn.__module__ != mod.__name__:
                continue
            out.setdefault(fname, fn)
            out[f"{name}.{fname}"] = fn
    return out


def _resolve(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) >= {"@file"}:
            return read_json(value["@file"])
        if "@csv" in value:
            col = value.get("column")
            with open(value["@csv"], newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if not rows:
                raise SwarmError(f"empty csv: {value['@csv']}")
            if col is None:
                col = next(iter(rows[0]))
            try:
                return [float(r[col]) for r in rows if r.get(col) not in (None, "")]
            except KeyError:
                raise SwarmError(f"column {col!r} not in {value['@csv']}", columns=list(rows[0]))
        return {k: _resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v) for v in value]
    return value


def _jsonable(x: Any) -> Any:
    try:
        import numpy as np

        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
    except ModuleNotFoundError:  # pragma: no cover
        pass
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Path):
        return x.as_posix()
    if hasattr(x, "numerator") and hasattr(x, "denominator") and not isinstance(x, (int, float, bool)):
        return {"fraction": f"{x.numerator}/{x.denominator}", "value": float(x)}
    return x


def cli(args, _paths, _load_json_arg):
    reg = registry()
    name = args.name
    if name == "list":
        rows = {}
        for key, fn in sorted(reg.items()):
            if "." in key:
                continue
            doc = (inspect.getdoc(fn) or "").strip().splitlines()
            rows[key] = {"module": fn.__module__.split(".")[-1], "signature": str(inspect.signature(fn)), "about": doc[0] if doc else ""}
        return {"functions": rows, "count": len(rows), "usage": "swarm stats <name> --json '{...kwargs...}'  |  swarm stats help --json '{\"name\": \"<fn>\"}'"}
    payload = {}
    if getattr(args, "file", None) or getattr(args, "json", None):
        payload = _load_json_arg(args)
    if name == "help":
        target = (payload or {}).get("name")
        if target not in reg:
            raise SwarmError(f"unknown function {target!r}; run `swarm stats list`")
        fn = reg[target]
        return {"name": target, "module": fn.__module__, "signature": str(inspect.signature(fn)), "doc": inspect.getdoc(fn)}
    if name not in reg:
        close = [k for k in reg if name.lower() in k.lower() and "." not in k][:8]
        raise SwarmError(f"unknown function {name!r}", did_you_mean=close, hint="run `swarm stats list`")
    fn = reg[name]
    if not isinstance(payload, dict):
        raise SwarmError("the payload must be a JSON object of keyword arguments")
    try:
        kwargs = _resolve(payload)
    except SwarmError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise SwarmError(f"could not load the arguments of {name}: {type(exc).__name__}: {exc}")
    params = inspect.signature(fn).parameters
    unknown = [k for k in kwargs if k not in params and not any(p.kind == p.VAR_KEYWORD for p in params.values())]
    if unknown:
        raise SwarmError(f"{name} does not take {unknown}", signature=str(inspect.signature(fn)))
    try:
        result = fn(**kwargs)
    except SwarmError:
        raise
    except Exception as exc:  # a calculator called with the wrong kind of argument: say so, do not crash
        raise SwarmError(f"{name} failed: {type(exc).__name__}: {exc}", signature=str(inspect.signature(fn)))
    return {"function": name, "result": _jsonable(result)}
