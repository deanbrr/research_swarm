"""Independent checking of optimization results: the certificate ladder.

A solver's "optimal" is a statement about its own tolerances and its own model.  This module
re-derives every part of such a claim with code that shares nothing with whatever produced it.
The rungs (they follow the kit's optimization research brief) are:

    L0  self-report         a claimed objective or status flag; nothing was checked: reject
    L1  primal certificate  the solution itself is re-checked: integer variables rounded exactly,
                            residuals per constraint family, objective recomputed.  Sound and
                            cheap, but one-sided: it says nothing about optimality
    L2  solver-attested     a branch-and-bound dual bound or status flag, perhaps replicated by a
                            second solver.  Relative to tolerances, blind to a shared wrong model
    L3  checkable bound     multipliers (weak duality), a Farkas ray, a dual function value:
                            the bound is recomputed here from the certificate alone
    L4  proof log           exact arithmetic plus a machine-checked log (VIPR).  Not built here

The design rule is one-sided error.  A certificate comes from an untrusted producer, so every
checker is built so that a wrong certificate can only WEAKEN the result: multipliers with the wrong
sign are clipped to zero, and a malformed vector gives the bound -inf or the verdict "not
certified".  Rounding is held to the same rule.  Linear bounds and rays are computed in exact
rational arithmetic by default, feasibility verdicts are exact for the stored numbers, and where
floating point is used for a bound its rounding error is subtracted and the record says
``rigorous: False``.  Nothing in this file can turn a bad certificate into a better bound.

Conventions
-----------
* Problems are minimisations unless a ``sense`` argument says otherwise.  Only
  ``certificate_profile`` and ``paired_instance_test`` take the kit's higher-is-better scores.
* Problem data (costs, matrices, bounds) are the evaluator's own and are trusted: malformed data
  raise ``ValueError``.  Claims (a solution ``x``, multipliers ``lam``/``nu``, a ray ``y``) are not:
  they never raise, they produce the weakest verdict together with an ``error`` text.
* Exact arithmetic takes a float at its exact binary value (``0.1`` is not 1/10).  Pass integers,
  ``Fraction`` objects or strings such as ``"1/10"`` when the data are decimal or rational.
* Records are plain dicts that ``json.dumps`` accepts.  Exact values are strings ``"p/q"``; a float
  printed next to an exact bound is rounded in the safe direction; missing bounds are ``-inf``.
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Rational, Real
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy import linalg as sla
from scipy.special import stdtrit

from . import stats_core as sc

__all__ = [
    "EVIDENCE_LEVELS", "round_then_check", "recompute_objective", "dual_bound_lp", "farkas_infeasibility_check",
    "qp_dual_bound", "kkt_residuals", "gap", "primal_gap", "primal_integral", "performance_profile",
    "shifted_geometric_mean", "paired_instance_test", "mak_morton_wood_interval", "selection_inflation",
    "knapsack_min_cost", "certificate_profile",
]

EVIDENCE_LEVELS = {
    "L0": "self-report: nothing was independently checked",
    "L1": "primal certificate: the solution was re-checked and its objective recomputed; optimality is not addressed",
    "L2": "solver-attested bound: a solver's own dual bound or status, valid up to its tolerances and its model",
    "L3": "independently checked bound: recomputed by a checker from a certificate (multipliers, ray, dual value)",
    "L4": "machine-checked proof log in exact arithmetic",
}
_BOUND_LEVELS = {"solver_attested": "L2", "replicated": "L2", "independent": "L3", "exact": "L4"}
_CONTRADICTION = "contradictory evidence: a checked bound and a checked objective cannot both be right, so neither is relied on"

_EPS = 2.0**-52  # spacing of doubles at 1: twice the unit roundoff, so every error bound below has a factor 2 to spare
_REL_GAP_FLOOR = 1e-10
_ROW_SENSES = ("<=", ">=", "==")


# ------------------------------------------------------------------------ numbers


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (Real, Decimal, str)) and not isinstance(value, bool)


def _frac(value: Any, name: str) -> Fraction:
    """Exact rational value of an int, a float (its binary value), a Fraction, a Decimal or a string like '2/3'.

    Booleans count as 0 and 1, as they do when numpy reads the same data on the floating-point paths.
    """
    if value is None:
        raise ValueError(f"{name}: expected a number, got None")
    if isinstance(value, (bool, np.bool_)):
        return Fraction(int(value))
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{name}: expected a finite number, got {value!r}")
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value.strip())
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"{name}: {value!r} is not a number") from None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}: expected a number, got {value!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{name}: expected a finite number, got {value!r}")
    return Fraction(f)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, str):
        value = _frac(value, name)
    if value is None:
        raise ValueError(f"{name}: expected a number, got None")
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}: expected a finite number, got {value!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{name}: expected a finite number, got {value!r}")
    return f


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name}: expected an integer, got {value!r}")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Rational):
        if value.denominator == 1:
            return int(value.numerator)
    elif isinstance(value, Real):
        f = float(value)
        if math.isfinite(f) and f.is_integer():
            return int(f)
    raise ValueError(f"{name}: expected an integer, got {value!r}")


def _inf_sign(value: Any) -> int:
    """+1 / -1 when ``value`` denotes an infinity (a float, or a string float() reads as one), else 0."""
    if isinstance(value, str):
        try:
            f = float(value)
        except ValueError:
            return 0
    elif isinstance(value, Real) and not isinstance(value, (bool, Rational)):
        f = float(value)
    else:
        return 0
    if math.isinf(f):
        return 1 if f > 0 else -1
    return 0


def _float_down(q: Fraction) -> float:
    """The largest double that does not exceed ``q``: the float shown beside an exact lower bound stays valid."""
    try:
        f = q.numerator / q.denominator  # int / int is correctly rounded
    except OverflowError:
        return float(np.finfo(float).max) if q > 0 else -math.inf
    if Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def _float_up(q: Fraction) -> float:
    """The smallest double that is not below ``q``."""
    return -_float_down(-q) + 0.0


def _float_near(q: Fraction) -> float:
    try:
        return q.numerator / q.denominator
    except OverflowError:
        return math.inf if q > 0 else -math.inf


def _objective_sense(sense: Any) -> str:
    key = str(sense).strip().lower()
    if key in ("min", "minimize", "minimise"):
        return "min"
    if key in ("max", "maximize", "maximise"):
        return "max"
    raise ValueError(f"sense must be 'min' or 'max' (got {sense!r})")


def _row_senses(senses: Any, m: int) -> list[str]:
    if senses is None:
        return ["<="] * m
    out = [senses] * m if isinstance(senses, str) else _sequence(senses, "senses")
    if len(out) != m:
        raise ValueError(f"senses has {len(out)} entries, expected {m}")
    for s in out:
        if s not in _ROW_SENSES:
            raise ValueError(f"a row sense must be one of '<=', '>=', '==' (got {s!r})")
    return out


# ------------------------------------------------------------------------ vectors


def _float_vector(values: Any, name: str, n: int | None = None) -> np.ndarray:
    """Trusted problem data as a finite 1-D float array."""
    seq = _sequence(values, name)
    try:
        a = np.array(seq, dtype=float)
    except (TypeError, ValueError, OverflowError):
        a = np.array([_finite_float(v, name) for v in seq], dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a flat sequence of numbers")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite numbers")
    if n is not None and a.size != n:
        raise ValueError(f"{name} has {a.size} entries, expected {n}")
    return a


def _sequence(values: Any, name: str) -> list:
    """A list of the items of ``values``; text, mappings and scalars are not sequences here."""
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a sequence")
    try:
        return list(values)
    except TypeError:
        raise ValueError(f"{name} must be a sequence") from None


def _exact_vector(values: Any, name: str) -> list[Fraction]:
    """Trusted problem data as exact rationals."""
    return [_frac(v, name) for v in _sequence(values, name)]


def _untrusted_vector(values: Any, n: int, name: str) -> tuple[np.ndarray | None, str | None]:
    """A finite float vector of length ``n``, or ``(None, reason)``.  Never raises: the input is somebody's claim."""
    try:
        seq = _sequence(values, name)
        try:
            a = np.array(seq, dtype=float)
        except (TypeError, ValueError, OverflowError):
            a = np.array([_finite_float(v, name) for v in seq], dtype=float)
    except ValueError:
        return None, f"{name} is not a vector of finite numbers"
    if a.ndim != 1:
        return None, f"{name} is not a one-dimensional vector"
    if a.size != n:
        return None, f"{name} has {a.size} entries, expected {n}"
    if not np.all(np.isfinite(a)):
        return None, f"{name} contains NaN or infinite entries"
    return a, None


def _untrusted_fractions(values: Any, n: int, name: str) -> tuple[list[Fraction] | None, str | None]:
    """Exact rationals of length ``n``, or ``(None, reason)``.  Never raises."""
    try:
        seq = _sequence(values, name)
        if len(seq) != n:
            return None, f"{name} has {len(seq)} entries, expected {n}"
        return [_frac(v, name) for v in seq], None
    except ValueError:
        return None, f"{name} is not a vector of finite numbers"


def _bound_arg(bound: Any, name: str) -> Any:
    """None, a scalar, or a list with one entry per variable (None or an infinity means 'no bound')."""
    if bound is None or _is_scalar(bound):
        return bound
    return _sequence(bound, name)


def _bounds(lower: Any, upper: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Float bound arrays with -inf / +inf where a bound is absent."""

    def one(v: Any, label: str, fill: float) -> float:
        sign = 0 if v is None else _inf_sign(v)
        if v is None or sign:
            if sign and (sign > 0) != (fill > 0):
                raise ValueError(f"{label} is infinite on the wrong side")
            return fill
        return _finite_float(v, label)

    def side(bound: Any, name: str, fill: float) -> np.ndarray:
        if bound is None or _is_scalar(bound):
            return np.full(n, fill if bound is None else one(bound, name, fill))
        if len(bound) != n:
            raise ValueError(f"{name} has {len(bound)} entries, expected {n}")
        return np.array([one(v, f"{name}[{j}]", fill) for j, v in enumerate(bound)], dtype=float)

    lo, hi = side(lower, "lower", -math.inf), side(upper, "upper", math.inf)
    bad = np.flatnonzero(lo > hi)
    if bad.size:
        raise ValueError(f"lower exceeds upper for variable {int(bad[0])}")
    return lo, hi


def _exact_bounds(lower: Any, upper: Any, n: int) -> tuple[list[Fraction | None], list[Fraction | None]]:
    """Exact bound lists with None where a bound is absent."""

    def side(bound: Any, name: str, positive: bool) -> list[Fraction | None]:
        if bound is None:
            return [None] * n
        seq = [bound] * n if _is_scalar(bound) else bound
        if len(seq) != n:
            raise ValueError(f"{name} has {len(seq)} entries, expected {n}")
        out: list[Fraction | None] = []
        for j, v in enumerate(seq):
            sign = 0 if v is None else _inf_sign(v)
            if v is None or sign:
                if sign and (sign > 0) != positive:
                    raise ValueError(f"{name}[{j}] is infinite on the wrong side")
                out.append(None)
            else:
                out.append(_frac(v, f"{name}[{j}]"))
        return out

    lo, hi = side(lower, "lower", False), side(upper, "upper", True)
    for j in range(n):
        if lo[j] is not None and hi[j] is not None and lo[j] > hi[j]:
            raise ValueError(f"lower exceeds upper for variable {j}")
    return lo, hi


# ----------------------------------------------------------------------- matrices


class _Matrix:
    """A real matrix, dense or as coordinate triplets (duplicates add), read as binary doubles."""

    def __init__(self, n_rows: int, dense: np.ndarray | None = None, rows: np.ndarray | None = None,
                 cols: np.ndarray | None = None, vals: np.ndarray | None = None) -> None:
        self.n_rows = n_rows
        self.dense = dense
        self.rows, self.cols, self.vals = rows, cols, vals
        self.lookalike = False  # triplets of shape (n_rows, 3): on three variables they could be a dense matrix
        self._order: np.ndarray | None = None
        self._starts: np.ndarray | None = None

    @property
    def n_cols(self) -> int | None:
        """Column count when the representation fixes it (dense), else None."""
        return None if self.dense is None else int(self.dense.shape[1])

    @property
    def min_cols(self) -> int:
        if self.dense is not None:
            return int(self.dense.shape[1])
        return int(self.cols.max()) + 1 if self.cols.size else 0

    def activity(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(A x, |A| |x|, terms per row) in floating point; the last two bound the rounding error of the first."""
        with np.errstate(over="ignore", invalid="ignore"):
            if self.dense is not None:
                g = self.dense @ x
                s = np.abs(self.dense) @ np.abs(x)
                return g, s, np.full(self.n_rows, float(self.dense.shape[1]))
            prod = self.vals * x[self.cols]
            g = np.bincount(self.rows, weights=prod, minlength=self.n_rows).astype(float)
            s = np.bincount(self.rows, weights=np.abs(prod), minlength=self.n_rows).astype(float)
            return g, s, np.bincount(self.rows, minlength=self.n_rows).astype(float)

    def rmatvec(self, y: np.ndarray, n: int) -> np.ndarray:
        """A' y as a float vector of length ``n``."""
        if self.dense is not None:
            return self.dense.T @ y
        return np.bincount(self.cols, weights=self.vals * y[self.rows], minlength=n).astype(float)

    def row(self, i: int) -> tuple[list[int], list[float]]:
        """Column indices and values of the non-zero entries of row ``i``."""
        if self.dense is not None:
            r = self.dense[i]
            nz = np.flatnonzero(r)
            return nz.tolist(), r[nz].tolist()
        if self._order is None:
            self._order = np.argsort(self.rows, kind="stable")
            self._starts = np.searchsorted(self.rows[self._order], np.arange(self.n_rows + 1))
        sel = self._order[self._starts[i]:self._starts[i + 1]]
        return self.cols[sel].tolist(), self.vals[sel].tolist()


def _matrix(A: Any, n_rows: int | None, name: str) -> _Matrix:
    """Parse a dense list of rows, or coordinate triplets when ``n_rows`` is given or ``A`` is {'n_rows', 'triplets'}."""
    if isinstance(A, Mapping):
        if "triplets" not in A or "n_rows" not in A:
            raise ValueError(f"{name}: a sparse matrix is {{'n_rows': m, 'triplets': [[row, col, value], ...]}}")
        mat = _matrix(A["triplets"], _as_int(A["n_rows"], f"{name} n_rows"), name)
        mat.lookalike = False  # this form says "triplets" in so many words
        return mat
    try:
        a = np.array(A, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}: expected numbers in equal-length rows") from None
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: entries must be finite")
    empty = np.zeros(0, dtype=np.intp)
    if n_rows is not None:
        if n_rows < 0:
            raise ValueError(f"{name}: n_rows must be non-negative")
        if a.size == 0:
            return _Matrix(n_rows, rows=empty, cols=empty, vals=np.zeros(0))
        if a.ndim != 2 or a.shape[1] != 3:
            raise ValueError(f"{name}: the sparse form needs [row, col, value] triplets")
        ri, ci = a[:, 0], a[:, 1]
        if np.any(ri != np.floor(ri)) or np.any(ci != np.floor(ci)) or np.any(ri < 0) or np.any(ci < 0) or np.any(ri >= n_rows):
            raise ValueError(f"{name}: triplet indices must be integers with 0 <= row < n_rows and col >= 0")
        mat = _Matrix(n_rows, rows=ri.astype(np.intp), cols=ci.astype(np.intp), vals=a[:, 2].copy())
        mat.lookalike = a.shape[0] == n_rows
        return mat
    if a.size == 0 and a.ndim == 1:
        return _Matrix(0, rows=empty, cols=empty, vals=np.zeros(0))
    if a.ndim != 2:
        raise ValueError(f"{name}: the dense form needs a list of equal-length rows")
    return _Matrix(int(a.shape[0]), dense=a)


def _check_shape(mat: _Matrix, m: int, n: int, name: str) -> None:
    if mat.n_rows != m:
        raise ValueError(f"{name} has {mat.n_rows} rows, expected {m}")
    if mat.dense is not None and mat.n_cols != n:
        raise ValueError(f"{name} has {mat.n_cols} columns, expected {n}")
    if mat.min_cols > n:
        raise ValueError(f"{name} refers to column {mat.min_cols - 1} but there are only {n} variables")


def _exact_entries(A: Any, n_rows: int, n_cols: int, name: str) -> list[tuple[int, int, Fraction]]:
    """Non-zero entries (row, col, exact value) of a dense or {'n_rows', 'triplets'} matrix."""
    out: list[tuple[int, int, Fraction]] = []
    if isinstance(A, Mapping):
        if "triplets" not in A or "n_rows" not in A:
            raise ValueError(f"{name}: a sparse matrix is {{'n_rows': m, 'triplets': [[row, col, value], ...]}}")
        if _as_int(A["n_rows"], f"{name} n_rows") != n_rows:
            raise ValueError(f"{name} has {A['n_rows']} rows, expected {n_rows}")
        for t in _sequence(A["triplets"], f"{name} triplets"):
            t = _sequence(t, f"{name} triplet")
            if len(t) != 3:
                raise ValueError(f"{name}: the sparse form needs [row, col, value] triplets")
            i, j = _as_int(t[0], f"{name} row index"), _as_int(t[1], f"{name} column index")
            if not (0 <= i < n_rows and 0 <= j < n_cols):
                raise ValueError(f"{name}: triplet index ({i}, {j}) is outside {n_rows} x {n_cols}")
            v = _frac(t[2], name)
            if v:
                out.append((i, j, v))
        return out
    rows = _sequence(A, name)
    if len(rows) != n_rows:
        raise ValueError(f"{name} has {len(rows)} rows, expected {n_rows}")
    for i, row in enumerate(rows):
        row = _sequence(row, f"{name} row {i}")
        if len(row) != n_cols:
            raise ValueError(f"{name} row {i} has {len(row)} entries, expected {n_cols}")
        for j, v in enumerate(row):
            if type(v) in (int, float) and v == 0:
                continue
            q = _frac(v, name)
            if q:
                out.append((i, j, q))
    return out


# --------------------------------------------------------- L1: primal certificates


def _families(families: Any) -> list[tuple[str, str, _Matrix, np.ndarray]]:
    out = []
    for pos, fam in enumerate(_sequence(families, "families (a list of {name, A, sense, b} records)")):
        if not isinstance(fam, Mapping):
            raise ValueError("each constraint family must be a {name, A, sense, b} record")
        missing = [key for key in ("A", "sense", "b") if key not in fam]
        if missing:
            raise ValueError(f"constraint family {pos} lacks {missing}")
        name = str(fam.get("name", f"family_{pos}"))
        if fam["sense"] not in _ROW_SENSES:
            raise ValueError(f"family {name!r}: sense must be one of '<=', '>=', '==' (got {fam['sense']!r})")
        form = fam.get("format")
        if form not in (None, "dense", "triplets"):
            raise ValueError(f"family {name!r}: format must be 'dense' or 'triplets' (got {form!r})")
        n_rows = None if fam.get("n_rows") is None else _as_int(fam["n_rows"], f"family {name!r} n_rows")
        if form == "triplets" and n_rows is None:
            raise ValueError(f"family {name!r}: the triplet form needs n_rows")
        mat = _matrix(fam["A"], None if form == "dense" else n_rows, f"family {name!r}")
        if form == "dense" and n_rows is not None and n_rows != mat.n_rows:
            raise ValueError(f"family {name!r}: n_rows is {n_rows} but A has {mat.n_rows} rows")
        if form is not None:
            mat.lookalike = False
        b = fam["b"]
        rhs = np.full(mat.n_rows, _finite_float(b, f"family {name!r} b")) if _is_scalar(b) else \
            _float_vector(b, f"family {name!r} b", mat.n_rows)
        out.append((name, fam["sense"], mat, rhs))
    return out


def _integer_indices(integer_idx: Any) -> list[int]:
    if integer_idx is None:
        return []
    out = []
    for v in _sequence(integer_idx, "integer_idx"):
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("integer_idx lists variable indices; it is not a boolean mask")
        i = _as_int(v, "integer_idx")
        if i < 0:
            raise ValueError("integer_idx entries must be non-negative")
        out.append(i)
    if len(set(out)) != len(out):
        raise ValueError("integer_idx repeats an index (a 0/1 mask was probably passed instead of a list of indices)")
    return sorted(out)


def _family_record(name: str, sense: str, b: np.ndarray, g: np.ndarray, s: np.ndarray, k: np.ndarray,
                   tol_abs: float, tol_rel: float, exact_activity: Callable[[int], Fraction],
                   row_ids: np.ndarray | None = None) -> dict:
    """Residual statistics of one family.  Rows the float evaluation cannot decide are recomputed exactly.

    ``g`` is the computed activity, ``s`` the same sum with absolute values and ``k`` its number of
    terms, so that |g - exact| <= (k + 3) eps (s + |b|) covers the dot product and the subtraction
    of b (Higham, Accuracy and Stability of Numerical Algorithms, section 3.1).  A row is declared
    violated or satisfied from the float value only when that margin cannot change the answer.
    """
    m = int(b.size)
    base = {"name": name, "sense": sense, "n_rows": m}
    if m == 0:
        return {**base, "n_violated": 0, "max_abs": 0.0, "max_rel": 0.0, "sum_abs": 0.0, "worst_row": None}
    with np.errstate(over="ignore", invalid="ignore"):
        diff = g - b
        res = np.maximum(diff, 0.0) if sense == "<=" else (np.maximum(-diff, 0.0) if sense == ">=" else np.abs(diff))
        scale = 1.0 + np.abs(b)
        tol = tol_abs + tol_rel * scale
        guard = (k + 3.0) * _EPS * (s + np.abs(b))
        violated = res - guard > tol
        satisfied = res + guard <= tol
    for i in np.flatnonzero(~(violated | satisfied)).tolist():
        d = exact_activity(i) - Fraction(float(b[i]))
        exact = max(d, Fraction(0)) if sense == "<=" else (max(-d, Fraction(0)) if sense == ">=" else abs(d))
        violated[i] = math.isfinite(tol[i]) and exact > Fraction(float(tol[i]))
        res[i] = _float_near(exact)
    top = int(np.argmax(res))
    worst = None if not res[top] > 0.0 else (top if row_ids is None else int(row_ids[top]))
    with np.errstate(over="ignore", invalid="ignore"):
        return {**base, "n_violated": int(np.count_nonzero(violated)), "max_abs": float(res[top]),
                "max_rel": float(np.max(res / scale)), "sum_abs": float(np.sum(res)), "worst_row": worst}


def round_then_check(x: Any, families: Sequence[Mapping[str, Any]], integer_idx: Iterable[int] = (),
                     lower: Any = None, upper: Any = None, tol_abs: float = 1e-9, tol_rel: float = 0.0) -> dict:
    """Round the integer variables of a claimed solution, then re-check every linear constraint family.

    Formula.  Each integer variable is replaced by the nearest integer (ties to even) and the largest
    change is recorded as ``integrality.max_dev``.  On the rounded point, a row a'x <= b has residual
    max(0, a'x - b), a row a'x >= b has max(0, b - a'x), a row a'x == b has |a'x - b|; the relative
    residual is residual / (1 + |b|).  A row is violated when residual > tol_abs + tol_rel * (1 + |b|),
    and the point is feasible when no row of any family and no variable bound is violated.

    Why round first.  A solver accepts y = 2e-7 as "integer 0" and then uses M * y to open capacity:
    the reported optimum is not a solution of the problem.  Checking the raw vector at solver
    tolerances cannot see this, checking the rounded vector does (Gurobi's "trickle flow" guidance;
    reproduced with HiGHS 1.16.0 in the research brief, where a reported 0.0045 hides a true 1000.005).

    Inputs.  ``families`` is a list of ``{name, A, sense, b}`` with sense in '<=', '>=', '=='.  ``A``
    is a dense list of rows, or, when the family also carries ``n_rows``, a list of
    ``[row, col, value]`` triplets (duplicates add).  An optional ``format`` ('dense' or 'triplets')
    states the form outright; it is demanded in the one case the data cannot settle, ``n_rows`` rows
    of three numbers on a three-variable problem.  ``b`` is a list or one number for every row.
    ``lower`` / ``upper`` are None, one number, or a list with None / infinity for "no bound"; they
    are reported as the families ``lower_bounds`` and ``upper_bounds``, whose ``worst_row`` is a
    variable index.  ``integer_idx`` lists the indices of the integer variables (not a 0/1 mask).

    Returns ``{feasible, error, n, tol_abs, tol_rel, integrality: {rounded, n_integer, max_dev,
    n_nonintegral}, families: [{name, sense, n_rows, n_violated, max_abs, max_rel, sum_abs,
    worst_row}], x_rounded}``.  ``worst_row`` is the row with the largest residual (None when every
    residual is zero) and ``n_nonintegral`` counts integer variables moved by more than ``tol_abs``.
    Recompute the objective from ``x_rounded``, never from the vector that was submitted.

    Tolerances.  The default asks for 1e-9 absolute, which is stricter than what solvers deliver on
    continuous rows (their feasibility tolerances are 1e-6 to 1e-9).  The tolerance is part of the
    problem's contract: fix it in the evaluator and state it, rather than loosen it per candidate.

    Exactness.  Data are read as binary doubles.  The violated / satisfied decision of every row is
    exact for those doubles: rows within rounding error of their threshold are re-evaluated in
    rational arithmetic, so floating point inside this checker cannot flip a verdict.  The reported
    residuals are floats.

    One-sidedness.  A rejection is a statement about the rounded point, not about the problem.  A
    solver's point can be feasible at solver tolerances and fail here once its integers are exact,
    typically where integers enter equality rows with large coefficients.  The repair is the
    producer's job: fix the integers at their rounded values, re-solve the continuous variables,
    and submit that point.  This function never repairs a solution.

    Failure conditions.  A malformed ``x`` (wrong length, not numeric, NaN or infinite) is rejected
    with ``feasible = False`` and an ``error`` text; it never raises.  Malformed problem data raise
    ``ValueError``.  Linear constraints only: a nonlinear constraint has to be checked by the evaluator.
    """
    tol_abs, tol_rel = _finite_float(tol_abs, "tol_abs"), _finite_float(tol_rel, "tol_rel")
    if tol_abs < 0.0 or tol_rel < 0.0:
        raise ValueError("tolerances must be non-negative")
    fams = _families(families)
    int_idx = _integer_indices(integer_idx)
    lower, upper = _bound_arg(lower, "lower"), _bound_arg(upper, "upper")
    sizes = {mat.n_cols for _, _, mat, _ in fams if mat.dense is not None}
    sizes |= {len(bound) for bound in (lower, upper) if isinstance(bound, list)}
    if len(sizes) > 1:
        raise ValueError(f"the problem data disagree on the number of variables: {sorted(sizes)}")
    n_problem = sizes.pop() if sizes else None
    need = max([mat.min_cols for _, _, mat, _ in fams if mat.dense is None] + [int_idx[-1] + 1 if int_idx else 0])
    if n_problem is not None and need > n_problem:
        raise ValueError(f"a sparse family or integer_idx refers to variable {need - 1}, but there are {n_problem} variables")
    ambiguous = [name for name, _, mat, _ in fams if mat.lookalike]
    unclear = (f"family {ambiguous[0]!r} has n_rows rows of three numbers on a three-variable problem: it could be a dense "
               "matrix or triplets; add \"format\": \"dense\" or \"format\": \"triplets\"") if ambiguous else ""
    if ambiguous and n_problem == 3:
        raise ValueError(unclear)

    def rejected(reason: str) -> dict:
        return {"feasible": False, "error": reason, "n": None, "tol_abs": tol_abs, "tol_rel": tol_rel,
                "integrality": {"rounded": False, "n_integer": len(int_idx), "max_dev": None, "n_nonintegral": None},
                "families": [], "x_rounded": None}

    try:
        xv = np.array(x, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return rejected("x is not a vector of numbers")
    if xv.ndim != 1:
        return rejected("x is not a one-dimensional vector")
    n = int(xv.size)
    if n_problem is not None and n != n_problem:
        return rejected(f"x has {n} entries but the problem has {n_problem} variables")
    if need > n:
        return rejected(f"x has {n} entries but the problem refers to variable {need - 1}")
    if not np.all(np.isfinite(xv)):
        return rejected("x contains NaN or infinite entries")
    if ambiguous and n == 3:
        return rejected(unclear)
    lo, hi = _bounds(lower, upper, n)

    xr = xv.copy()
    max_dev, n_nonintegral = 0.0, 0
    if int_idx:
        idx = np.asarray(int_idx, dtype=np.intp)
        nearest = np.rint(xv[idx]) + 0.0
        dev = np.abs(xv[idx] - nearest)
        xr[idx] = nearest
        max_dev, n_nonintegral = float(dev.max()), int(np.count_nonzero(dev > tol_abs))

    def exact_x(j: int) -> Fraction:
        return Fraction(float(xr[j]))

    records = []
    for name, sense, bound in (("lower_bounds", ">=", lo), ("upper_bounds", "<=", hi)):
        var = np.flatnonzero(np.isfinite(bound))
        if var.size:
            vals = xr[var]
            records.append(_family_record(name, sense, bound[var], vals, np.abs(vals), np.ones(var.size), tol_abs, tol_rel,
                                          lambda i, var=var: exact_x(int(var[i])), row_ids=var))
    for name, sense, mat, b in fams:
        g, s, k = mat.activity(xr)

        def exact_activity(i: int, mat: _Matrix = mat) -> Fraction:
            cols, vals = mat.row(i)
            return sum((Fraction(v) * exact_x(j) for j, v in zip(cols, vals)), Fraction(0))

        records.append(_family_record(name, sense, b, g, s, k, tol_abs, tol_rel, exact_activity))
    return {"feasible": all(r["n_violated"] == 0 for r in records), "error": None, "n": n, "tol_abs": tol_abs,
            "tol_rel": tol_rel,
            "integrality": {"rounded": True, "n_integer": len(int_idx), "max_dev": max_dev, "n_nonintegral": n_nonintegral},
            "families": records, "x_rounded": xr.tolist()}


def recompute_objective(c: Any, x: Any, Q: Any = None, constant: float = 0.0) -> float:
    """Objective value  constant + c'x + 0.5 x'Qx  recomputed from the data (never taken from a solver).

    Convention.  The quadratic term carries the factor 0.5, as in ``qp_dual_bound``, OSQP, Clarabel
    and CVXOPT; a model written as x'Qx (Gurobi's convention) must pass 2Q.  Only the symmetric part
    of ``Q`` matters.  ``Q`` is a dense list of rows or ``{'n_rows': n, 'triplets': [[i, j, v], ...]}``.

    Call it on the ``x_rounded`` of a ``round_then_check`` record, so that the objective belongs to
    the point whose feasibility was checked.  The linear part is summed with ``math.fsum`` (the only
    rounding is in the individual products); the value is a float, not an exact rational.

    Failure conditions: raises ``ValueError`` when the lengths disagree or any entry is not finite.
    """
    cv = _float_vector(c, "c")
    xv = _float_vector(x, "x", cv.size)
    with np.errstate(over="ignore", invalid="ignore"):
        terms = [cv * xv]
        if Q is not None:
            mat = _matrix(Q, None, "Q")
            _check_shape(mat, xv.size, xv.size, "Q")
            terms.append(0.5 * xv * mat.activity(xv)[0])
    if not all(np.all(np.isfinite(t)) for t in terms):
        raise ValueError("the objective overflows a double")
    value = math.fsum([_finite_float(constant, "constant")] + [math.fsum(t.tolist()) for t in terms])
    if not math.isfinite(value):
        raise ValueError("the objective overflows a double")
    return value


# --------------------------------------------------------- L3: checkable bounds


def _dual_record(bound: float, exact: str | None, arithmetic: str, m: int, n: int, n_clipped: int = 0,
                 unbounded_var: int | None = None, error: str | None = None) -> dict:
    return {"bound": bound, "exact": exact, "arithmetic": arithmetic, "rigorous": arithmetic == "rational",
            "finite": math.isfinite(bound), "n_rows": m, "n_cols": n, "n_clipped": n_clipped,
            "unbounded_var": unbounded_var, "error": error}


def dual_bound_lp(c: Any, A: Any, b: Any, lam: Any, lower: Any, upper: Any, exact: bool = True, senses: Any = None) -> dict:
    """Lower bound on  min c'x  s.t.  A x <= b,  l <= x <= u  from ANY multiplier vector (weak duality).

    Formula.  Clip lam at zero, r = c + A'lam, and

        LB = -lam'b + sum_j min(r_j l_j, r_j u_j)        (r_j l_j if r_j > 0, r_j u_j if r_j < 0, else 0)

    Derivation.  For feasible x and lam >= 0,  c'x >= c'x + lam'(Ax - b) = r'x - lam'b, and r'x is
    at least its minimum over the box.  Integrality of x only removes points, so the bound also
    holds for the MILP (it is then limited by the integrality gap; a branch-and-bound-tight bound
    needs a tree certificate).  Nothing is assumed about lam: the optimal duals give the LP optimum,
    worse multipliers give a weaker but still valid bound.  Source: weak LP duality; the
    directed-rounding variant is Neumaier & Shcherbina, Math. Programming 99 (2004) 283-296.

    Conventions.  One Lagrangian for every row type, L(x, lam) = c'x + lam'(Ax - b).  ``senses``
    (default: all '<=') may give '<=', '>=' or '==' per row; a '<=' row needs lam_i >= 0, a '>=' row
    needs lam_i <= 0, an '==' row takes either sign, and entries with the wrong sign are set to zero
    (``n_clipped`` counts them: a large count usually means a flipped sign convention).  With
    ``scipy.optimize.linprog`` use ``lam = -res.ineqlin.marginals`` and ``-res.eqlin.marginals``.
    ``A`` is a dense list of rows or ``{'n_rows': m, 'triplets': [[i, j, v], ...]}``; bounds are a
    number, or a list with None / infinity for "no bound".

    Arithmetic.  ``exact=True`` computes in ``fractions.Fraction`` and returns ``exact`` as the string
    "p/q" together with ``bound``, the largest double not above it; this is a proof for the data as
    given.  A float counts at its binary value, so a bound computed from parsed floats certifies the
    binary-rounded instance: read instance numbers as decimal strings ("0.1") or integers when the
    proof has to be about the instance as written.  ``exact=False`` is plain floating point: quick,
    but its last digits are rounding and ``rigorous`` is False.  Use it for search feedback only.

    Failure conditions.  The bound is -inf when a variable with r_j > 0 has no lower bound or one
    with r_j < 0 has no upper bound (``unbounded_var``); give free variables their implied bounds.
    Unusable multipliers (wrong length, not numeric, NaN) also give -inf, with ``error`` set; they
    never raise.  Malformed problem data raise ``ValueError``.
    """
    if exact:
        return _dual_bound_exact(c, A, b, lam, lower, upper, senses)
    return _dual_bound_float(c, A, b, lam, lower, upper, senses)


def _dual_bound_exact(c: Any, A: Any, b: Any, lam: Any, lower: Any, upper: Any, senses: Any) -> dict:
    cq, bq = _exact_vector(c, "c"), _exact_vector(b, "b")
    n, m = len(cq), len(bq)
    sn = _row_senses(senses, m)
    entries = _exact_entries(A, m, n, "A")
    lo, hi = _exact_bounds(_bound_arg(lower, "lower"), _bound_arg(upper, "upper"), n)
    mu, err = _untrusted_fractions(lam, m, "lam")
    if mu is None:
        return _dual_record(-math.inf, None, "rational", m, n, error=err)
    n_clipped = 0
    for i, s in enumerate(sn):
        if (s == "<=" and mu[i] < 0) or (s == ">=" and mu[i] > 0):
            mu[i] = Fraction(0)
            n_clipped += 1
    r = list(cq)
    for i, j, a in entries:
        if mu[i]:
            r[j] += mu[i] * a
    total = -sum((mu[i] * bq[i] for i in range(m)), Fraction(0))
    for j in range(n):
        side = lo[j] if r[j] > 0 else (hi[j] if r[j] < 0 else Fraction(0))
        if side is None:
            return _dual_record(-math.inf, None, "rational", m, n, n_clipped, unbounded_var=j)
        total += r[j] * side
    return _dual_record(_float_down(total), str(total), "rational", m, n, n_clipped)


def _dual_bound_float(c: Any, A: Any, b: Any, lam: Any, lower: Any, upper: Any, senses: Any) -> dict:
    cv, bv = _float_vector(c, "c"), _float_vector(b, "b")
    n, m = int(cv.size), int(bv.size)
    sn = _row_senses(senses, m)
    mat = _matrix(A, None, "A")
    _check_shape(mat, m, n, "A")
    lo, hi = _bounds(_bound_arg(lower, "lower"), _bound_arg(upper, "upper"), n)
    mu, err = _untrusted_vector(lam, m, "lam")
    if mu is None:
        return _dual_record(-math.inf, None, "float", m, n, error=err)
    le, ge = np.array([s == "<=" for s in sn], dtype=bool), np.array([s == ">=" for s in sn], dtype=bool)
    wrong = (le & (mu < 0.0)) | (ge & (mu > 0.0))
    mu = np.where(wrong, 0.0, mu)
    n_clipped = int(np.count_nonzero(wrong))
    with np.errstate(over="ignore", invalid="ignore"):
        r = cv + mat.rmatvec(mu, n)
        if not np.all(np.isfinite(r)):
            return _dual_record(-math.inf, None, "float", m, n, n_clipped, error="floating-point overflow in the reduced costs")
        need_lo, need_hi = r > 0.0, r < 0.0
        open_side = (need_lo & np.isinf(lo)) | (need_hi & np.isinf(hi))
        if open_side.any():
            return _dual_record(-math.inf, None, "float", m, n, n_clipped, unbounded_var=int(np.flatnonzero(open_side)[0]))
        box = r * np.where(need_lo, lo, 0.0) * need_lo + r * np.where(need_hi, hi, 0.0) * need_hi
        value = float(-(mu @ bv) + box.sum())
    if not math.isfinite(value):
        return _dual_record(-math.inf, None, "float", m, n, n_clipped, error="floating-point overflow in the bound")
    return _dual_record(value, None, "float", m, n, n_clipped)


def farkas_infeasibility_check(rows: Any, y: Any, lower: Any, upper: Any, try_negation: bool = True) -> dict:
    """Does the multiplier vector ``y`` prove that the rows have no solution inside the box?

    Formula (Farkas' lemma, box form).  ``rows`` is a list of ``(a, sense, b)`` meaning a'x sense b.
    With y_i <= 0 on '<=' rows, y_i >= 0 on '>=' rows and any sign on '==' rows, every x that
    satisfies the rows satisfies the aggregate

        alpha'x >= beta,     alpha = sum_i y_i a_i,   beta = sum_i y_i b_i.

    The system is certified infeasible iff  max over l <= x <= u of alpha'x  <  beta, i.e. iff
    ``margin = beta - max_lhs`` is strictly positive.

    Conventions.  Entries of ``y`` with the wrong sign for their row are set to zero (``n_clipped``),
    which can only lose a certificate, never create one.  Solvers disagree about the sign of a dual
    ray, so when ``y`` does not certify and ``try_negation`` is on, -y is checked by the same rule;
    ``negated`` says which orientation the record describes (-y only if it certified).  Trying both
    is sound, because each is a full check.  Mind that this sign rule is the opposite of
    ``dual_bound_lp`` (there a '<=' row takes a non-negative multiplier).  ``a`` is a dense list or
    a ``{column: coefficient}`` mapping; bounds are a number, or a list with None / infinity for
    "no bound".  Unlike a multiplier bound, a ray is accept-or-reject: nothing is "weakened".

    Arithmetic.  Always exact rationals (floats at their binary value), because the test is a strict
    inequality.  ``exact`` holds the three quantities as "p/q" strings; the floats beside them are
    rounded against the certificate (``max_lhs`` up, ``rhs`` and ``margin`` down).  A margin that is
    tiny compared with the data is a proof about the stored numbers only: threshold it if the data
    were rounded when they were written.

    Failure conditions.  ``certified`` is False, never an exception, when ``y`` is unusable (wrong
    length, not numeric, NaN) or when alpha is non-zero in a direction the box leaves open
    (``unbounded_var``).  A False verdict does not mean the system is feasible.  Malformed problem
    data raise ``ValueError``.
    """
    parsed = []
    width = None
    for pos, row in enumerate(_sequence(rows, "rows")):
        row = _sequence(row, f"row {pos}")
        if len(row) != 3:
            raise ValueError(f"row {pos} must be (a, sense, b)")
        a, sense, b = row
        if sense not in _ROW_SENSES:
            raise ValueError(f"row {pos}: sense must be one of '<=', '>=', '==' (got {sense!r})")
        if isinstance(a, Mapping):
            coef = {_as_int(int(j) if isinstance(j, str) else j, f"row {pos} column"): _frac(v, f"row {pos}") for j, v in a.items()}
            if coef and min(coef) < 0:
                raise ValueError(f"row {pos}: negative column index")
        else:
            dense = _sequence(a, f"row {pos} coefficients")
            if width is None:
                width = len(dense)
            elif len(dense) != width:
                raise ValueError(f"row {pos} has {len(dense)} coefficients, expected {width}")
            coef = {j: _frac(v, f"row {pos}") for j, v in enumerate(dense) if not (type(v) in (int, float) and v == 0)}
        parsed.append((coef, sense, _frac(b, f"row {pos} b")))
    lower, upper = _bound_arg(lower, "lower"), _bound_arg(upper, "upper")
    sizes = {len(bound) for bound in (lower, upper) if isinstance(bound, list)} | ({width} if width is not None else set())
    if len(sizes) > 1:
        raise ValueError(f"the rows and bounds disagree on the number of variables: {sorted(sizes)}")
    need = max([max(coef) + 1 for coef, _, _ in parsed if coef] + [0])
    n = sizes.pop() if sizes else need
    if need > n:
        raise ValueError(f"a row refers to variable {need - 1}, but there are {n} variables")
    lo, hi = _exact_bounds(lower, upper, n)
    m = len(parsed)

    def record(certified: bool, error: str | None = None, n_clipped: int = 0, unbounded_var: int | None = None,
               max_lhs: Fraction | None = None, rhs: Fraction | None = None, negated: bool = False) -> dict:
        out = {"certified": certified, "max_lhs": None, "rhs": None, "margin": None, "exact": None, "negated": negated,
               "n_rows": m, "n_cols": n, "n_clipped": n_clipped, "unbounded_var": unbounded_var, "error": error}
        if rhs is not None:
            out["rhs"] = _float_down(rhs)
            if max_lhs is None:
                out["max_lhs"], out["margin"] = math.inf, -math.inf
            else:
                out["max_lhs"], out["margin"] = _float_up(max_lhs), _float_down(rhs - max_lhs)
                out["exact"] = {"max_lhs": str(max_lhs), "rhs": str(rhs), "margin": str(rhs - max_lhs)}
        return out

    def check(multipliers: list[Fraction], negated: bool) -> dict:
        n_clipped = 0
        alpha = [Fraction(0)] * n
        beta = Fraction(0)
        for (coef, sense, bq), yi in zip(parsed, multipliers):
            if (sense == "<=" and yi > 0) or (sense == ">=" and yi < 0):
                n_clipped += 1
                continue
            if yi:
                for j, a in coef.items():
                    alpha[j] += yi * a
                beta += yi * bq
        max_lhs = Fraction(0)
        for j in range(n):
            side = hi[j] if alpha[j] > 0 else (lo[j] if alpha[j] < 0 else Fraction(0))
            if side is None:
                return record(False, n_clipped=n_clipped, unbounded_var=j, rhs=beta, negated=negated)
            max_lhs += alpha[j] * side
        return record(max_lhs < beta, n_clipped=n_clipped, max_lhs=max_lhs, rhs=beta, negated=negated)

    yq, err = _untrusted_fractions(y, m, "y")
    if yq is None:
        return record(False, error=err)
    as_given = check(yq, False)
    if as_given["certified"] or not try_negation:
        return as_given
    flipped = check([-v for v in yq], True)
    return flipped if flipped["certified"] else as_given


def _qp_record(bound: float, exact: str | None, arithmetic: str, n: int, n_clipped: int = 0, allowance: float | None = None,
               reason: str | None = None, error: str | None = None) -> dict:
    return {"bound": bound, "exact": exact, "arithmetic": arithmetic, "rigorous": arithmetic == "rational",
            "finite": math.isfinite(bound), "n": n, "n_clipped": n_clipped, "allowance": allowance, "reason": reason,
            "error": error}


def _qp_data(P: Any, q: Any) -> tuple[np.ndarray, np.ndarray]:
    """(symmetric part of P, q) as float arrays; only the symmetric part enters x'Px."""
    qv = _float_vector(q, "q")
    n = int(qv.size)
    if n == 0:
        raise ValueError("the problem has no variables")
    mat = _matrix(P, None, "P")
    if mat.dense is None or mat.dense.shape != (n, n):
        raise ValueError(f"P must be a dense {n} x {n} matrix")
    return 0.5 * (mat.dense + mat.dense.T), qv


def _untrusted_scalar(value: Any, name: str) -> tuple[float | None, str | None]:
    try:
        return _finite_float(value, name), None
    except ValueError:
        return None, f"{name} is not a finite number"


def _inverse_quadratic_form(S: list[list[Fraction]], r: list[Fraction]) -> Fraction | None:
    """r' S^-1 r for symmetric S by exact LDL' elimination; None unless every pivot is positive (S positive definite)."""
    n = len(r)
    M = [row[:] for row in S]
    y = r[:]
    total = Fraction(0)
    for k in range(n):
        d = M[k][k]
        if d <= 0:
            return None
        total += y[k] * y[k] / d
        for i in range(k + 1, n):
            f = M[i][k] / d
            if f:
                y[i] -= f * y[k]
                row_i, row_k = M[i], M[k]
                for j in range(k + 1, n):
                    row_i[j] -= f * row_k[j]
    return total


def qp_dual_bound(P: Any, q: Any, lam: Any, nu: Any, exact: bool = False) -> dict:
    """Lower bound on  min 0.5 x'Px + q'x  s.t.  sum(x) = 1, x >= 0  from ANY multipliers (lam, nu).

    Formula.  With the Lagrangian  L = 0.5 x'Px + q'x - lam'x + nu (1'x - 1)  and P positive definite,

        g(lam, nu) = min_x L = -0.5 r' P^-1 r - nu,        r = q - lam + nu 1,

    and g <= optimum for every lam >= 0 and every nu (Lagrange duality; Boyd & Vandenberghe, Convex
    Optimization, ch. 5).  Negative entries of lam are clipped to zero (``n_clipped``).

    Sign convention.  nu multiplies (1'x - 1) with a PLUS sign and lam multiplies x with a MINUS
    sign; cvxpy's ``dual_value`` of ``sum(x) == 1`` is nu with this sign.  A flipped sign still gives
    a valid bound, only a useless one (research brief: -0.0894 instead of -0.0462), so a wrong
    convention shows up as a large gap and never as a false certificate.

    Arithmetic.  ``exact=True`` runs an exact LDL' elimination in ``fractions.Fraction`` (floats at
    their binary value): ``exact`` is the string "p/q", ``bound`` the largest double not above it.
    It costs O(n^3) rational operations, so it is for small n.  ``exact=False`` (default) uses
    floating point with a safety allowance: for any approximate solve z of P z = r,

        r' P^-1 r <= 2 r'z - z'Pz + |r - Pz|^2 / lambda_min(P),

    so an inaccurate solve can only lower the bound, and the rounding of each term is subtracted as
    well (``allowance`` is the total that was taken off).  It relies on LAPACK's smallest eigenvalue,
    reduced by 32 n eps |P|_F, and is therefore reported with ``rigorous = False``.

    Failure conditions.  The bound is -inf, with ``reason`` set, when P is not (numerically) positive
    definite: the dual function of a non-convex or singular problem is unbounded below or cannot be
    bounded here.  A sample covariance with more assets than observations is singular, so this
    certificate needs the regularised matrix the model really uses.  Unusable multipliers give -inf
    with ``error`` set; they never raise.  Malformed P or q raise ``ValueError``.  A small KKT
    residual is not a substitute for this bound.
    """
    if exact:
        return _qp_dual_bound_exact(P, q, lam, nu)
    Pm, qv = _qp_data(P, q)
    n = int(qv.size)
    lam_v, err = _untrusted_vector(lam, n, "lam")
    nu_f, err_nu = _untrusted_scalar(nu, "nu")
    if lam_v is None or nu_f is None:
        return _qp_record(-math.inf, None, "float", n, error=err or err_nu)
    n_clipped = int(np.count_nonzero(lam_v < 0.0))
    lam_p = np.maximum(lam_v, 0.0)
    not_pd = "P is not numerically positive definite: the dual function cannot be bounded below in floating point"
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            smallest = float(sla.eigvalsh(Pm, subset_by_index=[0, 0], check_finite=False)[0])
            # LAPACK's eigenvalues are exact for a matrix within a modest multiple of eps |P| of P: step well inside
            eig_min = smallest - 32.0 * n * _EPS * float(np.linalg.norm(Pm))
            if not eig_min > 0.0:
                return _qp_record(-math.inf, None, "float", n, n_clipped, reason=not_pd)
            r = qv - lam_p + nu_f
            z = sla.cho_solve(sla.cho_factor(Pm, check_finite=False), r, check_finite=False)
        except (sla.LinAlgError, ValueError):
            return _qp_record(-math.inf, None, "float", n, n_clipped, reason=not_pd)
        delta = 2.0 * _EPS * (np.abs(qv) + lam_p + abs(nu_f))
        az, Pz = np.abs(z), Pm @ z
        aPz = np.abs(Pm) @ az
        rho = np.abs(r - Pz) + (n + 3.0) * _EPS * (np.abs(r) + aPz) + delta
        tail = 0.5 * float(rho @ rho) * (1.0 + (n + 3.0) * _EPS) / eig_min
        lin, quad = float(r @ z), float(z @ Pz)
        lin_up = lin + (n + 3.0) * _EPS * float(np.abs(r) @ az) + float(delta @ az)
        quad_lo = quad - (2.0 * n + 5.0) * _EPS * float(az @ aPz)
        value = -nu_f - lin_up + 0.5 * quad_lo - tail
        value -= 8.0 * _EPS * (abs(nu_f) + abs(lin_up) + abs(quad_lo) + tail)
        allowance = (-nu_f - lin + 0.5 * quad) - value
    if not math.isfinite(value):
        return _qp_record(-math.inf, None, "float", n, n_clipped, reason="floating-point overflow in the dual function")
    return _qp_record(value, None, "float", n, n_clipped, allowance=float(allowance))


def _qp_dual_bound_exact(P: Any, q: Any, lam: Any, nu: Any) -> dict:
    qq = _exact_vector(q, "q")
    n = len(qq)
    if n == 0:
        raise ValueError("the problem has no variables")
    rows = [_sequence(row, "P row") for row in _sequence(P, "P")]
    if len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError(f"P must be a dense {n} x {n} matrix")
    Pq = [[_frac(v, "P") for v in row] for row in rows]
    S = [[(Pq[i][j] + Pq[j][i]) / 2 for j in range(n)] for i in range(n)]
    lam_q, err = _untrusted_fractions(lam, n, "lam")
    try:
        nu_q, err_nu = _frac(nu, "nu"), None
    except ValueError:
        nu_q, err_nu = None, "nu is not a finite number"
    if lam_q is None or nu_q is None:
        return _qp_record(-math.inf, None, "rational", n, error=err or err_nu)
    n_clipped = sum(1 for v in lam_q if v < 0)
    r = [qq[i] - max(lam_q[i], Fraction(0)) + nu_q for i in range(n)]
    form = _inverse_quadratic_form(S, r)
    if form is None:
        return _qp_record(-math.inf, None, "rational", n, n_clipped,
                          reason="P is not positive definite: the dual function is not bounded below for every r")
    value = -form / 2 - nu_q
    return _qp_record(_float_down(value), str(value), "rational", n, n_clipped)


def kkt_residuals(P: Any, q: Any, x: Any, lam: Any, nu: Any) -> dict:
    """KKT residuals of (x, lam, nu) for  min 0.5 x'Px + q'x  s.t.  sum(x) = 1, x >= 0.

    Formulas (same sign convention as ``qp_dual_bound``: L = 0.5 x'Px + q'x - lam'x + nu (1'x - 1)):

        stationarity      max_i |(P x + q - lam + nu 1)_i|
        primal_equality   |sum(x) - 1|
        primal_nonneg     max(0, -min x)
        dual_nonneg       max(0, -min lam)
        complementarity   max_i |lam_i x_i|

    plus ``objective`` = 0.5 x'Px + q'x and ``max_residual``.  Nothing is clipped: the residuals
    describe the vectors as given.  Source: Boyd & Vandenberghe, section 5.5.

    Use.  A diagnostic, not a certificate: on an ill-conditioned problem small residuals do not bound
    the distance to the optimum, and for a non-convex P they describe a stationary point only.  The
    certified gap is ``objective - qp_dual_bound(...)["bound"]``.  A stationarity residual near
    2 |nu| with everything else small means nu was passed with the opposite sign.

    Failure conditions.  Unusable x, lam or nu give infinite residuals with ``error`` set; they never
    raise.  Malformed P or q raise ``ValueError``.
    """
    Pm, qv = _qp_data(P, q)
    n = int(qv.size)
    xv, err_x = _untrusted_vector(x, n, "x")
    lam_v, err_l = _untrusted_vector(lam, n, "lam")
    nu_f, err_nu = _untrusted_scalar(nu, "nu")
    keys = ("stationarity", "primal_equality", "primal_nonneg", "dual_nonneg", "complementarity")
    if xv is None or lam_v is None or nu_f is None:
        return {**{key: math.inf for key in keys}, "max_residual": math.inf, "objective": None,
                "error": err_x or err_l or err_nu}
    with np.errstate(over="ignore", invalid="ignore"):
        Px = Pm @ xv
        values = [float(np.max(np.abs(Px + qv - lam_v + nu_f))), abs(math.fsum(xv.tolist()) - 1.0),
                  max(0.0, -float(xv.min())), max(0.0, -float(lam_v.min())), float(np.max(np.abs(lam_v * xv)))]
        objective = float(0.5 * (xv @ Px) + qv @ xv)
    values = [v if math.isfinite(v) else math.inf for v in values]
    return {**dict(zip(keys, values)), "max_residual": max(values),
            "objective": objective if math.isfinite(objective) else None, "error": None}


def knapsack_min_cost(costs: Any, weights: Any, capacity: Any, max_cells: int = 50_000_000) -> dict:
    """Exact 0/1 knapsack:  min sum_j c_j x_j  s.t.  sum_j w_j x_j <= W,  x binary, all data integers.

    Why it is here.  A Lagrangian bound  L(u) = u'b + min_{x in X} (c - A'u)'x  is valid only if the
    inner minimisation is solved to proven optimality.  When X is a knapsack set this routine is
    that inner step, in integers only, so the bound inherits no rounding: scale rational multipliers
    to a common denominator first.  Example (generalised assignment, assignment rows dualised with
    integer u_j):  L(u) = sum_j u_j + sum_i knapsack_min_cost(c_i - u, w_i, W_i)["cost"]  <= optimum.

    Method.  Dynamic programming over the capacity (Bellman): f[v] = cheapest selection of total
    weight at most v.  Items with a negative weight are complemented first (x -> 1 - x), items with
    a non-negative cost are never taken, weights are divided by their gcd, and the chosen items are
    recovered from the stored decisions.  Costs beyond 62 bits switch to Python integers.  The
    returned selection is re-evaluated in exact integers before it is returned.

    Returns ``{feasible, cost, x, weight, capacity, n_items}``.  ``feasible`` is False (with ``cost``
    and ``x`` None) only when even the lightest selection, every negative-weight item and nothing
    else, exceeds the capacity; that needs a negative capacity.

    Failure conditions.  Raises ``ValueError`` for non-integer data, for costs and weights of
    different length, or when the table of max(items, 16) * (capacity / gcd + 1) cells would exceed
    ``max_cells`` (the default keeps time near a second and memory under about 100 MB).
    """
    c = [_as_int(v, "costs") for v in _sequence(costs, "costs")]
    w = [_as_int(v, "weights") for v in _sequence(weights, "weights")]
    cap = _as_int(capacity, "capacity")
    max_cells = _as_int(max_cells, "max_cells")
    n = len(c)
    if len(w) != n:
        raise ValueError(f"costs has {n} entries but weights has {len(w)}")
    flipped = [wj < 0 for wj in w]
    cc = [-cj if fl else cj for cj, fl in zip(c, flipped)]
    ww = [abs(wj) for wj in w]
    room = cap + sum(-wj for wj in w if wj < 0)
    if room < 0:
        return {"feasible": False, "cost": None, "x": None, "weight": None, "capacity": cap, "n_items": n}
    take = [0] * n
    items = []
    for j in range(n):
        if cc[j] < 0:
            if ww[j] == 0:
                take[j] = 1
            elif ww[j] <= room:
                items.append(j)
    if sum(ww[j] for j in items) <= room:
        for j in items:
            take[j] = 1
    elif items:
        scale = math.gcd(*[ww[j] for j in items])
        room_s = room // scale
        if max(len(items), 16) * (room_s + 1) > max_cells:
            raise ValueError(f"knapsack too large for an exact table: {len(items)} items x capacity {room_s} "
                             f"exceeds max_cells = {max_cells}")
        dtype: Any = np.int64 if sum(-cc[j] for j in items) < 2**62 else object
        f = np.zeros(room_s + 1, dtype=dtype)
        decisions = []
        for j in items:
            wj = ww[j] // scale
            cand = f[: room_s + 1 - wj] + cc[j]
            better = np.asarray(cand < f[wj:], dtype=bool)
            f[wj:] = np.where(better, cand, f[wj:])
            decisions.append(np.packbits(better))
        left = room_s
        for j, bits in zip(reversed(items), reversed(decisions)):
            at = left - ww[j] // scale
            if at >= 0 and (int(bits[at >> 3]) >> (7 - (at & 7))) & 1:
                take[j] = 1
                left = at
        if sum(cc[j] for j in items if take[j]) != int(f[room_s]):
            raise RuntimeError("knapsack_min_cost: the recovered selection does not reproduce the table value")
    x = [1 - t if fl else t for t, fl in zip(take, flipped)]
    weight = sum(wj * xj for wj, xj in zip(w, x))
    if weight > cap:
        raise RuntimeError("knapsack_min_cost: the recovered selection violates the capacity")
    return {"feasible": True, "cost": sum(cj * xj for cj, xj in zip(c, x)), "x": x, "weight": weight, "capacity": cap,
            "n_items": n}


# ------------------------------------------------------------------------ the gap


def gap(objective: float, bound: float, sense: str = "min") -> dict:
    """Optimality gap between a checked objective and a bound, by ONE fixed formula.

        abs = |objective - bound|,        rel = abs / max(|objective|, 1e-10)

    with the independently recomputed primal objective in the denominator (the HiGHS and Gurobi
    convention).  Solvers disagree: SCIP divides by min(|primal|, |dual|) and reports infinity when
    the signs differ, so primal 100 / dual 95 is 5% here and 5.26% there.  Never copy a solver's gap
    field; recompute it with this function from a checked objective and a checked bound.

    The absolute value hides the direction, so two more fields carry it.  ``signed`` is
    objective - bound for 'min' and bound - objective for 'max', and ``bound_consistent`` says
    whether it is >= 0.  A bound on the wrong side of a checked objective is a contradiction, not a
    gap: one of the two numbers is wrong and the pair must not be reported as a gap.  (No tolerance
    is applied here; ``certificate_profile`` allows for rounding.)  An objective of exactly 0 gives
    rel = abs / 1e-10, deliberately huge: read ``abs`` in that case.

    Failure conditions.  NaN inputs and an unknown ``sense`` raise ``ValueError``.  An infinite input
    (no bound, or no solution) gives abs = rel = inf.
    """
    s = _objective_sense(sense)
    try:
        obj, bnd = float(objective), float(bound)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("objective and bound must be numbers") from None
    if math.isnan(obj) or math.isnan(bnd):
        raise ValueError("objective and bound must not be NaN")
    if obj == bnd:
        value = math.inf if math.isinf(obj) else 0.0
        return {"abs": value, "rel": value, "signed": value, "bound_consistent": True, "sense": s}
    diff = obj - bnd
    absolute = abs(diff)
    rel = absolute / max(abs(obj), _REL_GAP_FLOOR) if math.isfinite(absolute) and math.isfinite(obj) else math.inf
    signed = diff if s == "min" else -diff
    return {"abs": absolute, "rel": rel, "signed": signed, "bound_consistent": signed >= 0.0, "sense": s}


# ----------------------------------------------------------- comparing heuristics


def primal_gap(objective: float, best: float) -> float:
    """Berthold's primal gap of an incumbent value against the optimal (or best known) value, in [0, 1].

        gamma = 0                                   if objective = best = 0
        gamma = 1                                   if objective and best have opposite signs
        gamma = |best - objective| / max(|best|, |objective|)    otherwise

    Source: Berthold, "Measuring the impact of primal heuristics", Operations Research Letters 41(6),
    2013.  Independent of the optimisation sense.  Raises ``ValueError`` for non-finite input.
    """
    a, b = _finite_float(objective, "objective"), _finite_float(best, "best")
    if a == 0.0 and b == 0.0:
        return 0.0
    if (a < 0.0 < b) or (b < 0.0 < a):
        return 1.0
    return abs(b - a) / max(abs(a), abs(b))


def primal_integral(trace: Any, best: float, horizon: float, sense: str | None = None) -> dict:
    """Primal integral of an incumbent trace over [0, horizon]: smaller is better.

    Formula.  ``trace`` is a list of (time, objective) pairs, one per solution found.  p(t) = 1
    before the first incumbent and the ``primal_gap`` of the best solution found so far afterwards;

        P(T) = sum_i p(t_{i-1}) (t_i - t_{i-1}),      t_0 = 0,  t_last = T = horizon.

    It rewards finding good solutions early, where a final-gap comparison sees only the end
    (Berthold 2013, as for ``primal_gap``).  ``mean_gap`` = P / T is the same number on a 0..1 scale.

    Conventions.  ``best`` is the optimal or best known value and must be at least as good as every
    entry of the trace; pass ``sense`` ('min' or 'max') to have that checked.  Entries need not be
    sorted, entries after the horizon are ignored, and an entry that does not improve the gap is
    not an incumbent and changes nothing.  Times must be measured outside the candidate.

    Returns ``{primal_integral, mean_gap, final_gap, horizon, n_incumbents, time_to_first}``, where
    ``n_incumbents`` counts the entries that improved the gap and ``time_to_first`` is the time of
    the first solution inside the horizon (None if there is none).

    Failure conditions: raises ``ValueError`` for a non-positive horizon, negative times, non-finite
    values, or (with ``sense``) a trace value better than ``best``.
    """
    T = _finite_float(horizon, "horizon")
    if T <= 0.0:
        raise ValueError("horizon must be positive")
    best_f = _finite_float(best, "best")
    s = None if sense is None else _objective_sense(sense)
    events = []
    for entry in _sequence(trace, "trace"):
        entry = _sequence(entry, "trace entry")
        if len(entry) != 2:
            raise ValueError("trace entries must be (time, objective) pairs")
        t, value = _finite_float(entry[0], "trace time"), _finite_float(entry[1], "trace objective")
        if t < 0.0:
            raise ValueError("trace times must be non-negative")
        if (s == "min" and value < best_f) or (s == "max" and value > best_f):
            raise ValueError(f"trace value {value!r} is better than best = {best_f!r}; best must be the best known value")
        events.append((t, value))
    events.sort(key=lambda e: e[0])
    p, t_prev, pieces, n_improving, first = 1.0, 0.0, [], 0, None
    for t, value in events:
        if t > T:
            break
        if first is None:
            first = t
        pieces.append(p * (t - t_prev))
        t_prev = t
        g = primal_gap(value, best_f)
        if g < p:
            p, n_improving = g, n_improving + 1
    pieces.append(p * (T - t_prev))
    total = math.fsum(pieces)
    return {"primal_integral": total, "mean_gap": total / T, "final_gap": p, "horizon": T,
            "n_incumbents": n_improving, "time_to_first": first}


def performance_profile(times: Mapping[str, Sequence[Any]], taus: Sequence[float]) -> dict:
    """Dolan-More performance profiles of several solvers on a common problem set.

    Formula.  ``times[s][p]`` is a cost of solver s on problem p (time, nodes, ...; lower is better;
    None, NaN or infinity = failure).

        r[p][s] = t[p][s] / min_s t[p][s],        rho_s(tau) = |{p : r[p][s] <= tau}| / n_problems

    rho_s(1) is the share of problems on which s is (jointly) fastest; failures have r = infinity and
    never count.  Source: Dolan & More, Math. Programming 91 (2002) 201-213.

    Conventions.  A problem that no solver solves stays in the denominator and counts for nobody.
    When the best cost is 0, solvers with cost 0 get ratio 1 and all others infinity.  With more than
    two solvers a profile ranks only the best one: the curves of the others depend on who else is in
    the comparison.  Remove the best solver and recompute until two remain, or compare the two of
    interest directly (Gould & Scott, ACM TOMS 43(2), 2016; ``pairwise_advised`` flags the case).

    Returns ``{taus, profiles: {solver: [rho(tau) ...]}, ratios: {solver: [...]}, n_problems,
    n_solved: {solver: count}, pairwise_advised}``.

    Failure conditions: raises ``ValueError`` for no solvers, no problems, lists of unequal length,
    negative costs, or a tau that is not a finite number.
    """
    if not isinstance(times, Mapping) or not times:
        raise ValueError("times must map each solver to its list of costs")
    solvers = [str(s) for s in times]
    if len(set(solvers)) != len(solvers):
        raise ValueError("solver names must be distinct")
    cost: dict[str, list[float]] = {}
    for s, values in zip(solvers, times.values()):
        row = []
        for v in _sequence(values, f"times[{s!r}]"):
            failed = v is None or _inf_sign(v) > 0 or (isinstance(v, (float, np.floating)) and math.isnan(v))
            f = math.inf if failed else _finite_float(v, f"times[{s!r}]")
            if f < 0.0:
                raise ValueError("performance ratios need non-negative costs")
            row.append(f)
        cost[s] = row
    n_p = len(cost[solvers[0]])
    if n_p == 0 or any(len(cost[s]) != n_p for s in solvers):
        raise ValueError("every solver needs one cost per problem, on the same non-empty problem set")
    tau_list = [_finite_float(t, "tau") for t in _sequence(taus, "taus")]
    best = [min(cost[s][p] for s in solvers) for p in range(n_p)]

    def ratio(t: float, b: float) -> float:
        if math.isinf(t):
            return math.inf
        if b == 0.0:
            return 1.0 if t == 0.0 else math.inf
        return t / b

    ratios = {s: [ratio(cost[s][p], best[p]) for p in range(n_p)] for s in solvers}
    return {"taus": tau_list,
            "profiles": {s: [sum(1 for r in ratios[s] if r <= tau) / n_p for tau in tau_list] for s in solvers},
            "ratios": ratios, "n_problems": n_p,
            "n_solved": {s: sum(1 for t in cost[s] if math.isfinite(t)) for s in solvers},
            "pairwise_advised": len(solvers) > 2}


def shifted_geometric_mean(values: Any, shift: float) -> float:
    """Shifted geometric mean  exp(mean(log(v_i + shift))) - shift  of run times or node counts.

    The shift damps the influence of tiny values, which a plain geometric mean (shift = 0)
    exaggerates and an arithmetic mean ignores; it is standard MIP benchmarking practice (typical
    shifts: 1 or 10 seconds, 100 nodes).  The shift is in the units of the values, so always state
    it with the result.  Raises ``ValueError`` for an empty list, non-finite entries, or any
    v_i + shift <= 0.
    """
    a = _float_vector(values, "values")
    s = _finite_float(shift, "shift")
    if a.size == 0:
        raise ValueError("values is empty")
    shifted = a + s
    if np.any(shifted <= 0.0):
        raise ValueError("every value + shift must be positive")
    return math.exp(math.fsum(np.log(shifted).tolist()) / a.size) - s


def paired_instance_test(candidate: Any, parent: Any, seed: int = 12345, B: int = 20000) -> dict:
    """Paired comparison of a candidate with its parent across instances (higher score = better).

    Formulas.  d_i = candidate_i - parent_i on the same instance, seed and budget;

        mean_diff = mean(d),   sd = sample sd (n - 1),   se = sd / sqrt(n),   z = mean_diff / se

    ``t_p`` is the one-sided paired-t p-value P(t_{n-1} >= z).  ``wilcoxon_p`` is the one-sided
    Wilcoxon signed-rank p-value and ``sign_flip_p`` the one-sided sign-flip permutation p-value of
    the mean (exact enumeration for n <= 16, otherwise ``B`` random flips drawn from ``seed``).  Both
    come from ``stats_core``; the ``*_method`` fields say which form was used.  wins / losses / ties
    count d > 0, d < 0, d = 0.  All tests are one-sided for "the candidate is better".  In the
    sign-flip test an assignment counts when its mean is at least the observed one up to about 1e-13
    of the largest |d|, so that sums which are equal in decimal arithmetic count as ties.

    Ties and zeros, which are the normal case when both arms reach the optimum.  Zero differences
    are dropped from the signed-rank test and equal |d| share mid-ranks; for up to 25 non-zero pairs
    the p-value is the exact conditional one, enumerated over the sign assignments of those
    mid-ranks, and beyond that the normal approximation with tie and continuity corrections.  This
    is not the textbook no-ties table: on d = (1, 1, 2, -1, 0) the conditional p is 0.25, where
    ``scipy.stats.wilcoxon(method="exact")`` reports 0.1875.  With k non-zero differences no exact
    test can report less than 2^-k (``wilcoxon_min_p``): p <= 0.05 needs at least 5 of them, p <= 0.01
    at least 7.

    Why three tests.  z is the release gate's statistic; the Wilcoxon and sign-flip tests do not
    assume normal differences and expose a mean that rests on a few instances.  z is a number of
    standard errors, not a normal quantile: 1.645 standard errors is p = 0.05 only for large n (the
    t quantile is 1.833 at n = 10), so for small n read it through ``t_p``.  Source: Demsar, JMLR 7
    (2006) for Wilcoxon signed-rank across instance sets.

    Conventions.  Costs must be negated before the call.  Every instance needs a score for both
    arms: an infeasible or timed-out run has to be given a penalty score by the caller, because
    dropping the candidate's failures biases every statistic here.  The p-values are valid only on
    instances that were not used to choose the candidate (see ``selection_inflation``).

    Failure conditions.  Raises ``ValueError`` for empty, unequal-length or non-finite input.  With
    one instance se = inf, z = 0 and t_p = 1.  With identical non-zero differences se = 0 and
    z = +/-inf.
    """
    c, p = sc.as_array(_sequence(candidate, "candidate")), sc.as_array(_sequence(parent, "parent"))
    seed, B = _as_int(seed, "seed"), _as_int(B, "B")
    if B < 1:
        raise ValueError("B must be at least 1")
    if c.shape != p.shape:
        raise ValueError("candidate and parent must be scored on the same instances")
    d = c - p
    n = int(d.size)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else None
    se = sd / math.sqrt(n) if sd is not None else math.inf
    if se == 0.0:
        z = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    else:
        z = mean / se if math.isfinite(se) else 0.0
    wil = sc.wilcoxon_signed_rank(d)
    # The sign-flip p-value does not depend on the scale of d, but the core routine compares means with an
    # absolute tolerance of 1e-15, which loses the observed assignment itself once |d| is large (p = 0 for four
    # positive differences near 1e3).  A power of two that brings max |d| below 1/64 is exact and makes that
    # tolerance a relative one of about 1e-13: every true tie is counted, so the p-value can only grow.
    top = float(np.max(np.abs(d)))
    flip = sc.sign_flip_test(np.ldexp(d, -math.frexp(top)[1] - 6) if top > 0.0 else d, B=B, seed=seed)
    wins, losses = int(np.count_nonzero(d > 0.0)), int(np.count_nonzero(d < 0.0))
    return {"n": n, "mean_diff": mean, "sd": sd, "se": se, "z": z, "t_p": float(sc.t_sf(z, n - 1)) if n > 1 else 1.0,
            "wilcoxon_p": float(wil["p_one_sided"]), "wilcoxon_w_plus": float(wil["w_plus"]), "wilcoxon_n": int(wil["n"]),
            "wilcoxon_min_p": 0.5 ** int(wil["n"]), "wilcoxon_method": wil["method"],
            "sign_flip_p": float(flip["p_one_sided"]), "sign_flip_method": flip["method"],
            "wins": wins, "losses": losses, "ties": n - wins - losses,
            "candidate_mean": float(c.mean()), "parent_mean": float(p.mean())}


def mak_morton_wood_interval(gaps: Any, alpha: float = 0.05, neg_tol: float = 0.0) -> dict:
    """One-sided confidence interval for the optimality gap of a stochastic program's candidate solution.

    Procedure (multiple replications).  Draw k independent batches of m scenarios.  On batch j,

        G_j = (1/m) sum_s f(x_hat, xi_s)  -  min_x (1/m) sum_s f(x, xi_s)        (same scenarios in both terms)

    and with G_bar = mean(G_j), s = sample sd (k - 1),

        gap(x_hat) lies in [0, G_bar + t_{k-1, 1-alpha} s / sqrt(k)]   with confidence about 1 - alpha.

    ``gaps`` is the list of the k values G_j; this function does not see the scenarios.  The interval
    is conservative, because E[min_x batch mean] <= true optimum makes G_bar biased upwards (in the
    research brief's newsvendor check a nominal 95% bound covered 99.6% of the time, 99.3% in its
    fact-check).  Source: Mak, Morton & Wood, Operations Research Letters 24 (1999) 47-56, in the
    form restated by Love & Bayraksan (Winter Simulation Conference 2011), eq. 5.

    Premises, which the caller must secure.  Batches independent of each other and of the sample
    that produced x_hat; each batch problem solved to proven optimality or replaced by a lower bound
    on its optimum.  Then every G_j >= 0.  A negative G_j shows that x_hat beat the batch "optimum",
    so the batch was not solved: ``n_negative`` counts values below ``-neg_tol`` and ``valid`` is
    False when there are any.  The t quantile assumes G_bar is roughly normal; use k >= 20 or so.

    Returns ``{k, point, sd, se, t_quantile, upper, interval, alpha, confidence, n_negative, min_gap,
    valid}`` with ``interval = [0, max(0, upper)]``.

    Failure conditions: raises ``ValueError`` for fewer than two batches, non-finite values, alpha
    outside (0, 1) or a negative ``neg_tol``.
    """
    g = sc.as_array(_sequence(gaps, "gaps"))
    k = int(g.size)
    if k < 2:
        raise ValueError("at least two batch gap estimates are needed")
    a = _finite_float(alpha, "alpha")
    if not 0.0 < a < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    tol = _finite_float(neg_tol, "neg_tol")
    if tol < 0.0:
        raise ValueError("neg_tol must be non-negative")
    point, sd = float(g.mean()), float(g.std(ddof=1))
    se = sd / math.sqrt(k)
    tq = float(stdtrit(k - 1, 1.0 - a))
    upper = point + tq * se
    n_negative = int(np.count_nonzero(g < -tol))
    return {"k": k, "point": point, "sd": sd, "se": se, "t_quantile": tq, "upper": upper, "interval": [0.0, max(0.0, upper)],
            "alpha": a, "confidence": 1.0 - a, "n_negative": n_negative, "min_gap": float(g.min()), "valid": n_negative == 0}


def selection_inflation(k: float) -> float:
    """Expected optimism, in standard errors, of the best of ``k`` candidates judged on the data that chose it.

    Formula.  E[max of k iid N(0, 1)] = integral of x k phi(x) Phi(x)^(k-1) dx  (0 for k = 1;
    0.564 for 2, 1.539 for 10, 1.868 for 20, 2.508 for 100).  If k candidates of equal true quality
    are scored with independent noise of one standard error each, the winner's score overstates its
    true quality by this many standard errors on average: the optimizer's curse.  Source: Smith &
    Winkler, Management Science 52(3), 2006, whose Figure 2 tabulates k up to 10; larger k is the
    same integral, computed by ``stats_core.expected_max_normal``.

    Use.  Subtract ``selection_inflation(k) * se`` from a best-of-k score before reading it, or
    better, re-score the winner on instances that played no part in choosing it.  The figure is
    for independent noise; candidates scored on the same instances are positively correlated and
    are inflated less (by the factor sqrt(1 - rho) for a common correlation rho), so this is a
    conservative haircut.

    Failure conditions: raises ``ValueError`` unless 1 <= k <= 1e9 (k need not be an integer).  The upper
    limit is where the quadrature in ``stats_core`` stops being accurate to 1e-8; beyond about 1e14
    it returns nonsense, so larger k is refused instead of answered.
    """
    kf = _finite_float(k, "k")
    if not 1.0 <= kf <= 1e9:
        raise ValueError("k must lie between 1 and 1e9")
    if kf == 1.0:
        return 0.0
    return float(sc.expected_max_normal(int(kf) if kf.is_integer() else kf))


# ------------------------------------------------------------- the certificate


def _score(value: Any) -> float | None:
    """A finite float, or None for anything else (missing, NaN, infinite, not a number)."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def certificate_profile(primal_score: Any, bound_score: Any = None, sense: str = "min", baseline_score: Any = None, *,
                        bound_level: str = "independent", tol: float = 1e-9) -> dict:
    """The optimization block of the final certificate: objective, bound, certified gap, evidence level.

    Score convention.  Scores are the kit's, higher is better, and the two kinds of score mirror
    each other: ``-bound_score`` is an upper limit on any achievable primal score.

        sense 'min':  primal_score = -cost,   bound_score = a lower bound on the cost
        sense 'max':  primal_score = value,   bound_score = -(an upper bound on the value)

    so the best of several bound scores is their maximum in both cases, and a consistent pair has
    primal_score + bound_score <= 0 with equality at proven optimality.  ``baseline_score`` is a
    primal score of the baseline.

    Output.  ``objective``, ``bound`` and ``baseline_objective`` in the problem's own units;
    ``gap`` = {abs, rel} from ``gap()`` (None when there is no usable bound); ``consistent`` (None
    without a bound); ``evidence_level`` L0..L4 with ``evidence_rank`` and a sentence in ``evidence``;
    ``status``; ``improvement`` over the baseline = {abs, rel, gap_closed}, where abs is in score
    units (positive = better), rel divides by max(|baseline|, 1e-10) and gap_closed is the share of
    the baseline's gap to the bound that the champion closed; ``unproven``, the list of what this
    evidence does not establish; and ``notes`` about ignored input.

    Evidence level.  No usable primal score: L0.  A primal score alone: L1 (it is taken to be the
    frozen evaluator's own recomputation).  With a bound: ``bound_level`` decides, 'independent' ->
    L3 (default: the bound score came from the evaluator re-deriving a certificate), 'solver_attested'
    or 'replicated' -> L2, 'exact' -> L4; an unknown value is treated as the weakest.  A bound that
    lies on the wrong side of the champion's or the baseline's objective by more than
    tol * max(1, |objective|, |bound|) contradicts a checked solution, so one of the two checks is
    wrong: the level drops to L0, no gap is reported and ``status`` is 'inconsistent'.

    This function combines numbers that were checked elsewhere; it re-derives nothing itself.  It
    never raises: missing, non-numeric or non-finite input is treated as absent and listed in ``notes``.
    """
    notes: list[str] = []

    def read(value: Any, name: str) -> float | None:
        out = _score(value)
        if out is None and value is not None:
            notes.append(f"{name} is not a finite number and was ignored")
        return out

    primal, bound, base = read(primal_score, "primal_score"), read(bound_score, "bound_score"), read(baseline_score, "baseline_score")
    try:
        s: str | None = _objective_sense(sense)
    except ValueError:
        s = None
        notes.append(f"unknown sense {sense!r}: objective and bound are not converted to problem units")
    tol_f = _score(tol)
    if tol_f is None or tol_f < 0.0:
        tol_f = 1e-9
    level_key = str(bound_level).strip().lower()
    if bound is not None and level_key not in _BOUND_LEVELS:
        notes.append(f"unknown bound_level {bound_level!r}: treated as 'solver_attested'")
        level_key = "solver_attested"

    def natural(score: float | None, is_bound: bool = False) -> float | None:
        """A score in the problem's own units: costs and upper bounds are the negated scores."""
        if score is None or s is None:
            return None
        negate = (s == "min") != is_bound
        return (-score if negate else score) + 0.0

    gap_out: dict[str, float | None] = {"abs": None, "rel": None}
    consistent: bool | None = None
    if primal is not None and bound is not None:
        cost = -primal
        best_cost = cost if base is None else min(cost, -base)
        consistent = bound - best_cost <= tol_f * max(1.0, abs(best_cost), abs(bound))
        if consistent:
            g = gap(cost, bound, "min")
            gap_out = {"abs": g["abs"], "rel": g["rel"]}

    unproven: list[str] = []
    if primal is None:
        level, status = "L0", "no_checked_solution"
        unproven.append("everything: no independently checked solution was supplied, and a claimed objective is a self-report")
    elif bound is None:
        level, status = "L1", "no_bound"
        unproven.append("optimality: no bound was checked, so the distance to the optimum is unknown (no certified bound)")
    elif not consistent:
        level, status = "L0", "inconsistent"
        unproven.append("everything: the checked bound contradicts a checked objective, so at least one of the evaluator's "
                        "checks is wrong; if the bound check is the faulty one, the solution alone would stand at L1")
    else:
        level, status = _BOUND_LEVELS[level_key], "gap_certified"
        if level == "L2":
            unproven.append("the bound itself: it is a solver's statement, valid up to that solver's tolerances and for its "
                            "internal model, and was not re-derived by an independent checker")
        if level == "L3":
            unproven.append("the bound beyond the evaluator's bound checker: this profile combines scores and does not "
                            "re-derive the certificate")
        if level == "L4":
            unproven.append("the proof checker and the translation of the problem into its input are trusted")
        if gap_out["abs"] is not None and gap_out["abs"] > tol_f * max(1.0, abs(primal), abs(bound)):
            unproven.append(f"optimality within the remaining gap: a better solution may exist, by at most "
                            f"{gap_out['abs']:.6g} ({gap_out['rel']:.4%} of the objective)")
    if primal is not None:
        unproven.append("that the frozen evaluator's model is the problem you care about: a certificate holds for the model "
                        "that was checked, and a wrong formulation is not detected by any bound")

    improvement: dict[str, float | None] = {"abs": None, "rel": None, "gap_closed": None}
    if primal is not None and base is not None:
        delta = primal - base
        improvement["abs"] = delta
        improvement["rel"] = delta / max(abs(base), _REL_GAP_FLOOR)
        if consistent:
            base_gap = -base - bound
            if math.isfinite(delta) and math.isfinite(base_gap) and base_gap > tol_f * max(1.0, abs(base), abs(bound)):
                improvement["gap_closed"] = delta / base_gap
    return {"sense": s if s is not None else str(sense), "objective": natural(primal), "bound": natural(bound, True),
            "baseline_objective": natural(base), "primal_score": primal, "bound_score": bound, "baseline_score": base,
            "gap": gap_out, "consistent": consistent, "evidence_level": level, "evidence_rank": int(level[1]),
            "evidence": _CONTRADICTION if status == "inconsistent" else EVIDENCE_LEVELS[level],
            "bound_level": level_key if bound is not None else None, "status": status,
            "improvement": improvement, "unproven": unproven, "notes": notes}
