"""How different the seats' lines are: measured from the ledger, not assumed from the charters.

A round keeps the best of several lines.  That only helps when the lines differ: the best of N
variants of one idea is that idea.  Whether they differed is not something a charter's title can
tell you.  In the recorded smoke run of the trading example the director wrote the same unconfirmed
feature into all four briefs, as a base or a reference, and every seat's first draft was built on
it; the feature was an artefact of the development period.  This module measures how alike the
candidates turned out, so that a round like that one is seen for what it is.

What is compared.  For every exploring seat, the candidate it put forward, in two views of a round:

    first drafts    the blind first stage (``r<N>e1``)
    end of round    everything the seat did in the round

"Put forward" means the candidate the seat last brought to the selection split in that scope; a
seat that brought none is represented by its best valid candidate on the dev split.  Only the
candidate's identity is taken from the selection split.  Every number comes from its per-unit
scores on the DEV split, which is open to every seat, so nothing here says anything about
held-out data.

How.  The incumbent's per-unit scores are regressed out of each candidate's (an intercept and one
slope), and the residuals are correlated between seats: a partial correlation given the
incumbent.  Regressing out, and not subtracting, matters.  When the incumbent is weak every
repair of it gains on the same units, and plain differences against the incumbent make unrelated
candidates look alike; when the incumbent is strong the slope is near one and the two agree.
Two candidates whose residuals correlate at 0.8 or more move together unit by unit and are
counted as one line.  Seats joined by such pairs form a line (single linkage); because a chain of
pairs can join seats that are not alike, every line also carries its least alike pair.

What it is not.  It describes behaviour on open data; it does not say which line is right, and
two candidates can be alike here and differ on fresh data.  0.8 is a convention, not a test.  It
needs per-unit scores: an evaluator that returns one headline number cannot be measured.  And it
is a host command, because during a blind stage it would tell a seat about its peers.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .blackboard import blind_round, is_exploring_seat
from .ledger import Ledger
from .paths import RunPaths
from .util import SwarmError, dumps, read_json, write_text_atomic

SAME_LINE = 0.8    # residuals that correlate this much are counted as one line
LOOSE = 0.5        # a line whose least alike pair is below this is a chain, not one idea
MIN_UNITS = 20     # fewer shared units than this and a correlation is not reported
_STAGE_RE = re.compile(r"^r([0-9]{1,9})e0*([0-9]{1,3})$", re.IGNORECASE)
_TINY = 1e-12      # variance below this is "does not vary"
_FOLLOWS = 1e-9    # share of a candidate's variance left after the incumbent is regressed out: below this it follows it


def _stage_of(e: dict) -> tuple[int | None, int | None]:
    """(round, stage number) from a stage id ``r<N>e<k>``; (None, None) for any other label."""
    stage = e.get("stage")
    m = _STAGE_RE.match(stage.strip()) if isinstance(stage, str) else None
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def _round_of(e: dict) -> int | None:
    """The round an evaluation belongs to: its stage id says so when it has one, else the record's own field."""
    r, _ = _stage_of(e)
    if r is not None:
        return r
    try:
        return int(e.get("round"))
    except (TypeError, ValueError):
        return None


def _num(eval_id: Any) -> int:
    return int(re.sub(r"\D", "", str(eval_id)) or 0)


def group_of(seat: str) -> str:
    return str(seat).split(".")[0]


def incumbent_during(ledger: Ledger, round_no: int) -> tuple[str | None, bool]:
    """(candidate id, is it the baseline) of the incumbent that round ``round_no`` was explored against."""
    champ = ledger.champion() or {}
    base = champ.get("baseline_cand_id")
    current = base
    for h in champ.get("history") or []:
        try:
            since = int(h.get("since_round") or 0)
        except (TypeError, ValueError):
            since = 0
        if h.get("cand_id") and since < int(round_no):  # a release decided in round r is the incumbent from round r + 1
            current = h["cand_id"]
    if current is None:
        current = champ.get("cand_id")
    return current, (current == base)


def _series_map(ledger: Ledger, eval_id: str) -> dict[str, float] | None:
    s = ledger.series(eval_id)
    scores = (s or {}).get("unit_scores")
    if not scores:
        return None
    ids = s.get("unit_ids") or list(range(len(scores)))
    try:
        out = {str(i): float(v) for i, v in zip(ids, scores)}
    except (TypeError, ValueError):
        return None
    return out if all(np.isfinite(v) for v in out.values()) else None


def residual(cand: dict[str, float], ref: dict[str, float] | None) -> tuple[str, list[str], np.ndarray]:
    """What is left of a candidate's per-unit scores once the incumbent's are regressed out.

    Returns (state, unit ids, residuals).  ``state`` is "ok", or why there is nothing to compare:
    "few units" (fewer than MIN_UNITS shared with the incumbent), "constant" (its scores do not vary),
    "follows" (identical to the incumbent, or a rescaled copy of it).  Without a reference the
    candidate's own centred scores are returned.
    """
    keys = [k for k in cand if (ref is None or k in ref)]
    if len(keys) < MIN_UNITS:
        return "few units", keys, np.zeros(0)
    c = np.array([cand[k] for k in keys], dtype=float)
    var_c = float(np.var(c))
    if var_c <= _TINY:
        # a candidate whose scores do not vary: the same as the incumbent if that does not vary either at this level
        if ref is not None and float(np.max(np.abs(c - np.array([ref[k] for k in keys], dtype=float)))) <= 1e-9:
            return "follows", keys, np.zeros(0)
        return "constant", keys, np.zeros(0)
    cc = c - c.mean()
    if ref is None:
        return "ok", keys, cc
    b = np.array([ref[k] for k in keys], dtype=float)
    bc = b - b.mean()
    var_b = float(np.var(b))
    slope = float(np.dot(cc, bc) / np.dot(bc, bc)) if var_b > _TINY else 0.0
    r = cc - slope * bc
    if float(np.var(r)) <= _FOLLOWS * var_c:
        return "follows", keys, np.zeros(0)
    return "ok", keys, r


def correlation(a_ids: list[str], a: np.ndarray, b_ids: list[str], b: np.ndarray) -> tuple[float | None, int]:
    """Pearson correlation of two per-unit series over the units both have, and how many units that was."""
    if a_ids == b_ids:
        x, y = a, b
    else:
        pos = {u: i for i, u in enumerate(b_ids)}
        keep = [(i, pos[u]) for i, u in enumerate(a_ids) if u in pos]
        if not keep:
            return None, 0
        x = a[[i for i, _ in keep]]
        y = b[[j for _, j in keep]]
    n = int(len(x))
    if n < MIN_UNITS or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None, n
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None, n
    c = float(np.corrcoef(x, y)[0, 1])
    return (c if c == c else None), n


def lines_of(seats: list[str], pairs: list[tuple[str, str, float | None]], threshold: float = SAME_LINE) -> list[list[str]]:
    """Seats joined by pairs that are at least ``threshold`` alike (single linkage), largest line first."""
    parent = {s: s for s in seats}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in pairs:
        if c is not None and c >= threshold and a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    out: dict[str, list[str]] = {}
    for s in seats:
        out.setdefault(find(s), []).append(s)
    return sorted((sorted(v) for v in out.values()), key=lambda v: (-len(v), v))


_WHY = {
    "no series": "no per-unit scores on the dev split",
    "few units": f"fewer than {MIN_UNITS} units shared with the incumbent",
    "constant": "its per-unit scores do not vary",
    "no pair": f"fewer than {MIN_UNITS} units shared with any other seat's candidate",
}


def _view(scope: str, chosen: dict[str, dict], threshold: float, all_pairs: bool) -> dict:
    """Compare the candidate each seat put forward with every other seat's.

    ``chosen[seat]`` holds: eval (the dev evaluation that carries the series), by ("finalist" or "best on dev"),
    state, ids, resid, n (evaluations of the seat in scope).
    """
    rows, follows, apart = [], [], []
    usable = {}
    for seat in sorted(chosen):
        c = chosen[seat]
        e = c.get("eval")
        if c["state"] == "follows":
            follows.append(seat)
            continue
        if c["state"] != "ok":
            apart.append({"seat": seat, "why": _WHY.get(c["state"], c["state"])})
            continue
        usable[seat] = (c["ids"], c["resid"])
        rows.append({"seat": seat, "group": group_of(seat), "stage": e.get("stage"), "eval_id": e["id"], "cand_id": e.get("cand_id"),
                     "score": e.get("public_score"), "put_forward_as": c["by"], "evals_in_scope": c.get("n", 0)})
    names = [r["seat"] for r in rows]
    pairs: list[tuple[str, str, float | None]] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            c, _n = correlation(usable[a][0], usable[a][1], usable[b][0], usable[b][1])
            pairs.append((a, b, c))
    known = [(a, b, c) for a, b, c in pairs if c is not None]
    paired = {s for a, b, _ in known for s in (a, b)}
    if len(names) > 1:
        # a seat that could be compared with nobody is not counted as a line of its own
        apart.extend({"seat": s, "why": _WHY["no pair"]} for s in names if s not in paired)
        rows = [r for r in rows if r["seat"] in paired]
    seats = [r["seat"] for r in rows]
    values = [c for _, _, c in known]
    within = [c for a, b, c in known if group_of(a) == group_of(b)]
    between = [c for a, b, c in known if group_of(a) != group_of(b)]
    lines = lines_of(seats, known, threshold)
    line_of = {s: i for i, line in enumerate(lines) for s in line}

    # Six decimals are kept so that a value printed to two is rounded once, not twice.
    def mean(v: list[float]) -> float | None:
        return round(float(np.mean(v)), 6) if v else None

    as_pair = lambda t: {"a": t[0], "b": t[1], "alike": None if t[2] is None else round(t[2], 6)}  # noqa: E731
    ranked = sorted(known, key=lambda t: t[2], reverse=True)
    across = [c for a, b, c in known if line_of[a] != line_of[b]]
    detail = []
    for line in lines:
        inside = [c for a, b, c in known if a in line and b in line]
        detail.append({"seats": line, "least_alike_inside": (round(min(inside), 6) if inside else None)})
    one_idea = bool(values) and len(lines) == 1 and min(values) >= LOOSE
    out: dict[str, Any] = {
        "scope": scope, "seats": rows, "follows_incumbent": sorted(follows), "not_comparable": apart,
        "seats_compared": len(seats), "pairs_compared": len(known),
        "alike": ({"mean": mean(values), "min": round(min(values), 6), "max": round(max(values), 6)} if values else None),
        "within_groups_mean": mean(within), "between_groups_mean": mean(between),
        "lines": lines, "lines_detail": detail, "distinct_lines": len(lines),
        "closest_lines_alike": (round(max(across), 6) if across else None),
        "one_idea": one_idea,
        "most_alike": [as_pair(t) for t in ranked[:5]],
        "least_alike": [as_pair(t) for t in ranked[::-1][:5]],
    }
    if all_pairs:
        out["pairs"] = [as_pair(t) for t in pairs]
    out["reading"] = _reading(out, threshold)
    return out


def _line_text(d: dict) -> str:
    text = " ".join(d["seats"])
    least = d.get("least_alike_inside")
    if least is not None and len(d["seats"]) > 2 and least < SAME_LINE:
        text += f" (its least alike pair {least:.2f})"
    return text


def _others(v: dict) -> str:
    parts = []
    if v["follows_incumbent"]:
        parts.append(f"{', '.join(v['follows_incumbent'])} put forward nothing that differs from the incumbent")
    for x in v["not_comparable"]:
        parts.append(f"{x['seat']} could not be compared ({x['why']})")
    return (" " + "; ".join(parts) + ".") if parts else ""


def _reading(v: dict, threshold: float) -> str:
    n = v["seats_compared"]
    if n < 2 or not v["alike"]:
        return "Fewer than two seats put forward a candidate that can be compared, so there is nothing to measure." + _others(v)
    a = v["alike"]
    k = v["distinct_lines"]
    text = (f"{n} seats; with what each shares with the incumbent taken out, their candidates are {a['min']:.2f} to "
            f"{a['max']:.2f} alike unit by unit (mean {a['mean']:.2f}). Counting pairs at {threshold:g} or more as one line, "
            f"that is {k} distinct line{'s' if k != 1 else ''}: {'; '.join(_line_text(d) for d in v['lines_detail'])}.")
    if k == 1 and v["one_idea"]:
        text += " The seats are on one line: choosing the best of them is choosing among variants of one thing."
    elif k == 1:
        text += (f" They are joined as a chain, each seat close to a neighbour, but its least alike seats are only "
                 f"{a['min']:.2f} alike: this is not one idea.")
    elif v.get("closest_lines_alike") is not None:
        text += f" The closest two lines are {v['closest_lines_alike']:.2f} alike."
    return text + _others(v)


def measure(paths: RunPaths, round_no: int | None = None, threshold: float = SAME_LINE, all_pairs: bool = False) -> dict:
    """How alike the seats' candidates were in one round, on the dev split.  Reads the ledger; evaluates and writes nothing."""
    contract = paths.load_contract()
    regime = contract.get("regime")
    if regime == "judgment":
        raise SwarmError("this run has no evaluator, so there are no candidates to compare")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise SwarmError("--threshold must be a number between 0 and 1")
    if not (0.0 < threshold <= 1.0):
        raise SwarmError("--threshold must be greater than 0 and at most 1", got=threshold)
    dev = contract["splits"].get("dev")
    sel = contract["splits"].get("selection")
    if sel == dev:
        sel = None
    ledger = Ledger(paths)
    explored = [e for e in ledger.evals()
                if e.get("purpose") == "explore" and e.get("valid") and is_exploring_seat(e.get("seat")) and _round_of(e) is not None]
    on_dev = [e for e in explored if e.get("split") == dev and isinstance(e.get("public_score"), (int, float))]
    # From the selection split only the fact is used that a seat brought a candidate there; its scores are never read.
    on_sel = [e for e in explored if sel is not None and e.get("split") == sel]
    if round_no is None:
        # the latest round that is over (it has a snapshot); an open round is measured only when it is named
        closed = [int(p.stem.split("-")[1]) for p in paths.state.glob("round-*.json") if p.stem.split("-")[1].isdigit()]
        with_work = {_round_of(e) for e in on_dev}
        done = sorted(r for r in closed if r in with_work)
        if not done:
            raise SwarmError("no closed round has exploring evaluations on the dev split; name the round to measure with --round")
        round_no = done[-1]
    try:
        round_no = int(round_no)
    except (TypeError, ValueError):
        raise SwarmError("--round must be a whole number")
    if round_no < 1:
        raise SwarmError("--round must be 1 or more", got=round_no)
    mine = [e for e in on_dev if _round_of(e) == round_no]
    sel_mine = [e for e in on_sel if _round_of(e) == round_no]

    incumbent, is_baseline = incumbent_during(ledger, round_no)
    ref, ref_score = None, None
    if incumbent:
        for e in ledger.find(incumbent, dev):
            ref = _series_map(ledger, e["id"])
            if ref is not None:
                ref_score = e.get("public_score") if isinstance(e.get("public_score"), (int, float)) else None
                break

    # the dev evaluation that carries a candidate's per-unit scores (a cache hit may carry none of its own)
    carriers: dict[str, dict | None] = {}

    def carrier(cand_id: str, prefer: dict | None = None) -> dict | None:
        if prefer is not None and _series_map(ledger, prefer["id"]) is not None:
            return prefer
        if cand_id not in carriers:
            carriers[cand_id] = next((e for e in on_dev if e.get("cand_id") == cand_id and _series_map(ledger, e["id"]) is not None), None)
        return carriers[cand_id]

    states: dict[str, tuple] = {}

    def state_of(e: dict) -> tuple:
        cid = e.get("cand_id")
        if cid not in states:
            if cid == incumbent:
                states[cid] = ("follows", [], np.zeros(0))
            else:
                ser = _series_map(ledger, e["id"])
                states[cid] = ("no series", [], np.zeros(0)) if ser is None else residual(ser, ref)
        return states[cid]

    def choose(dev_rows: list[dict], sel_rows: list[dict]) -> dict | None:
        """The candidate a seat put forward in a scope: its latest finalist that can be compared, else its best on dev."""
        if not dev_rows and not sel_rows:
            return None
        n = len(dev_rows)
        judged: list[tuple[dict, tuple]] = []   # every candidate looked at, with its state, for the fallback reason
        for s in sorted(sel_rows, key=lambda e: _num(e["id"]), reverse=True):   # the latest finalist first
            own = next((e for e in sorted(dev_rows, key=lambda e: _num(e["id"]), reverse=True) if e.get("cand_id") == s.get("cand_id")), None)
            c = carrier(s.get("cand_id"), own)
            if c is None:
                continue
            st = state_of(c)
            # A seat sometimes brings a deliberate control to the selection split (a null feature, the incumbent
            # rebuilt).  A finalist that scores below the incumbent on dev is not what the seat stands on.
            control = ref_score is not None and isinstance(c.get("public_score"), (int, float)) and c["public_score"] < ref_score
            if st[0] == "ok" and not control:
                return {"eval": c, "by": "finalist", "state": "ok", "ids": st[1], "resid": st[2], "n": n}
            judged.append((c, st))
        for e in dev_rows:
            c = carrier(e.get("cand_id"), e) or e
            judged.append((e, state_of(c)))
        ok = [(e, s) for e, s in judged if s[0] == "ok"]
        if ok:
            healthy = [(e, s) for e, s in ok if (e.get("health") or {}).get("ok", True)]
            e, s = max(healthy or ok, key=lambda t: (float(t[0]["public_score"]), -_num(t[0]["id"])))
            c = carrier(e.get("cand_id"), e) or e
            return {"eval": c, "by": "best on dev", "state": "ok", "ids": s[1], "resid": s[2], "n": n}
        if not judged:
            return None
        # nothing comparable: give the most telling reason (a copy of the incumbent, else whatever stopped the comparison)
        order = ["follows", "few units", "constant", "no series"]
        e, s = min(judged, key=lambda t: order.index(t[1][0]) if t[1][0] in order else len(order))
        return {"eval": e, "by": "best on dev", "state": s[0], "ids": [], "resid": np.zeros(0), "n": n}

    seats = sorted({e["seat"] for e in mine} | {e["seat"] for e in sel_mine})

    def view(scope: str, keep) -> dict | None:
        chosen = {}
        for seat in seats:
            c = choose([e for e in mine if e["seat"] == seat and keep(e)], [e for e in sel_mine if e["seat"] == seat and keep(e)])
            if c is not None:
                chosen[seat] = c
        return _view(scope, chosen, threshold, all_pairs) if chosen else None

    first = view(f"first drafts: the blind stage r{round_no}e1", lambda e: blind_round(e.get("stage")) == round_no)
    end = view(f"end of round: everything each seat did in round {round_no}", lambda e: True)
    one_stage = bool(mine) and all(blind_round(e.get("stage")) == round_no for e in mine + sel_mine)

    def measured(v: dict | None) -> bool:
        return bool(v) and v["seats_compared"] >= 2 and bool(v["alike"])

    out: dict[str, Any] = {
        "round": round_no, "split": dev, "regime": regime, "same_line_at": threshold,
        "incumbent": incumbent, "incumbent_is_baseline": bool(is_baseline),
        "measured_against": ("the incumbent's per-unit scores on the dev split, regressed out of each candidate's" if ref is not None else
                             "nothing: the incumbent has no per-unit scores on the dev split, so the candidates' own scores are compared"),
        "first_drafts": first,
        "end_of_round": None if one_stage else end,
        "note": ("the round had one stage, so the first drafts are also where it ended" if one_stage and first else None),
        "available": measured(first) or measured(end),
    }
    if not out["available"]:
        views = [v for v in (first, end) if v]
        reasons = {x["why"] for v in views for x in v["not_comparable"]}
        if not mine:
            out["why"] = f"no exploring seat scored a candidate on the dev split in round {round_no}"
        elif reasons == {_WHY["no series"]}:
            out["why"] = "the evaluator returns no per-unit scores on the dev split, so the candidates' behaviour cannot be compared"
        else:
            last = views[-1] if views else None
            out["why"] = ("fewer than two seats put forward a candidate that can be compared." + (_others(last) if last else "")).strip()
    out["summary"] = summary_line(out)
    out["brief"] = brief(out)
    return out


def _short(v: dict | None, label: str) -> str:
    if not v:
        return ""
    if v["seats_compared"] < 2 or not v["alike"]:
        return f"{label}: fewer than two comparable seats"
    a = v["alike"]
    k = v["distinct_lines"]
    text = (f"{label}: {v['seats_compared']} seats, {a['min']:.2f} to {a['max']:.2f} alike (mean {a['mean']:.2f}), "
            f"{k} distinct line{'s' if k != 1 else ''} [{'; '.join(_line_text(d) for d in v['lines_detail'])}]")
    if k > 1 and v.get("closest_lines_alike") is not None:
        text += f", the closest two lines {v['closest_lines_alike']:.2f} alike"
    if k == 1 and not v["one_idea"]:
        text += ", a chain and not one idea"
    return text


def summary_line(out: dict) -> str:
    """One line a person, a log or the next round's director can read."""
    r = out.get("round")
    if not out.get("available", True):
        return f"round {r}: not measured ({out.get('why')})"
    parts = [p for p in (_short(out.get("first_drafts"), "first drafts"), _short(out.get("end_of_round"), "end of round")) if p]
    text = (f"round {r} (alike = how closely two seats' candidates move together unit by unit on the dev split once what each "
            f"shares with the incumbent is taken out; {out.get('same_line_at'):g} or more counts as one line). " + ". ".join(parts) + ".")
    if out.get("note"):
        text += f" ({out['note']})"
    return text


def brief(out: dict) -> dict:
    """The few fields an orchestrator copies: flat, no nulls.  When ``measured`` is false every count is 0 and alike is -2."""
    def part(v: dict | None) -> tuple[int, int, float, bool]:
        if not out.get("available") or not v or not v.get("alike") or v["seats_compared"] < 2:
            return 0, 0, -2.0, False
        return int(v["seats_compared"]), int(v["distinct_lines"]), float(v["alike"]["mean"]), bool(v["one_idea"])

    f = part(out.get("first_drafts"))
    e = part(out.get("end_of_round") or out.get("first_drafts"))
    return {"summary": out.get("summary", ""), "measured": bool(out.get("available")),
            "first_drafts_seats": f[0], "first_drafts_lines": f[1], "first_drafts_alike": f[2], "first_drafts_one_idea": f[3],
            "end_seats": e[0], "end_lines": e[1], "end_alike": e[2], "end_one_idea": e[3]}


def saved_path(paths: RunPaths, round_no: int):
    return paths.context / f"diversity-r{int(round_no)}.json"


def exploration_over(paths: RunPaths, round_no: int) -> tuple[bool, str]:
    """Is nobody drafting in this round any more?  (True, "") or (False, why).  Reads state files; writes nothing."""
    r = int(round_no)
    d = paths.state / "wings"
    running = []
    if d.is_dir():
        for f in sorted(d.glob(f"r{r:03d}.w[2-9].json")):
            w = read_json(f, None)
            if isinstance(w, dict) and w.get("status") != "done":
                running.append(str(w.get("wing")))
    if running:
        return False, f"wing session(s) {', '.join(running)} had not finished round {r}, so its seats may still be drafting"
    if d.is_dir() and (d / f"r{r:03d}.closed.json").exists():
        return True, ""
    if (paths.state / f"round-{r:03d}.json").exists():
        return True, ""
    return False, f"round {r} has not been closed (no `wing close` and no round snapshot), so its seats may still be drafting"


def cli(args, _paths, _load_json_arg):
    from .auth import authorize_host

    paths = _paths(args)
    authorize_host(paths, "diversity", token=getattr(args, "token", None), key=getattr(args, "key", None))
    thr = getattr(args, "threshold", None)
    save = bool(getattr(args, "save", False))
    if save and getattr(args, "round", None) is None:
        raise SwarmError("--save needs --round: say which round's measurement is to be kept for the next director")
    out = measure(paths, getattr(args, "round", None), SAME_LINE if thr is None else thr, bool(getattr(args, "pairs", False)))
    if save:
        # The file sits where the next round's director reads it, and every seat can read it too.  It is written once,
        # and only when nobody is drafting in that round any more: during a blind stage it would tell a seat about its peers.
        target = saved_path(paths, out["round"])
        over, why = exploration_over(paths, out["round"])
        text = dumps(out)
        if not over:
            out["saved_to"], out["not_saved"] = None, why
        elif target.exists() and target.read_text(encoding="utf-8") != text and not getattr(args, "replace", False):
            out["saved_to"], out["not_saved"] = None, (f"{target.as_posix()} already holds an earlier measurement of round {out['round']} "
                                                       "that differs; it was left as it is (--replace overwrites it)")
        else:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                write_text_atomic(target, text)
            out["saved_to"] = target.as_posix()
    return out
