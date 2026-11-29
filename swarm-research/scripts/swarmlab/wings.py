"""Wings: more than one session working on the same run.

One session, the lead, runs the loop.  It owns what happens once per round (verification, the digest,
the gate) and once per run (the vault).  Other sessions join as wings: each adds its own groups of
exploring seats to the round the lead has open.  Everybody shares the blackboard and the ledger, which
are already safe for many processes; what the sessions need on top is to know when a round is open for
more seats and when everyone has finished it.  That is all this module holds: a few small files under
``<run>/state/wings/``.

    r003.open.json      optional: round 3 opened by hand, or how many wings the lead expects
    r003.w2.json        wing 2 joined round 3; "status" is "running", then "done"
    r003.closed.json    the lead went on to verification: nobody joins round 3 any more
    finished.json       the lead has ended the run

Nothing has to be declared in advance.  A round is open for wings from the moment the lead director's
charters for it are on the blackboard until the lead closes it, which it does just before it verifies.
A run with one session never notices any of this: its wait returns at once and its close is a small file.

A wing never verifies, gates or certifies.  A wing that dies leaves its file at "running"; the lead
waits for a bounded time, then closes the round and goes on with what is on the blackboard.
"""
from __future__ import annotations

import re
import time
from typing import Any

from .paths import RunPaths
from .util import SwarmError, now_iso, read_json, write_json_atomic

WING_ID = re.compile(r"^[2-9]$")
GROUP_ID = re.compile(r"^[A-Z][2-9]$")
POLL_SECONDS = 3.0
MAX_WAIT_SECONDS = 570.0   # one call stays inside a ten-minute command limit; the caller repeats it


def _dir(paths: RunPaths):
    d = paths.state / "wings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _round(value: Any) -> int:
    try:
        r = int(value)
    except (TypeError, ValueError):
        raise SwarmError(f"a round is a whole number from 1 up; got {value!r}") from None
    if isinstance(value, bool) or r < 1 or r > 9999:
        raise SwarmError(f"a round is a whole number from 1 up; got {value!r}")
    return r


def wing_id(value: Any) -> str:
    s = str(value).strip()
    if not WING_ID.match(s):
        raise SwarmError("a wing id is one digit from 2 to 9 (the lead session is window 1)")
    return s


def _file(paths: RunPaths, r: int, name: str):
    return _dir(paths) / f"r{r:03d}.{name}.json"


def finished(paths: RunPaths) -> dict | None:
    return read_json(_dir(paths) / "finished.json", None)


def chartered_rounds(paths: RunPaths) -> set[int]:
    """Rounds for which the lead director (author id "director", not a wing's director.wN) has posted charters."""
    from .blackboard import Blackboard

    out: set[int] = set()
    for m in Blackboard(paths).all(refresh=True):
        if m.get("kind") == "charter" and m.get("author") == "director":
            try:
                out.add(int(m.get("round")))
            except (TypeError, ValueError):
                pass
    return out


def round_status(paths: RunPaths, round_no: Any, chartered: set[int] | None = None) -> dict:
    r = _round(round_no)
    opened = read_json(_file(paths, r, "open"), None)
    closed = read_json(_file(paths, r, "closed"), None)
    if not opened and not closed and r in (chartered_rounds(paths) if chartered is None else chartered):
        opened = {"opened": None, "expect": 0}
    wings = [w for w in (read_json(f, None) for f in sorted(_dir(paths).glob(f"r{r:03d}.w[2-9].json"))) if isinstance(w, dict)]
    return {
        "round": r, "open": bool(opened) and not closed, "closed": bool(closed),
        "expect": int((opened or {}).get("expect") or 0), "opened": (opened or {}).get("opened"),
        "wings": wings, "joined": len(wings),
        "running": [w["wing"] for w in wings if w.get("status") != "done"],
        "done": [w["wing"] for w in wings if w.get("status") == "done"],
    }


def open_round(paths: RunPaths, round_no: Any, expect: Any = 0) -> dict:
    """The lead: this round takes more seats.  Calling it again keeps the first opening time."""
    r = _round(round_no)
    if finished(paths):
        raise SwarmError("the run has been ended for wings; nothing more is opened")
    if read_json(_file(paths, r, "closed"), None):
        raise SwarmError(f"round {r} is closed to wings and is not opened again")
    try:
        want = max(0, min(int(expect or 0), 8))
    except (TypeError, ValueError):
        raise SwarmError(f"--expect is the number of wing sessions awaited (0 to 8); got {expect!r}") from None
    cur = read_json(_file(paths, r, "open"), None) or {}
    write_json_atomic(_file(paths, r, "open"), {"round": r, "opened": cur.get("opened") or now_iso(), "expect": max(want, int(cur.get("expect") or 0))})
    return round_status(paths, r)


def join(paths: RunPaths, round_no: Any, wing: Any, groups: Any = None) -> dict:
    """A wing: I am adding seats to this round."""
    r, w = _round(round_no), wing_id(wing)
    st = round_status(paths, r)
    if st["closed"]:
        raise SwarmError(f"round {r} is closed: the lead has gone on to verification. Wait for the next round (wing next --after {r}).")
    if not st["open"]:
        raise SwarmError(f"round {r} is not open for wings: the lead director has not posted its charters for it yet (wing next --after {r - 1} waits for that)")
    names = [g.strip() for g in (groups.split(",") if isinstance(groups, str) else list(groups or [])) if str(g).strip()]
    bad = [g for g in names if not GROUP_ID.match(g) or g[1] != w]
    if bad:
        raise SwarmError(f"the groups of wing {w} are a capital letter followed by {w} (A{w}, B{w}, ...); got {', '.join(bad)}")
    cur = read_json(_file(paths, r, f"w{w}"), None)
    if isinstance(cur, dict) and cur.get("status") == "done":
        raise SwarmError(f"wing {w} has already reported round {r} done")
    payload = {"round": r, "wing": w, "status": "running", "joined": (cur or {}).get("joined") or now_iso(), "groups": names}
    write_json_atomic(_file(paths, r, f"w{w}"), payload)
    return payload


def done(paths: RunPaths, round_no: Any, wing: Any, posted: Any = 0, note: str = "") -> dict:
    """A wing: my seats have finished this round."""
    r, w = _round(round_no), wing_id(wing)
    cur = read_json(_file(paths, r, f"w{w}"), None)
    if not isinstance(cur, dict):
        raise SwarmError(f"wing {w} never joined round {r}")
    cur.update({"status": "done", "finished": cur.get("finished") or now_iso(), "posted": int(posted or 0), "note": str(note or "")[:300]})
    write_json_atomic(_file(paths, r, f"w{w}"), cur)
    return cur


def close_round(paths: RunPaths, round_no: Any) -> dict:
    """The lead: verification starts; nobody joins this round any more.  Says which wings had not finished."""
    r = _round(round_no)
    st = round_status(paths, r)
    if not st["closed"]:
        write_json_atomic(_file(paths, r, "closed"), {"round": r, "closed": now_iso(), "unfinished": st["running"], "done": st["done"]})
    out = round_status(paths, r)
    out["unfinished"] = st["running"]
    return out


def finish(paths: RunPaths, note: str = "") -> dict:
    """The lead: the run is over for wings (it stopped, or it was certified)."""
    payload = finished(paths) or {"finished": now_iso(), "note": str(note or "")[:300]}
    write_json_atomic(_dir(paths) / "finished.json", payload)
    return payload


def _timeout(value: Any) -> float:
    try:
        return max(0.0, min(float(MAX_WAIT_SECONDS if value is None else value), MAX_WAIT_SECONDS))
    except (TypeError, ValueError):
        raise SwarmError(f"--timeout is a number of seconds (at most {MAX_WAIT_SECONDS:.0f}); got {value!r}") from None


def wait(paths: RunPaths, round_no: Any, expect: Any = None, timeout: Any = None) -> dict:
    """The lead: block until every awaited wing has joined and reported done, or until the timeout.

    Returns the round's status with "ready".  One call waits at most MAX_WAIT_SECONDS; call again to wait longer.
    """
    r = _round(round_no)
    deadline = time.monotonic() + _timeout(timeout)
    while True:
        st = round_status(paths, r)
        need = st["expect"] if expect is None else max(0, int(expect))
        st.update({"expected": need, "ready": st["joined"] >= need and not st["running"]})
        if st["ready"] or time.monotonic() >= deadline:
            return st
        time.sleep(POLL_SECONDS)


def _vault_opened(paths: RunPaths) -> bool:
    try:
        from .ledger import Ledger

        return bool(Ledger(paths).vault_opens())
    except Exception:   # a run that cannot be read is not one a wing should keep waiting on quietly
        return False


def next_round(paths: RunPaths, after: Any = 0, timeout: Any = None) -> dict:
    """A wing: block until the lead opens a round later than ``after``, or the run ends, or the timeout.

    Returns {"open": True, "round": N} or {"finished": True} or {"open": False, "finished": False}.
    """
    try:
        last = max(0, int(after or 0))
    except (TypeError, ValueError):
        raise SwarmError(f"--after is the last round this wing worked on (0 at the start); got {after!r}") from None
    deadline = time.monotonic() + _timeout(timeout)
    while True:
        if finished(paths) or _vault_opened(paths):
            return {"open": False, "finished": True, "after": last}
        rounds = {int(m.group(1)) for m in (re.match(r"^r(\d{3,4})\.open\.json$", f.name) for f in _dir(paths).glob("r*.open.json")) if m}
        ready = sorted(r for r in (rounds | chartered_rounds(paths)) if r > last and not _file(paths, r, "closed").exists())
        if ready:
            return {"open": True, "finished": False, "round": ready[0], "after": last}
        if time.monotonic() >= deadline:
            return {"open": False, "finished": False, "after": last}
        time.sleep(POLL_SECONDS)


def status(paths: RunPaths, round_no: Any = None) -> dict:
    if round_no is not None:
        return round_status(paths, round_no)
    rounds = sorted({int(m.group(1)) for m in (re.match(r"^r(\d{3,4})\.", f.name) for f in _dir(paths).glob("r*.json")) if m})
    return {"finished": bool(finished(paths)), "rounds": [round_status(paths, r) for r in rounds]}
