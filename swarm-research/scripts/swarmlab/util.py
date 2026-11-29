"""Small, dependency-free helpers shared by every swarmlab module.

Design constraints that shaped this file:

* Many agents call the CLI concurrently, on Windows as well as POSIX.  Every
  record the swarm produces (blackboard message, ledger entry, gate decision)
  is therefore ONE immutable file that is published atomically and never
  rewritten.  There is no shared mutable index to corrupt and no lock to hold.
* Ids are short, sequential and human-quotable (``M000123``) because agents
  have to cite them in prose.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


class SwarmError(Exception):
    """A user-facing failure.  The CLI prints ``error`` JSON and exits 2."""

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


# --------------------------------------------------------------------------- time


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_ts() -> float:
    return time.time()


# ------------------------------------------------------------------------ hashing


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints"}


def iter_tree_files(root: Path) -> Iterator[Path]:
    """Deterministic walk of the regular files below ``root`` (junk dirs skipped)."""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith((".pyc", ".pyo")):
                continue
            yield Path(dirpath) / name


def sha256_path(path: os.PathLike | str) -> str:
    """Content hash of a file, or of a whole directory tree.

    The directory hash covers relative names and bytes, so two candidates are
    "the same candidate" exactly when their trees are byte-identical.
    Line endings are normalised for text-like files so that the same source
    hashes identically whether it was written by a POSIX or a Windows tool.
    """
    p = Path(path)
    if p.is_file():
        return sha256_bytes(_normalised_bytes(p))
    if not p.is_dir():
        raise SwarmError(f"path does not exist: {p}")
    h = hashlib.sha256()
    for f in iter_tree_files(p):
        rel = f.relative_to(p).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_bytes(_normalised_bytes(f)).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


_TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".csv", ".js", ".sql", ".r"}


def _normalised_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return data


def seat_key(secret: str, seat: str) -> str:
    """The key that lets an agent act as ``seat`` (HMAC-SHA256 of the seat id under the run's seat secret).

    Defined in :mod:`swarmlab.auth`; kept here because callers import it from this module.
    """
    from .auth import seat_key as _seat_key

    return _seat_key(secret, seat)


# ---------------------------------------------------------------------------- json


def read_json(path: os.PathLike | str, default: Any = ...) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        if default is ...:
            raise
        return default


def read_json_retry(path: os.PathLike | str, attempts: int = 4, delay: float = 0.05) -> Any:
    """Read a JSON record that another process may be publishing right now."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return read_json(path)
        except (json.JSONDecodeError, PermissionError, OSError) as exc:  # pragma: no cover - timing dependent
            last = exc
            time.sleep(delay * (i + 1))
    raise SwarmError(f"could not read {path}: {last}")


def dumps(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=False, default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return o.as_posix()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    try:  # numpy scalars / arrays without importing numpy here
        return o.tolist()
    except AttributeError:
        pass
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_json_atomic(path: os.PathLike | str, obj: Any) -> None:
    """Replace ``path`` atomically (used only for single-writer state files)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(dumps(obj), encoding="utf-8")
    for i in range(6):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:  # Windows: a reader has the file open for a moment
            time.sleep(0.05 * (i + 1))
    os.replace(tmp, p)


def write_text_atomic(path: os.PathLike | str, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


# ------------------------------------------------------ append-only record store


def _publish_exclusive(tmp: Path, final: Path) -> bool:
    """Move ``tmp`` to ``final`` iff ``final`` does not exist.  Atomic on NTFS and POSIX."""
    try:
        os.link(tmp, final)  # hard link: fails with FileExistsError when taken
    except FileExistsError:
        return False
    except OSError:
        # Filesystem without hard links (some network shares / exFAT).
        if os.name == "nt":
            try:
                os.rename(tmp, final)  # Windows rename never overwrites
                return True
            except FileExistsError:
                return False
        try:
            fd = os.open(final, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as fh:
            fh.write(tmp.read_bytes())
        tmp.unlink(missing_ok=True)
        return True
    tmp.unlink(missing_ok=True)
    return True


_ID_RE = re.compile(r"^([A-Z]+)(\d+)$")


def _id_files(directory: Path, prefix: str) -> dict[int, str]:
    """Map record number -> file name for one store (width-agnostic)."""
    out: dict[int, str] = {}
    if not directory.is_dir():
        return out
    for name in os.listdir(directory):
        if not name.endswith(".json") or name.startswith("."):
            continue
        m = _ID_RE.match(name[:-5])
        if m and m.group(1) == prefix:
            out[int(m.group(2))] = name
    return out


def existing_ids(directory: Path, prefix: str) -> list[int]:
    return list(_id_files(directory, prefix))


def append_record(directory: Path, prefix: str, build: Callable[[str], dict], width: int = 6) -> dict:
    """Publish one immutable record under the next free sequential id.

    ``build(record_id)`` returns the JSON payload for that id.  Under a race the
    loser simply retries with the next number, so ids are unique and gap-free
    in practice and the store needs no lock.
    """
    directory.mkdir(parents=True, exist_ok=True)
    ids = existing_ids(directory, prefix)
    n = (max(ids) if ids else 0) + 1
    for _ in range(10_000):
        rec_id = f"{prefix}{n:0{width}d}"
        payload = build(rec_id)
        tmp = directory / f".{rec_id}.{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_text(dumps(payload), encoding="utf-8")
        if _publish_exclusive(tmp, directory / f"{rec_id}.json"):
            return payload
        tmp.unlink(missing_ok=True)
        n += 1
    raise SwarmError(f"could not allocate an id in {directory}")  # pragma: no cover


def load_records(directory: Path, prefix: str) -> list[dict]:
    """All records of a store, oldest first."""
    files = _id_files(directory, prefix)
    return [read_json_retry(directory / files[n]) for n in sorted(files)]


def load_record(directory: Path, record_id: str) -> dict | None:
    """One record by id, or None when it does not exist."""
    p = directory / f"{record_id}.json"
    if p.exists():
        return read_json_retry(p)
    m = _ID_RE.match(record_id or "")
    if not m:
        return None
    name = _id_files(directory, m.group(1)).get(int(m.group(2)))
    return read_json_retry(directory / name) if name else None


def id_number(record_id: str) -> int:
    m = _ID_RE.match(record_id or "")
    if not m:
        raise SwarmError(f"malformed id: {record_id!r}")
    return int(m.group(2))


# ---------------------------------------------------------------------------- text


def approx_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token for English prose)."""
    return (len(text) + 3) // 4


def clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: max(0, limit - 1)].rstrip() + "…"


def as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def chunks(seq: list, size: int) -> Iterable[list]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)
