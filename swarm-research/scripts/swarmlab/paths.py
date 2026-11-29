"""Layout of a swarm run directory.

Everything a run produces lives under one directory so that a run can be
resumed, audited, archived or handed to someone else as a unit::

    <run>/
      run.json                 manifest (ids, kit path, limits, state pointer)
      contract.json            frozen problem contract (+ contract.sha256)
      evaluator/               frozen copy of the evaluator the swarm cannot edit
      blackboard/msgs/         M000001.json ...   append-only evidence messages
      blackboard/reads/        R000001.json ...   who read what (provenance + cost)
      ledger/evals/            E000001.json ...   every evaluator call ever made (public view)
      ledger/series/           E000001.json ...   per-unit scores of DEV-split calls
      ledger/gates/            G01.json ...       release decisions
      ledger/sealed/           S000001.json ...   every touch of a sealed split (audit trail)
      .host/                   HOST ONLY - agents must never read this directory:
        token                    capability required to evaluate on confirm / vault splits
        evals/ E000001.json      full private record (raw held-out scores and metrics)
        series/ E000001.json     per-unit scores on held-out splits
      candidates/<sha12>/      immutable snapshots of evaluated candidates
      groups/<g>/seat-<k>/     persistent seat workdirs (NOTEBOOK.md, code)
      groups/<g>/charter-rN.md charters written by the director
      context/                 digest-rN.md, champion.json, problem brief
      state/                   round snapshots used for resume
      reports/                 final report, certificate, provenance graph
"""

from __future__ import annotations

from pathlib import Path

from .util import SwarmError, read_json


class RunPaths:
    def __init__(self, run_dir: str | Path) -> None:
        self.root = Path(run_dir).expanduser().resolve()

    # ---- files
    @property
    def manifest(self) -> Path:
        return self.root / "run.json"

    @property
    def contract(self) -> Path:
        return self.root / "contract.json"

    @property
    def champion(self) -> Path:
        return self.root / "context" / "champion.json"

    @property
    def data_manifest(self) -> Path:
        return self.root / "data_manifest.json"

    # ---- directories
    @property
    def evaluator(self) -> Path:
        return self.root / "evaluator"

    @property
    def msgs(self) -> Path:
        return self.root / "blackboard" / "msgs"

    @property
    def reads(self) -> Path:
        return self.root / "blackboard" / "reads"

    @property
    def evals(self) -> Path:
        return self.root / "ledger" / "evals"

    @property
    def series(self) -> Path:
        return self.root / "ledger" / "series"

    @property
    def gates(self) -> Path:
        return self.root / "ledger" / "gates"

    @property
    def sealed_log(self) -> Path:
        return self.root / "ledger" / "sealed"

    @property
    def host(self) -> Path:
        return self.root / ".host"

    @property
    def host_evals(self) -> Path:
        return self.host / "evals"

    @property
    def host_series(self) -> Path:
        return self.host / "series"

    @property
    def host_token(self) -> Path:
        return self.host / "token"

    @property
    def host_logs(self) -> Path:
        return self.host / "logs"

    @property
    def candidates(self) -> Path:
        return self.root / "candidates"

    @property
    def groups(self) -> Path:
        return self.root / "groups"

    @property
    def context(self) -> Path:
        return self.root / "context"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def tmp(self) -> Path:
        return self.root / "tmp"

    def all_dirs(self) -> list[Path]:
        return [
            self.evaluator, self.msgs, self.reads, self.evals, self.series, self.gates,
            self.sealed_log, self.host_evals, self.host_series, self.host_logs, self.candidates,
            self.groups, self.context, self.state, self.reports, self.tmp,
        ]

    def ensure(self) -> "RunPaths":
        for d in self.all_dirs():
            d.mkdir(parents=True, exist_ok=True)
        return self

    def seat_dir(self, seat: str) -> Path:
        """``A.2`` -> groups/A/seat-2 ; role ids (``director``) -> groups/_roles/director."""
        if "." in seat:
            group, _, k = seat.partition(".")
            return self.groups / _safe(group) / f"seat-{_safe(k)}"
        return self.groups / "_roles" / _safe(seat)

    # ---- loaders
    def load_manifest(self) -> dict:
        if not self.manifest.exists():
            raise SwarmError(f"not a swarm run directory (no run.json): {self.root}")
        return read_json(self.manifest)

    def load_contract(self) -> dict:
        """The frozen contract, refused if it no longer matches the hash the host took when the run was created."""
        if not self.contract.exists():
            raise SwarmError(f"run has no frozen contract: {self.contract}")
        c = read_json(self.contract)
        reference = self.host / "contract.sha256"
        if reference.exists():
            from .contract import contract_hash  # local import: contract does not import this module

            if contract_hash(c) != reference.read_text(encoding="utf-8").strip():
                raise SwarmError(
                    "the frozen contract of this run was modified after the run was created; nothing in this run can be "
                    "trusted until it is restored (split roles, the gate and the health rules all live in that file)",
                    contract=self.contract.as_posix())
        ev = c.get("evaluator")
        if isinstance(ev, dict) and ev.get("dir") and self.evaluator.is_dir():
            # A run keeps its own frozen copy of the evaluator, and the contract recorded where that copy was when
            # the run was created.  Use the copy inside this run folder, wherever the folder is now: what makes it
            # the right evaluator is its recorded hash, which is still checked, not the place it sits in.
            ev["dir"] = self.evaluator.as_posix()
        return c

    def resolve(self, ref: str | Path) -> Path:
        """Resolve a path that agents may give relative to the run directory.

        Accepted spellings: a path relative to the run directory, an absolute path, a ``file:`` URL
        (``file:///C:/Users/x/out.txt``, ``file:///home/x/out.txt``; percent-escapes are decoded) and, on
        Windows only, the way Git Bash prints a drive path (``/c/Users/x/out.txt`` is ``C:/Users/x/out.txt``;
        a real top-level folder with a one-letter name on the run's drive cannot be named that way).

        The result is only a path: it is not checked to exist or to lie inside the run directory.
        """
        import os
        import re
        from urllib.parse import unquote

        text = str(ref)
        if text[:5].lower() == "file:":
            rest = text[5:]
            if rest.startswith("//"):  # file://<host>/<path>: an empty host or "localhost" is this machine
                host, _, tail = rest[2:].partition("/")
                if host.lower() in ("", "localhost"):
                    rest = "/" + tail
                elif re.fullmatch(r"[A-Za-z]:", host):  # file://C:/x, a common misspelling of file:///C:/x
                    rest = host + "/" + tail
                else:
                    rest = "//" + host + "/" + tail  # another machine: left as a network path
                rest = unquote(rest)
            if os.name == "nt" and re.match(r"^/+[A-Za-z]:", rest):
                rest = rest.lstrip("/")  # "/C:/Users/x" -> "C:/Users/x"
            text = rest
        if os.name == "nt":
            git_bash = re.match(r"^/([A-Za-z])(/.*)?$", text)
            if git_bash:
                text = f"{git_bash.group(1).upper()}:{git_bash.group(2) or '/'}"
        p = Path(text).expanduser()
        return p if p.is_absolute() else (self.root / p)


def _safe(name: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name))
    if not cleaned:
        raise SwarmError(f"empty or invalid name: {name!r}")
    return cleaned
