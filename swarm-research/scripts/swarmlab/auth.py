"""Who may do what in a run: seat keys and the host's authority.

A run has two kinds of actor.  *Seats* (explorers, scouts, skeptics, the director, ...) explore and
post evidence.  The *host* evaluates held-out data, runs the gate, opens the vault and signs the
certificate.  Nothing a seat types on a command line proves who it is, so a run created with seat
keys binds every command to an identity:

* The run holds one secret, ``.host/seat_secret`` (128 random bits).
* A seat's key is ``HMAC-SHA256(secret, seat id)``, truncated to 24 hex characters.  The orchestrator
  derives each agent's key and puts it in that agent's command prefix; the host recomputes it.
  Knowing one key gives no way to compute another: that needs the secret.
* A key can be bound to a stage: ``HMAC-SHA256(secret, "<seat id>@<stage id>")``.  An exploring seat is
  given only such keys, one per stage, so the stage it works in is not something it can declare for
  itself.  Two rules rest on that: the first stage of a round is blind (peers' messages of the round
  are withheld), and selection looks are counted per stage.
* The host's own key is the key of the seat id ``host``.  Host commands accept it in place of the
  host token, so the token never has to appear in an agent's prompt.

What this is and is not.  It makes identities mean something: a seat cannot spend another seat's
selection looks, sign a verdict in a reviewer's name, read ahead of its stage, or run a host command.
It is not a sandbox.  Agents run on the same machine as the host and a process that reads ``.host/``
has everything; the kit's protection of that directory is procedural (role cards forbid it, the audit
log records every request that goes through the host, and the certificate says what the log cannot
see).

Runs created without seat keys (the Python API's default, used by tests and by hand) keep the older
rule: host commands need the host token, and seat ids and stage ids are taken on trust.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from .paths import RunPaths
from .util import SwarmError, sha256_text

HOST_SEAT = "host"
KEY_LENGTH = 24
SEAT_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]{0,63}$")
STAGE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,39}$")


def new_secret() -> str:
    return secrets.token_hex(16)


def seat_key(secret: str, seat: str, stage: str | None = None) -> str:
    """The key that lets an agent act as ``seat`` (in ``stage`` only, when one is given)."""
    message = str(seat) if not stage else f"{seat}@{stage}"
    return hmac.new(str(secret).encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()[:KEY_LENGTH]


def fingerprint(secret: str) -> str:
    """A public check value: lets an orchestrator confirm it copied the secret correctly.  Reveals no key."""
    return seat_key(secret, "fingerprint:public")[:8]


def read_seat_secret(paths: RunPaths) -> str | None:
    p = paths.host / "seat_secret"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def read_token(paths: RunPaths) -> str:
    if not paths.host_token.exists():
        raise SwarmError("host token missing; the run directory is incomplete")
    return paths.host_token.read_text(encoding="utf-8").strip()


def uses_seat_keys(paths: RunPaths) -> bool:
    return bool(paths.load_manifest().get("seat_keys"))


def _same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and hmac.compare_digest(str(a).strip(), str(b).strip())


def role_of(seat: str | None) -> str:
    """The role part of an id: everything before the first dot (``skeptic.leakage.M000012`` -> ``skeptic``)."""
    return str(seat or "").split(".")[0]


def check_seat_key(paths: RunPaths, seat: str, key: str | None, stage: str | None = None) -> bool:
    """Raise unless ``key`` lets the caller act as ``seat``.  Returns True when the key also proves ``stage``.

    Two keys are accepted: the seat's own key (no stage bound), and the seat's key for exactly the stage
    given.  With the second, the stage is established by the key and not by the caller's say-so.
    No-op (returns False) for runs created without seat keys.
    """
    manifest = paths.load_manifest()
    if not manifest.get("seat_keys"):
        return False
    secret = read_seat_secret(paths)
    if secret is None:
        raise SwarmError("this run requires seat keys but its seat secret is missing")
    if role_of(seat) == HOST_SEAT:
        raise SwarmError("host identities cannot be used for seat commands; host records are written by host commands")
    if not SEAT_ID.match(str(seat)):
        raise SwarmError(f"'{seat}' is not a seat id (letters, digits, '.', '_' and '-', starting with a letter)")
    if stage and STAGE_ID.match(str(stage)) and _same(key, seat_key(secret, seat, stage)):
        return True
    if _same(key, seat_key(secret, seat)):
        return False
    hint = ""
    if key and stage is None:
        hint = " If your key is for one stage, the stage id has to come with it (--stage)."
    elif key and stage:
        hint = f" The key is not this seat's key for stage '{stage}': a stage key works only with the stage it was issued for."
    raise SwarmError(
        f"this run requires a seat key: the command prefix you were given carries it as --key. The key given does "
        f"not belong to seat '{seat}'. A seat may act only under its own id." + hint)


def is_host_key(paths: RunPaths, key: str | None) -> bool:
    secret = read_seat_secret(paths)
    return bool(secret) and _same(key, seat_key(secret, HOST_SEAT))


def identify(paths: RunPaths, key: str | None) -> str | None:
    """Whose key is this, among the identities the run has seen?  For the audit log; None when unknown."""
    secret = read_seat_secret(paths)
    if not secret or not key:
        return None
    if _same(key, seat_key(secret, HOST_SEAT)):
        return HOST_SEAT
    from .ledger import Ledger
    from .util import load_records

    seen: dict[str, set[str | None]] = {}
    try:
        for e in Ledger(paths).evals():
            seen.setdefault(str(e.get("seat")), set()).update({None, e.get("stage")})
        for m in load_records(paths.msgs, "M"):
            seen.setdefault(str(m.get("author")), set()).add(None)
    except Exception:
        return None
    for seat, stages in seen.items():
        for stage in stages:
            if _same(key, seat_key(secret, seat, stage)):
                return seat
    return None


def authorize_host(paths: RunPaths, command: str, token: str | None = None, key: str | None = None,
                   log: bool = True, **detail) -> str:
    """Return the host token if the caller proved host authority; raise otherwise.  Every attempt is logged.

    Authority is the host token itself, or (in a run with seat keys) the host key.
    """
    from .ledger import Ledger

    manifest = paths.load_manifest()
    how = None
    if token and sha256_text(str(token).strip()) == manifest.get("host_token_sha256"):
        how = "token"
    elif manifest.get("seat_keys") and is_host_key(paths, key):
        how = "host_key"
    if log:
        who = HOST_SEAT if how else (identify(paths, key) or "?")
        Ledger(paths).log_sealed(event="host_command", command=command, role="host", seat=who,
                                 granted=bool(how), auth=how, **detail)
    if not how:
        raise SwarmError(
            f"`{command}` is a host command. It needs the host key of this run (in the host's command prefix as --key) "
            "or the host token (--token). This attempt was recorded in the audit log.")
    return str(token).strip() if how == "token" else read_token(paths)
