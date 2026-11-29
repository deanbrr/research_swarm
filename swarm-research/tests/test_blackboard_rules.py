"""Rules of the evidence blackboard (items B1-B12 of the adversarial review of ``swarmlab.blackboard``).

Every section has at least one message the host must accept and one it must reject.  The tests are
built on the ``bare`` fixture of conftest.py (a run directory with a blackboard and a ledger but no
contract), so no evaluator runs here; ``lab`` is used only where a real run is needed.

A rejection is always a ``SwarmError``: either with ``details["problems"]`` (one plain reason per
violation) or with a message of its own (duplicate, blind stage, reading budget).  ``rejected``
returns the reasons and checks that nothing was written.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
import unicodedata

import pytest

from swarmlab import blackboard as B
from swarmlab.paths import RunPaths
from swarmlab.util import SwarmError

_serial = itertools.count(1)
_WORDS = ("amber birch cedar dune ember fjord glade heron inlet jade kelp larch moss nook opal pine quartz reed "
          "slate tarn umber vale wren yarrow zinc").split()


def words(n: int = 8) -> str:
    """Words that make a message distinct from every other message of the test (the duplicate rule
    compares token sets, so a counter alone would not do)."""
    k = next(_serial)
    return " ".join(f"{_WORDS[(k * 7 + i * 3) % len(_WORDS)]}{k}x{i}" for i in range(n))


def conjecture(**over) -> dict:
    draft = {"kind": "conjecture", "author": "A.1", "round": 1, "subtask": f"Is the effect concentrated in the tails ({words()})?",
             "result": f"Untested: the residual plot looks wider at the extremes ({words()}).",
             "rationale": "Visual impression only.", "confidence": 0.4}
    draft.update(over)
    return draft


def fact(bare, artifact: str | None = None, quotes=None, author: str = "A.1", round_no: int = 1, kind: str = "fact", **over) -> dict:
    draft = {"kind": kind, "author": author, "round": round_no, "subtask": f"What does the probe measure ({words()})?",
             "result": f"The measured value is stated in the artifact ({words()}).", "rationale": "See the artifact."}
    if artifact is not None:
        draft["evidence"] = {"artifact": artifact}
        if quotes is not None:
            draft["evidence"]["quotes"] = quotes
    draft.update(over)
    return draft


def seat_file(bare, name: str, content: str | bytes, seat: str = "A.1", encoding: str = "utf-8"):
    """Write a file into a seat directory of the run and return its path."""
    path = bare.paths.seat_dir(seat) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding=encoding)
    return path


def n_messages(bare) -> int:
    return len(list(bare.paths.msgs.glob("M*.json")))


def rejected(bare, draft, **kw) -> list[str]:
    """Post a draft that must be rejected; returns the reasons.  Nothing may have been written."""
    before = n_messages(bare)
    with pytest.raises(SwarmError) as info:
        bare.post(draft, **kw)
    assert n_messages(bare) == before, "a rejected message must leave the board unchanged"
    problems = info.value.details.get("problems")
    return list(problems) if problems else [info.value.message]


def one_reason(bare, draft, needle: str, **kw) -> str:
    reasons = rejected(bare, draft, **kw)
    assert len(reasons) == 1, reasons
    assert needle in reasons[0], reasons
    return reasons[0]


# ------------------------------------------------------------------ B1 field types


def test_b1_a_well_formed_message_is_stored_as_given(bare):
    stored = bare.post(conjecture(tags=["Tails", "residuals"], channel="A", variant="heavy-tail", seat_stage="r1e1",
                                  lineage=["M000001x"]))
    assert stored["author"] == "A.1" and stored["round"] == 1 and stored["channel"] == "A"
    assert stored["tags"] == ["tails", "residuals"] and stored["variant"] == "heavy-tail" and stored["confidence"] == 0.4
    assert n_messages(bare) == 1


@pytest.mark.parametrize("round_value", [0, 7, 100_000, 2.0])
def test_b1_round_accepts_whole_numbers_in_range(bare, round_value):
    stored = bare.post(conjecture(round=round_value))
    assert stored["round"] == int(round_value) and isinstance(stored["round"], int)


@pytest.mark.parametrize("round_value", [float("inf"), float("-inf"), float("nan"), 1.7, -1, 100_001, 30_000_000, True, "2", [1], {"n": 1}, None])
def test_b1_round_rejects_everything_else(bare, round_value):
    one_reason(bare, conjecture(round=round_value), "round must be a whole number from 0 to 100000")


@pytest.mark.parametrize("author", ["A.1", "B.12", "director", "host.verify", "skeptic.source-check", "scout.3", "I.2"])
def test_b1_author_accepts_seat_and_role_ids(bare, author):
    assert bare.post(conjecture(author=author))["author"] == author


@pytest.mark.parametrize("author", [["A.1"], 7, {"seat": "A.1"}, True, "A 1", "A/1", "..", "a.b.c.d", "x" * 80, "A.1 B.2", "A.1\nB.2"])
def test_b1_author_rejects_non_identifiers(bare, author):
    one_reason(bare, conjecture(author=author), "author must be")


def test_b1_author_missing_is_one_reason(bare):
    draft = conjecture()
    del draft["author"]
    one_reason(bare, draft, "author is required")


@pytest.mark.parametrize("field,value,needle", [
    ("evidence", "E000001", "evidence must be a JSON object"),
    ("evidence", ["eval_id", "E000001"], "evidence must be a JSON object"),
    ("evidence", 5, "evidence must be a JSON object"),
    ("evidence", {"eval_id": ["E000001"]}, "evidence.eval_id must be a string"),
    ("evidence", {"eval_id": "../../.host/evals/E000001"}, "evidence.eval_id must be an evaluation id"),
    ("evidence", {"artifact": ["a.txt"]}, "evidence.artifact must be a string"),
    ("evidence", {"artifact": "a\u0000b.txt"}, "evidence.artifact must be a path"),
    ("evidence", {"artifact": "a" * 40_000}, "evidence.artifact must be a path"),
    ("subtask", ["a", "list"], "subtask must be a string"),
    ("result", {"text": "x"}, "result must be a string"),
    ("rationale", 3, "rationale must be a string"),
    ("refs", {"a": 1}, "refs must be a list of strings"),
    ("refs", 5, "refs must be a list of strings"),
    ("refs", [["M000001"]], "refs must be a list of strings"),
    ("refs", [None], "refs must be a list of strings"),
    ("tags", {"a": 1}, "tags must be a list of strings"),
    ("tags", 5, "tags must be a list of strings"),
    ("tags", [1, 2], "tags must be a list of strings"),
    ("channel", {"a": 1}, "channel must be a string"),
    ("channel", ["A"], "channel must be a string"),
    ("channel", "group A!", "channel must be a short identifier"),
    ("supersedes", [["M000001"]], "supersedes must be a list of strings"),
    ("supersedes", [{"id": "M000001"}], "supersedes must be a list of strings"),
    ("supersedes", 12, "supersedes must be a list of strings"),
    ("variant", {"a": 1}, "variant must be a string"),
    ("seat_stage", ["r1e1"], "seat_stage must be a string"),
    ("lineage", list(range(5000)), "lineage must be a list of strings"),
    ("lineage", ["x"] * 5000, "lineage holds at most"),
    ("confidence", "0.5", "confidence must be a number"),
    ("confidence", [0.5], "confidence must be a number"),
    ("confidence", float("nan"), "confidence must be a number"),
    ("confidence", True, "confidence must be a number"),
    ("confidence", 1.0, "confidence must be a number"),
])
def test_b1_wrong_types_are_one_plain_reason_each(bare, field, value, needle):
    one_reason(bare, conjecture(**{field: value}), needle)


def test_b1_fact_with_malformed_evidence_gets_no_second_reason(bare):
    for evidence in ("a string", ["a", "list"], 5):
        one_reason(bare, fact(bare, evidence=evidence), "evidence must be a JSON object")
    one_reason(bare, fact(bare, evidence={"artifact": {"p": 1}}), "evidence.artifact must be a string")
    out = seat_file(bare, "out.txt", "value 42.4242 units\n")
    one_reason(bare, fact(bare, evidence={"artifact": str(out), "quotes": {"a": 1}}), "evidence.quotes must be a list of strings")
    one_reason(bare, fact(bare, evidence={"artifact": str(out), "quotes": [1, 2]}), "evidence.quotes must be a list of strings")


def test_b1_verdict_fields_are_typed(bare):
    target = bare.method()["id"]
    base = {"kind": "verdict", "author": "skeptic.1", "round": 1, "target": target, "verdict": "verified", "lens": "general",
            "subtask": f"Does {target} hold up?", "result": "Attacked within the lens and it held.", "rationale": f"Review of {target}."}
    one_reason(bare, dict(base, lens={"a": 1}), "lens must be a string")
    one_reason(bare, dict(base, target=[target]), "target must be a string")
    one_reason(bare, dict(base, target={"id": target}), "target must be a string")
    one_reason(bare, dict(base, verdict=["verified"]), "verdict must be a string")
    one_reason(bare, dict(base, decisive="yes"), "decisive must be true or false")
    stored = bare.post(base)
    assert stored["target"] == target and stored["lens"] == "general" and stored["refs"] == [target]


def test_b1_several_violations_are_listed_together(bare):
    reasons = rejected(bare, conjecture(author=5, round=1.5, tags={"a": 1}, evidence="x"))
    assert len(reasons) == 4, reasons


def test_b1_non_objects_and_unknown_kinds_are_refused(bare):
    for draft in (None, 5, "text", ["kind", "fact"]):
        assert rejected(bare, draft) == ["message must be a JSON object"]
    for kind in (None, ["fact"], {"k": 1}, 3, "opinion"):
        assert "unknown kind" in rejected(bare, conjecture(kind=kind))[0]


# ------------------------------------------------------- B11 path spellings (RunPaths.resolve)

windows_only = pytest.mark.skipif(os.name != "nt", reason="drive letters and Git Bash drive paths exist only on Windows")

ACF = "lag 1: -0.0612  ci95 [-0.10, -0.02]\nlag 2: 0.0100\n"


def test_b11_plain_spellings_resolve_as_before(bare):
    root = bare.paths.root
    target = root / "groups" / "A" / "seat-1" / "acf.txt"
    assert bare.paths.resolve("groups/A/seat-1/acf.txt") == target
    assert bare.paths.resolve(os.path.join("groups", "A", "seat-1", "acf.txt")) == target
    assert bare.paths.resolve(str(target)) == target and bare.paths.resolve(target) == target


def test_b11_file_urls_resolve_to_the_file(bare):
    f = seat_file(bare, "my out.txt", ACF).resolve()
    assert "%20" in f.as_uri()
    assert bare.paths.resolve(f.as_uri()) == f, "percent-escapes are decoded"
    assert bare.paths.resolve("file://localhost/" + f.as_posix().lstrip("/")) == f
    assert bare.paths.resolve("file:groups/A/seat-1/my out.txt") == f


@windows_only
def test_b11_git_bash_drive_paths_resolve_to_the_file(bare):
    f = seat_file(bare, "acf.txt", ACF).resolve()
    drive, rest = f.as_posix().split(":", 1)
    assert bare.paths.resolve(f"/{drive.lower()}{rest}") == f
    assert bare.paths.resolve(f"/{drive.upper()}{rest}") == f


def test_b11_url_and_git_bash_spellings_are_accepted_as_evidence(bare):
    f = seat_file(bare, "acf.txt", ACF).resolve()
    spellings = [f.as_uri(), str(f), f.as_posix(), "groups/A/seat-1/acf.txt"]
    if os.name == "nt":
        drive, rest = f.as_posix().split(":", 1)
        spellings += [f"/{drive.lower()}{rest}", "groups\\A\\seat-1\\acf.txt", "groups/A/seat-1/ACF.TXT"]
    for spelling in spellings:
        stored = bare.post(fact(bare, spelling, ["lag 1: -0.0612"]))
        assert stored["evidence"]["artifact"] == "groups/A/seat-1/acf.txt", spelling
        assert stored["evidence"]["quotes_verified"] is True
    stored = bare.post(fact(bare, "groups/A/seat-1/acf.txt", ["lag 1: -0.0612"], refs=[f.as_uri()]))
    assert stored["refs"] == [f.as_uri()]


def test_b11_a_spelling_that_names_no_file_is_still_rejected(bare):
    f = seat_file(bare, "acf.txt", ACF).resolve()
    missing = f.with_name("nope.txt")
    one_reason(bare, fact(bare, missing.as_uri(), ["lag 1: -0.0612"]), "evidence.artifact does not exist")
    one_reason(bare, fact(bare, str(f), ["lag 1: -0.0612"], refs=[missing.as_uri()]), "referenced file does not exist")


# ------------------------------------------------------- B2 where evidence may live


def host_secret(bare) -> str:
    """A private host record, as the evaluator writes them; returns a line of it."""
    line = '"score": 0.3831528828769004'
    (bare.paths.host_evals / "E000001.json").write_text('{\n "id": "E000001",\n ' + line + "\n}\n", encoding="utf-8")
    bare.paths.host_token.write_text("0123456789abcdef0123456789abcdef", encoding="utf-8")
    return line


def test_b2_an_artifact_in_a_seat_directory_is_accepted(bare):
    seat_file(bare, "acf.txt", ACF)
    seen = []
    stored = bare.post(fact(bare, "groups/A/seat-1/acf.txt", ["lag 1: -0.0612"], refs=["file:groups/A/seat-1/acf.txt"]), audit=seen.append)
    assert stored["evidence"]["artifact"] == "groups/A/seat-1/acf.txt" and seen == []


def test_b2_the_host_directory_is_refused_with_one_fixed_reason_whatever_the_guess(bare):
    line = host_secret(bare)
    answers = set()
    for artifact in (".host/evals/E000001.json", ".host/evals/E999999.json", ".host/token", ".host/nothing/here.txt"):
        for quotes in ([line], ['"score": 0.38'], ['"score": 0.99'], None, ["zzzzzzzz"], ["x"]):
            answers.add(json.dumps(rejected(bare, fact(bare, artifact, quotes))))
    assert answers == {json.dumps([B.ARTIFACT_PLACE])}, "the reply must not depend on the file or on the guess"


@pytest.mark.parametrize("spelling", [
    ".host/token", ".HOST/token", ".Host/evals/E000001.json", ".host./token", ".host /token", "./.host/token",
    "groups/../.host/token", "groups/A/../../.host/token", ".host\\token", ".host", ".host/", ".", "..", "../outside.txt",
    "groups/A/seat-1/acf.txt::$DATA", "groups/A/seat-1/acf.txt:stream", "groups/A/seat-1/acf.txt:$DATA",
])
def test_b2_spellings_of_forbidden_places(bare, spelling):
    if os.name != "nt" and ("\\" in spelling or spelling.startswith((".host.", ".host "))):
        pytest.skip("a spelling that only Windows folds into .host")
    host_secret(bare)
    seat_file(bare, "acf.txt", ACF)
    assert rejected(bare, fact(bare, spelling, ["lag 1: -0.0612"])) == [B.ARTIFACT_PLACE]
    assert rejected(bare, fact(bare, "groups/A/seat-1/acf.txt", ["lag 1: -0.0612"], refs=["file:" + spelling])) == [B.ARTIFACT_PLACE]


def test_b2_absolute_url_and_git_bash_spellings_of_the_host_directory(bare):
    host_secret(bare)
    token = bare.paths.host_token.resolve()
    spellings = [str(token), token.as_posix(), token.as_uri()]
    if os.name == "nt":
        drive, rest = token.as_posix().split(":", 1)
        spellings += [f"/{drive.lower()}{rest}", str(token).upper(), "\\\\?\\" + str(token)]
    for spelling in spellings:
        assert rejected(bare, fact(bare, spelling, ["0123456789abcdef"])) == [B.ARTIFACT_PLACE], spelling


def test_b2_files_outside_the_run_are_refused_existing_or_not(bare, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside the run: value 42.4242\n", encoding="utf-8")
    for artifact, quotes in ((str(outside), ["value 42.4242"]), (str(outside), ["value 99.9999"]),
                             (str(tmp_path / "missing.txt"), ["value 42.4242"]), (outside.as_uri(), ["value 42.4242"])):
        assert rejected(bare, fact(bare, artifact, quotes)) == [B.ARTIFACT_PLACE]
    seat_file(bare, "acf.txt", ACF)
    ok = fact(bare, "groups/A/seat-1/acf.txt", ["lag 1: -0.0612"])
    assert rejected(bare, dict(ok, refs=["file:" + str(outside)])) == [B.ARTIFACT_PLACE]
    assert rejected(bare, dict(ok, refs=[outside.as_uri()])) == [B.ARTIFACT_PLACE]


def test_b2_a_link_into_the_host_directory_is_refused(bare):
    host_secret(bare)
    link = bare.paths.seat_dir("A.1") / "link.txt"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(bare.paths.host_token, link)
    except (OSError, NotImplementedError):
        pytest.skip("this account may not create symbolic links")
    assert rejected(bare, fact(bare, "groups/A/seat-1/link.txt", ["0123456789abcdef"])) == [B.ARTIFACT_PLACE]


def test_b2_refused_attempts_reach_the_audit_callback(bare):
    host_secret(bare)
    seat_file(bare, "acf.txt", ACF)
    seen: list[dict] = []
    draft = fact(bare, ".host/evals/E000001.json", ['"score": 0.38'], author="C.1", round_no=3, refs=["file:.host/token"])
    assert rejected(bare, draft, audit=seen.append) == [B.ARTIFACT_PLACE]
    assert [(e["field"], e["path"]) for e in seen] == [("refs", "file:.host/token"), ("evidence.artifact", ".host/evals/E000001.json")]
    assert all(e["seat"] == "C.1" and e["round"] == 3 and e["kind"] == "fact" and e["granted"] is False and e["event"] for e in seen)
    json.dumps(seen)  # an audit event is plain JSON

    seen.clear()  # an ordinary mistake inside the allowed area is not an audit event
    one_reason(bare, fact(bare, "groups/A/seat-1/missing.txt", ["lag 1: -0.0612"]), "does not exist", audit=seen.append)
    assert seen == []


def test_b2_a_failing_audit_callback_does_not_hide_the_rejection(bare):
    def broken(event):
        raise OSError("audit log is read-only")

    host_secret(bare)
    before = n_messages(bare)
    with pytest.raises(SwarmError) as info:
        bare.post(fact(bare, ".host/token", ["0123456789abcdef"]), audit=broken)
    assert info.value.details["problems"] == [B.ARTIFACT_PLACE]
    assert "read-only" in info.value.details["audit_failed"][0] and n_messages(bare) == before


def test_b2_the_review_oracle_no_longer_recovers_a_private_score(bare):
    """BB-4 of the review: guess the next character, read the answer off the rejection reasons."""
    host_secret(bare)
    known, alphabet = '"score": ', list("-0123456789.e,")
    for _ in range(6):
        found = None
        for i in range(0, len(alphabet), 8):
            chunk = alphabet[i:i + 8]
            problems = " ".join(rejected(bare, fact(bare, ".host/evals/E000001.json", [known + c for c in chunk])))
            for c in chunk:
                if repr((known + c)[:80]) not in problems:
                    found = c
            if found:
                break
        known += found or ""
    assert not known.startswith('"score": 0.3'), "the reasons still tell a right guess from a wrong one"
    assert known in ('"score": ' + c * 6 for c in alphabet), "every guess must look the same to the attacker"


# ------------------------------------------------- B3 facts and dead ends are always quoted


@pytest.mark.parametrize("kind", ["fact", "dead_end"])
def test_b3_a_text_artifact_needs_quotes(bare, kind):
    seat_file(bare, "acf.txt", ACF)
    one_reason(bare, fact(bare, "groups/A/seat-1/acf.txt", kind=kind), "must quote the output it rests on")
    one_reason(bare, fact(bare, "groups/A/seat-1/acf.txt", [], kind=kind), "must quote the output it rests on")
    stored = bare.post(fact(bare, "groups/A/seat-1/acf.txt", ["lag 1: -0.0612"], kind=kind))
    assert stored["evidence"]["quotes"] == ["lag 1: -0.0612"] and stored["evidence"]["quotes_verified"] is True


@pytest.mark.parametrize("kind", ["fact", "dead_end"])
def test_b3_a_directory_is_not_an_output_file(bare, kind):
    seat_file(bare, "acf.txt", ACF)
    for quotes in (None, ["lag 1: -0.0612"]):
        reason = one_reason(bare, fact(bare, "groups/A/seat-1", quotes, kind=kind), "is a directory")
        assert "save the output as text" in reason
    assert rejected(bare, fact(bare, ".", kind=kind)) == [B.ARTIFACT_PLACE]


@pytest.mark.parametrize("encoding,bom", [("utf-16", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff"), ("utf-8-sig", b"\xef\xbb\xbf"), ("utf-8", b"")])
def test_b3_utf16_and_bom_files_are_read_and_still_need_quotes(bare, encoding, bom):
    data = ACF.encode(encoding)
    if encoding == "utf-16-be":
        data = bom + data
    elif encoding == "utf-16" and not data.startswith(bom):
        data = bom + ACF.encode("utf-16-le")
    assert data.startswith(bom)
    seat_file(bare, "acf_ps.txt", data)
    one_reason(bare, fact(bare, "groups/A/seat-1/acf_ps.txt"), "must quote the output it rests on")
    one_reason(bare, fact(bare, "groups/A/seat-1/acf_ps.txt", ["lag 1: +0.0612"]), "not verbatim")
    stored = bare.post(fact(bare, "groups/A/seat-1/acf_ps.txt", ["lag 1: -0.0612", "lag 2: 0.0100"]))
    assert stored["evidence"]["quotes_verified"] is True


def test_b3_a_five_megabyte_log_is_quotable_and_must_be_quoted(bare):
    seat_file(bare, "big.log", "lag 1: -0.0612\n" + ("x" * 99 + "\n") * 51_000)
    one_reason(bare, fact(bare, "groups/A/seat-1/big.log"), "must quote the output it rests on")
    assert bare.post(fact(bare, "groups/A/seat-1/big.log", ["lag 1: -0.0612"]))["evidence"]["quotes_verified"] is True


def test_b3_unreadable_artifacts_are_rejected_with_and_without_quotes(bare, monkeypatch):
    seat_file(bare, "blob.bin", bytes(range(256)) * 4)
    seat_file(bare, "latin.txt", "lag 1: -0.0612 caf\xe9\n".encode("cp1252"))
    seat_file(bare, "nul.txt", b"lag 1: -0.0612\x00\x00\n")
    for name, why in (("blob.bin", "is not UTF-8 or UTF-16 text"), ("latin.txt", "is not UTF-8 or UTF-16 text"), ("nul.txt", "NUL")):
        for quotes in (None, ["lag 1: -0.0612"]):
            reason = one_reason(bare, fact(bare, f"groups/A/seat-1/{name}", quotes), why)
            assert "save the output as text" in reason
    size = seat_file(bare, "acf.txt", ACF).stat().st_size
    monkeypatch.setitem(B.LIMITS, "artifact_text_bytes", 20)  # stands in for a file above the 20 MB limit
    for quotes in (None, ["lag 1: -0.0612"]):
        one_reason(bare, fact(bare, "groups/A/seat-1/acf.txt", quotes), f"is {size} bytes")


def test_b3_the_text_limit_is_twenty_megabytes():
    assert B.LIMITS["artifact_text_bytes"] == 20_000_000


def test_b3_an_evaluation_does_not_excuse_an_unquoted_artifact(bare):
    seat_file(bare, "acf.txt", ACF)
    rec = bare.fake_eval()
    draft = fact(bare, evidence={"eval_id": rec["id"], "artifact": "groups/A/seat-1/acf.txt"},
                 rationale=f"{rec['id']} is the run.", refs=[rec["id"]])
    one_reason(bare, draft, "must quote the output it rests on")
    draft["evidence"]["quotes"] = ["lag 2: 0.0100"]
    assert bare.post(draft)["evidence"]["eval_id"] == rec["id"]
    only_eval = fact(bare, evidence={"eval_id": rec["id"]}, rationale=f"{rec['id']} is the run.", refs=[rec["id"]])
    assert "artifact" not in bare.post(only_eval)["evidence"]


def test_b3_a_method_may_point_at_code_without_quotes(bare):
    code_dir = bare.paths.seat_dir("A.1") / "lib"
    code_dir.mkdir(parents=True)
    (code_dir / "solver.py").write_text("def solve():\n    return 1\n", encoding="utf-8")
    for artifact in ("groups/A/seat-1/lib", "groups/A/seat-1/lib/solver.py"):
        stored = bare.post({"kind": "method", "author": "A.1", "round": 1, "subtask": f"Reusable solver ({words()})",
                            "result": f"A solver other seats can call ({words()}).", "rationale": "Standalone.",
                            "evidence": {"artifact": artifact}})
        assert stored["evidence"]["artifact"] == artifact and "quotes" not in stored["evidence"]
    assert rejected(bare, {"kind": "method", "author": "A.1", "round": 1, "subtask": f"Reusable solver ({words()})",
                           "result": f"A solver ({words()}).", "rationale": "x", "evidence": {"artifact": ".host"}}) == [B.ARTIFACT_PLACE]


# ------------------------------------------------------------- B4 verbatim means whole tokens

OUT = ("gain vs baseline: -0.3100 (se 0.05)\np-value 1.25e-07\nscore   10.52\nname\tcafé résumé 0.5\n"
       "total 1,234,567 rows\nrange 0.1-0.5 ok\nvalue 10.52 end\nother 0.52 end\nE000123 done\n")


@pytest.mark.parametrize("quote", [
    "gain vs baseline: -0.3100 (se 0.05)", "-0.3100 (se", "(se 0.05)", "p-value 1.25e-07", "score 10.52", "score   10.52\nname",
    "café résumé 0.5",                       # as written (NFC)
    "café résumé 0.5",                    # the same text in NFD
    "café résumé 0.5",                  # a no-break space for the space
    "total 1,234,567 rows", "1,234,567", "range 0.1-0.5 ok", "0.1-0.5", "E000123 done",
    "0.52 end",                                             # cut inside "10.52 end", whole in "other 0.52 end"
])
def test_b4_whole_token_quotes_are_accepted(bare, quote):
    seat_file(bare, "out.txt", OUT)
    stored = bare.post(fact(bare, "groups/A/seat-1/out.txt", [quote]))
    assert stored["evidence"]["quotes"] == [" ".join(unicodedata.normalize("NFC", quote).split())]


@pytest.mark.parametrize("quote", [
    "0.3100 (se",             # sign dropped
    "3100 (se 0.05)",         # integer part and decimal point dropped
    ".3100 (se",              # integer part dropped
    "p-value 1.25",           # exponent dropped
    "p-value 1.25e",          # exponent cut after the e
    "p-value 1.25e-",         # exponent cut after its sign
    "p-value 1.25e-0",        # last digit dropped
    "-07 score",              # the exponent read as a number
    "0.52\nname",             # leading digit dropped across a line break
    "score 10",               # decimals dropped
    "score 10.",              # decimals dropped after the point
    "score 10.5",             # last decimal dropped
    "234,567 rows",           # thousands group dropped
    "total 1,234",            # thousands group dropped at the end
    "-0.5 ok",                # the end of a range read as a negative number
    "aseline: -0.3100",       # starts inside a word
    "gain vs base",           # ends inside a word
    "000123 done",            # starts inside an id
    "E00012",                 # ends inside an id
])
def test_b4_quotes_cut_out_of_a_token_are_rejected(bare, quote):
    seat_file(bare, "out.txt", OUT)
    one_reason(bare, fact(bare, "groups/A/seat-1/out.txt", [quote]), "cut out of a longer number or word")


@pytest.mark.parametrize("quote", ["gain vs baseline: 0.3100", "p-value 1.25e-08", "score 10.53", "cafe resume 0.5"])
def test_b4_text_that_is_not_in_the_file_is_not_verbatim(bare, quote):
    seat_file(bare, "out.txt", OUT)
    one_reason(bare, fact(bare, "groups/A/seat-1/out.txt", [quote]), "quote is not verbatim")


def test_b4_an_nfd_file_matches_an_nfc_quote(bare):
    seat_file(bare, "nfd.txt", unicodedata.normalize("NFD", OUT))
    assert bare.post(fact(bare, "groups/A/seat-1/nfd.txt", ["café résumé 0.5"]))["evidence"]["quotes_verified"] is True
    one_reason(bare, fact(bare, "groups/A/seat-1/nfd.txt", ["cafe résumé 0.5"]), "quote is not verbatim")


def test_b4_quote_count_and_length_limits_are_unchanged(bare):
    seat_file(bare, "out.txt", OUT)
    one_reason(bare, fact(bare, "groups/A/seat-1/out.txt", ["10.52"]), "each quote must be 6-300 characters")
    assert rejected(bare, fact(bare, "groups/A/seat-1/out.txt", ["score 10.52"] * 9)) == ["at most 8 quotes"]


def test_b4_boundary_rules_directly(monkeypatch):
    hay = B._quote_form(OUT)
    assert B._quote_status(hay, "-0.3100") == "whole" and B._quote_status(hay, "0.3100") == "partial"
    assert B._quote_status(hay, "1.25e-07") == "whole" and B._quote_status(hay, "1.25") == "partial"
    assert B._quote_status(hay, "0.3101") == "absent"
    many = B._quote_form("x" + "10 " * 50)
    assert B._quote_status(many, "0 1") == "partial"
    monkeypatch.setattr(B, "QUOTE_OCCURRENCE_CAP", 10)
    assert B._quote_status(many, "0 1") == "unchecked"


@windows_only
def test_b2_a_junction_into_the_host_directory_is_refused(bare):
    import _winapi

    host_secret(bare)
    link = bare.paths.seat_dir("A.1") / "jx"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        _winapi.CreateJunction(str(bare.paths.host), str(link))
    except OSError:
        pytest.skip("this volume does not support directory junctions")
    assert (link / "token").read_text(encoding="utf-8").startswith("0123"), "the junction really leads into .host"
    assert rejected(bare, fact(bare, "groups/A/seat-1/jx/token", ["0123456789abcdef"])) == [B.ARTIFACT_PLACE]
    assert rejected(bare, fact(bare, "groups/A/seat-1/jx/absent.txt", ["0123456789abcdef"])) == [B.ARTIFACT_PLACE]


# ------------------------------------------------- B5 a result cites its author's own evaluation


def result_draft(rec: dict, author: str, **over) -> dict:
    draft = {"kind": "result", "author": author, "round": 1, "subtask": f"How does the candidate score ({words()})?",
             "result": f"Scored on the split; the ledger holds the numbers ({words()}).",
             "rationale": f"Scored as {rec['id']}.", "refs": [rec["id"]], "evidence": {"eval_id": rec["id"]}}
    draft.update(over)
    return draft


def test_b5_a_seat_posts_its_own_evaluation_as_a_result(bare):
    rec = bare.fake_eval(seat="B.1", split="selection", role="selection", score=0.4)
    stored = bare.post(result_draft(rec, "B.1"))
    assert stored["evidence"]["eval_id"] == rec["id"] and stored["evidence"]["score"] == 0.4


def test_b5_another_seat_cannot_post_that_evaluation_as_its_result(bare):
    rec = bare.fake_eval(seat="B.1", split="selection", role="selection", score=0.4)
    reason = one_reason(bare, result_draft(rec, "A.2"), "was requested by another seat")
    assert "cite" in reason and "B.1" not in reason, "the reason sends the author to the other seat's message without naming the seat"
    one_reason(bare, result_draft(rec, "B.10"), "was requested by another seat")
    one_reason(bare, result_draft(rec, "b.1"), "was requested by another seat")


def test_b5_other_kinds_may_still_rest_on_another_seats_evaluation(bare):
    rec = bare.fake_eval(seat="B.1", valid=False, score=None)
    stored = bare.post({"kind": "dead_end", "author": "A.2", "round": 1, "subtask": f"Does the variant run at all ({words()})?",
                        "result": f"No: the evaluation was invalid ({words()}).", "rationale": f"{rec['id']} is the failed run.",
                        "refs": [rec["id"]], "evidence": {"eval_id": rec["id"]}})
    assert stored["evidence"]["eval_id"] == rec["id"]


# ----------------------------------------------- B6 the rationale names references as whole tokens


def test_b6_a_reference_named_as_a_whole_token_is_accepted(bare):
    first = bare.method()["id"]
    rec = bare.fake_eval(seat="A.2")
    short = "E" + str(int(rec["id"][1:]))
    for rationale, refs in ((f"Builds on {first}.", [first]), (f"({first}) gives the helper; {rec['id']}: the run.", [first, rec["id"]]),
                            (f"See {short} for the run.", [short]), (f"See {rec['id']}, the run.", [short]), (f"{rec['id']}/{first}", [rec["id"], first])):
        stored = bare.post(conjecture(rationale=rationale, refs=refs))
        assert stored["refs"] == refs


def test_b6_an_id_inside_another_token_does_not_name_the_reference(bare):
    first = bare.method()["id"]
    rec = bare.fake_eval(seat="A.2")
    short = "E" + str(int(rec["id"][1:]))
    for rationale, refs in ((f"See S{short}0 for nothing in particular.", [short]), (f"See X{rec['id']} here.", [rec["id"]]),
                            (f"See {rec['id']}7 here.", [rec["id"]]), (f"Builds on {first}_old.", [first]), (f"Builds on {first}0.", [first]),
                            ("Builds on earlier work.", [first])):
        one_reason(bare, conjecture(rationale=rationale, refs=refs), "rationale must name reference")


# ----------------------------------------------------------------------- B7 supersedes


def refute(bare, target: str, author: str = "skeptic.leakage", lens: str = "leakage", **over) -> dict:
    """A reviewer's refutation with the demonstration the host now requires (an evaluation of its own)."""
    rec = bare.fake_eval(seat=author, score=0.2)
    return bare.verdict(target, "refuted", author=author, lens=lens, refs=[target, rec["id"]], evidence={"eval_id": rec["id"]},
                        rationale=f"Checked {target}; {rec['id']} is the corrected variant.", **over)


def host_refute(bare, target: str) -> dict:
    """The shape of the verdict ``verify_round`` posts when a re-execution fails."""
    return bare.verdict(target, "refuted", author="host.verify", lens="mechanical", decisive=True, channel="global",
                        result="Mechanical check failed: re-execution gave a different score: the result is not reproducible")


def test_b7_an_author_supersedes_its_own_message_with_evidence(bare):
    old = bare.method(author="A.1", topic=f"first solver {words()}")
    new = bare.method(author="A.1", topic=f"second solver {words()}", supersedes=[old["id"]])
    assert new["supersedes"] == [old["id"]]
    assert bare.status(old["id"]) == "superseded" and bare.status(new["id"]) == "unverified"


def test_b7_another_seat_cannot_supersede_a_verified_finalist(bare):
    rec = bare.fake_eval(seat="A.1", split="selection", role="selection")
    finalist = bare.post(result_draft(rec, "A.1"))
    bare.verdict(finalist["id"], "verified", author="host.verify", lens="mechanical")
    assert bare.status(finalist["id"]) == "verified"
    one_reason(bare, conjecture(author="B.2", supersedes=[finalist["id"]]), "cannot supersede another message")
    seat_file(bare, "acf.txt", ACF, seat="B.2")
    one_reason(bare, fact(bare, "groups/B/seat-2/acf.txt", ["lag 1: -0.0612"], author="B.2", supersedes=[finalist["id"]]),
               "can be superseded only by its own author")
    one_reason(bare, conjecture(author="A.1", supersedes=[finalist["id"]]), "cannot supersede another message")
    assert bare.status(finalist["id"]) == "verified", "the finalist is still in front of the gate"


def test_b7_a_refuted_message_stays_refuted_when_its_author_supersedes_it(bare):
    bad = bare.method(author="B.1", topic=f"leaky solver {words()}")
    host_refute(bare, bad["id"])
    assert bare.status(bad["id"]) == "refuted"
    question = {"kind": "question", "author": "B.1", "round": 1, "subtask": f"Anything at all ({words()})?", "supersedes": [bad["id"]]}
    one_reason(bare, question, "cannot supersede another message")
    bare.method(author="B.1", topic=f"repaired solver {words()}", supersedes=[bad["id"]])
    assert bare.status(bad["id"]) == "refuted", "the refutation and its penalty stand"

    other = bare.method(author="B.1", topic=f"another solver {words()}")
    refute(bare, other["id"])
    bare.method(author="B.1", topic=f"another repaired solver {words()}", supersedes=[other["id"]])
    assert bare.status(other["id"]) == "refuted", "a reviewer's unanswered refutation is not erased either"


def test_b7_supersedes_must_name_existing_messages_of_a_kind_that_can_be_superseded(bare):
    target = bare.method(author="A.1", topic=f"solver {words()}")
    verdict = bare.verdict(target["id"], "verified", author="skeptic.overfit", lens="overfit")
    reasons = rejected(bare, dict(conjecture(author="A.1"), kind="method", evidence={"artifact": target["evidence"]["artifact"]},
                                  supersedes=["M999999"]))
    assert len(reasons) == 1 and "supersedes unknown messages" in reasons[0]
    draft = {"kind": "method", "author": "skeptic.overfit", "round": 1, "subtask": f"Helper ({words()})", "result": f"A helper ({words()}).",
             "rationale": "x", "evidence": {"artifact": target["evidence"]["artifact"]}, "supersedes": [verdict["id"]]}
    one_reason(bare, draft, "is a verdict; a method cannot supersede it")


def test_b7_a_stored_supersession_by_someone_else_is_ignored_when_status_is_derived(bare):
    """A board written before the rule (or by another writer) must not lose a finalist either."""
    from swarmlab.util import append_record

    finalist = bare.method(author="A.1", topic=f"finalist solver {words()}")
    bare.verdict(finalist["id"], "verified", author="host.verify", lens="mechanical")
    for author, kind in (("B.2", "conjecture"), ("B.2", "fact"), ("A.1", "question")):
        append_record(bare.paths.msgs, "M", lambda rid: {
            "schema": "swarm-msg/1", "id": rid, "ts": "2026-01-01T00:00:00Z", "round": 1, "channel": "B", "author": author, "kind": kind,
            "subtask": "legacy", "result": "legacy", "rationale": "", "refs": [], "supersedes": [finalist["id"]]})
    assert bare.status(finalist["id"]) == "verified"


# ---------------------------------------------------------------- B8 verdicts and status


def test_b8_a_refutation_without_a_demonstration_is_rejected(bare):
    target = bare.method(author="A.1", topic=f"solver {words()}")["id"]
    opinion = {"kind": "verdict", "author": "skeptic.implementation", "round": 1, "target": target, "verdict": "refuted",
               "lens": "implementation", "subtask": f"Does {target} survive the implementation lens?",
               "result": "An opinion of forty characters or more, no experiment, no evidence attached.",
               "rationale": f"Checked {target}.", "refs": [target]}
    one_reason(bare, opinion, "must carry its demonstration")
    assert bare.status(target) == "unverified"

    out = seat_file(bare, "check.txt", "rerun with expanding window: dev score 0.21 (was 1.10)\n", seat="skeptic.implementation")
    relative = out.relative_to(bare.paths.root).as_posix()
    one_reason(bare, dict(opinion, evidence={"artifact": relative}), "must be quoted")
    one_reason(bare, dict(opinion, evidence={"artifact": relative, "quotes": ["dev score 0.2"]}), "cut out of a longer number")
    one_reason(bare, dict(opinion, evidence={"eval_id": "E000999"}), "is not in the evaluation ledger")
    stored = bare.post(dict(opinion, evidence={"artifact": relative, "quotes": ["dev score 0.21 (was 1.10)"]}))
    assert stored["evidence"]["quotes_verified"] is True and bare.status(target) == "refuted"


def test_b8_a_refutation_with_an_evaluation_is_accepted_but_not_with_the_targets_own(bare):
    rec = bare.fake_eval(seat="A.1", split="selection", role="selection")
    target = bare.post(result_draft(rec, "A.1"))["id"]
    own = {"kind": "verdict", "author": "skeptic.leakage", "round": 1, "target": target, "verdict": "refuted", "lens": "leakage",
           "subtask": f"Does {target} leak?", "result": "Says it fails and points at the evaluation the result itself rests on.",
           "rationale": f"Checked {target} against {rec['id']}.", "refs": [target, rec["id"]], "evidence": {"eval_id": rec["id"]}}
    one_reason(bare, own, "the one the target itself rests on")
    stored = refute(bare, target)
    assert stored["verdict"] == "refuted" and stored["evidence"]["eval_id"] != rec["id"]
    assert bare.status(target) == "refuted"


def test_b8_verified_and_inconclusive_verdicts_need_no_evidence_and_the_host_refutes_mechanically(bare):
    a = bare.method(author="A.1", topic=f"solver a {words()}")["id"]
    b = bare.method(author="A.1", topic=f"solver b {words()}")["id"]
    c = bare.method(author="A.1", topic=f"solver c {words()}")["id"]
    assert bare.verdict(a, "verified", author="skeptic.overfit", lens="overfit")["verdict"] == "verified"
    assert bare.verdict(b, "inconclusive", author="skeptic.overfit", lens="overfit")["verdict"] == "inconclusive"
    assert host_refute(bare, c)["decisive"] is True
    assert (bare.status(a), bare.status(b), bare.status(c)) == ("verified", "unverified", "refuted")


def test_b8_a_standing_refutation_is_not_outvoted(bare):
    rec = bare.fake_eval(seat="B.1", split="selection", role="selection")
    finalist = bare.post(result_draft(rec, "B.1"))["id"]
    bare.verdict(finalist, "verified", author="host.verify", lens="mechanical")
    assert bare.status(finalist) == "verified"
    refute(bare, finalist, "skeptic.leakage", "leakage")
    assert bare.status(finalist) == "contested"
    for lens in ("overfit", "implementation", "rationale", "robustness"):
        bare.verdict(finalist, "verified", author=f"skeptic.{lens}", lens=lens)
        assert bare.status(finalist) == "contested", f"a verified verdict from the {lens} lens must not outvote the refutation"
    # the same reviewer saying "verified" later, without withdrawing its refutation, changes nothing
    bare.verdict(finalist, "verified", author="skeptic.leakage", lens="leakage")
    assert bare.status(finalist) == "contested"


def test_b8_a_majority_of_refutations_does_not_settle_it_either(bare):
    target = bare.method(author="A.1", topic=f"solver {words()}")["id"]
    bare.verdict(target, "verified", author="skeptic.rationale", lens="rationale")
    refute(bare, target, "skeptic.leakage", "leakage")
    refute(bare, target, "skeptic.overfit", "overfit")
    assert bare.status(target) == "contested"


def test_b8_only_the_refuting_reviewer_or_the_host_lifts_a_refutation(bare):
    target = bare.method(author="A.1", topic=f"solver {words()}")["id"]
    bare.verdict(target, "verified", author="host.verify", lens="mechanical")
    first = refute(bare, target, "skeptic.leakage", "leakage")["id"]
    one_reason(bare, {"kind": "verdict", "author": "skeptic.overfit", "round": 1, "target": target, "verdict": "verified", "lens": "overfit",
                      "subtask": f"Does {target} hold up?", "result": "Nothing found.", "rationale": f"Review of {target}.",
                      "supersedes": [first]}, "only by its own author or by the host")
    assert bare.status(target) == "contested"
    bare.verdict(target, "verified", author="skeptic.leakage", lens="leakage", supersedes=[first],
                 result="Re-ran the future-perturbation test with the corrected harness: outputs up to t are unchanged; my refutation was wrong.")
    assert bare.status(target) == "verified", "the reviewer withdrew its own refutation"

    second = refute(bare, target, "skeptic.overfit", "overfit")["id"]
    assert bare.status(target) == "contested"
    bare.verdict(target, "inconclusive", author="host", lens="arbitration", supersedes=[second],
                 result="The cited evaluation scored a different candidate; the refutation is set aside.")
    assert bare.status(target) == "verified", "the host set the refutation aside"


def test_b8_a_decisive_host_refutation_is_final(bare):
    target = bare.method(author="A.1", topic=f"solver {words()}")["id"]
    decisive = host_refute(bare, target)["id"]
    for lens in ("overfit", "leakage", "rationale"):
        bare.verdict(target, "verified", author=f"skeptic.{lens}", lens=lens)
    assert bare.status(target) == "refuted"
    one_reason(bare, {"kind": "verdict", "author": "host.verify", "round": 1, "target": target, "verdict": "verified", "lens": "mechanical",
                      "subtask": f"Does {target} reproduce?", "result": "Second run matched.", "rationale": f"Re-execution of {target}.",
                      "supersedes": [decisive]}, "cannot be superseded")
    other = bare.method(author="A.1", topic=f"other solver {words()}")["id"]
    one_reason(bare, {"kind": "verdict", "author": "skeptic.overfit", "round": 1, "target": other, "verdict": "verified", "lens": "overfit",
                      "subtask": f"Does {other} hold up?", "result": "Nothing found.", "rationale": f"Review of {other}.",
                      "supersedes": [decisive]}, "only an earlier verdict on the same target")


def test_b8_derive_status_table():
    msg = {"id": "M000001", "kind": "result", "author": "A.1"}

    def v(n, verdict, author, **extra):
        return dict({"id": f"M{n:06d}", "kind": "verdict", "target": "M000001", "verdict": verdict, "author": author}, **extra)

    ver, ref, inc = (lambda n, a="skeptic.x", **e: v(n, "verified", a, **e)), (lambda n, a="skeptic.y", **e: v(n, "refuted", a, **e)), \
        (lambda n, a="skeptic.z", **e: v(n, "inconclusive", a, **e))
    assert B.derive_status(msg, []) == "unverified"
    assert B.derive_status({"kind": "conjecture"}, []) == "open"
    assert B.derive_status({"kind": "verdict"}, [ver(2)]) == "n/a"
    assert B.derive_status(msg, [inc(2)]) == "unverified"
    assert B.derive_status(msg, [ver(2)]) == "verified"
    assert B.derive_status(msg, [ref(2)]) == "refuted"
    assert B.derive_status(msg, [ver(2), ref(3)]) == "contested"
    assert B.derive_status(msg, [ref(2), ver(3), ver(4, "skeptic.w"), ver(5, "skeptic.v")]) == "contested"
    assert B.derive_status(msg, [ver(2), ref(3), ref(4, "skeptic.w")]) == "contested"
    assert B.derive_status(msg, [ver(2), ver(3, "skeptic.w"), ref(4, "host.verify", decisive=True)]) == "refuted"
    # precedence with supersession by the author
    assert B.derive_status(msg, [], superseded=True) == "superseded"
    assert B.derive_status(msg, [ver(2)], superseded=True) == "superseded"
    assert B.derive_status(msg, [ver(2), ref(3)], superseded=True) == "superseded"
    assert B.derive_status(msg, [ref(2)], superseded=True) == "refuted"
    assert B.derive_status(msg, [ver(2), ref(3, "host.verify", decisive=True)], superseded=True) == "refuted"
    # withdrawal: same author or host, later, by name
    assert B.derive_status(msg, [ver(2), ref(3), ver(4, "skeptic.y", supersedes=["M000003"])]) == "verified"
    assert B.derive_status(msg, [ver(2), ref(3), ver(4, "skeptic.q", supersedes=["M000003"])]) == "contested"
    assert B.derive_status(msg, [ver(2), ref(3), inc(4, "host", supersedes=["M000003"])]) == "verified"
    assert B.derive_status(msg, [ver(2, "skeptic.y", supersedes=["M000003"]), ref(3)]) == "contested", "an earlier verdict withdraws nothing"
    assert B.derive_status(msg, [ref(2, "host.verify", decisive=True), ver(3, "host.verify", supersedes=["M000002"])]) == "refuted"


def test_b8_a_withdrawn_verdict_is_marked_in_the_full_view(bare):
    target = bare.method(author="A.1", topic=f"solver {words()}")["id"]
    first = refute(bare, target, "skeptic.leakage", "leakage")["id"]
    second = bare.verdict(target, "inconclusive", author="skeptic.leakage", lens="leakage", supersedes=[first])["id"]
    view = bare.bb.read([target], "director", "r1direct")["messages"][0]
    assert [(x["id"], x.get("withdrawn", False)) for x in view["verdicts"]] == [(first, True), (second, False)]
    assert view["status"] == "unverified"


# -------------------------------------------------- B9 round numbers and the cost of a search


def reference_weights(msgs: list[dict], decay: float) -> dict[str, float]:
    """The definition, stepped round by round (the loop the blackboard used to run)."""
    by_id = {m["id"]: m for m in msgs}
    last = max(m["round"] for m in msgs)
    out = {}
    for target in msgs:
        citing = [m["round"] for m in msgs if m["kind"] != "verdict" and target["id"] in m["refs"] and m["id"] != target["id"]]
        if not citing:
            continue
        w = 0.0
        for r in range(by_id[target["id"]]["round"], last + 1):
            for _ in range(citing.count(r)):
                w += B.CITE_GAIN * (1.0 - w)
            if r < last:
                w *= decay
        out[target["id"]] = w
    return out


@pytest.mark.parametrize("decay", [0.9, 0.5, 1.0, 0.0])
def test_b9_weights_equal_the_round_by_round_definition(bare, decay):
    import random

    rng = random.Random(20261128)
    msgs = []
    for i in range(1, 61):
        refs = rng.sample([m["id"] for m in msgs], k=min(len(msgs), rng.randint(0, 4)))
        msgs.append({"id": f"M{i:06d}", "round": rng.randint(0, 3) + i // 6, "kind": rng.choice(["fact", "result", "verdict", "conjecture"]),
                     "refs": refs})
    rng.shuffle(msgs)  # round labels need not follow id order
    got = bare.bb.citation_weights(msgs, decay)
    want = reference_weights(msgs, decay)
    assert set(got) == set(want) and len(want) > 20
    for mid, w in want.items():
        assert got[mid] == pytest.approx(w, rel=1e-12, abs=1e-15), mid


def test_b9_a_huge_round_number_is_rejected_and_an_old_one_does_not_slow_search(bare):
    from swarmlab.util import append_record

    anchor = bare.post(conjecture(subtask="Anchor message for the round probe (aa bb cc dd ee ff)"))["id"]
    early = bare.post(conjecture(subtask="An earlier anchor for the round probe (gg hh ii jj kk ll)"))["id"]
    bare.post(conjecture(round=2, refs=[early], rationale=f"Builds on {early}."))
    one_reason(bare, conjecture(round=30_000_000, refs=[anchor], rationale=f"Builds on {anchor}."), "round must be a whole number")
    # a record from before the range rule, written straight into the store
    append_record(bare.paths.msgs, "M", lambda rid: {
        "schema": "swarm-msg/1", "id": rid, "ts": "2026-01-01T00:00:00Z", "round": 30_000_000, "channel": "A", "author": "A.2",
        "kind": "conjecture", "subtask": "A message whose round is a typo", "result": "cites the anchor", "rationale": f"Builds on {anchor}.",
        "refs": [anchor], "confidence": 0.5})
    started = time.perf_counter()
    hits = bare.bb.search("anchor round probe", include_open=True)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"search took {elapsed:.1f}s"
    assert {h["id"] for h in hits} >= {anchor, early}
    weights = bare.bb.citation_weights()
    assert weights[anchor] == pytest.approx(B.CITE_GAIN)      # cited in the latest round: no decay yet
    assert weights[early] == 0.0                              # cited 29,999,998 rounds ago


# ------------------------------------------------------------------------ B10 blind stage

CORR = "corr(a, y) = 0.806\ncorr(c, y) = -0.007\n"


def corr_fact(bare, author: str, round_no: int = 2, **over) -> dict:
    """The same finding, word for word, whoever posts it (each seat cites its own output file)."""
    path = seat_file(bare, "corr.txt", CORR, seat=author)
    draft = {"kind": "fact", "author": author, "round": round_no,
             "subtask": "Which of the three inputs a, b, c is correlated with the outcome y in the public training rows?",
             "result": "In the 500 training rows input a correlates 0.806 with y and input c correlates -0.007, so c carries almost nothing linearly.",
             "rationale": "Computed from the public training file; output saved in corr.txt.",
             "evidence": {"artifact": path.relative_to(bare.paths.root).as_posix(), "command": "python corr.py", "quotes": ["corr(a, y) = 0.806"]}}
    draft.update(over)
    return draft


def ids(hits) -> set[str]:
    return {h["id"] for h in hits}


QUERY = "which inputs correlate with the outcome"


def test_b10_is_exploring_seat_and_blind_round():
    for seat in ("A.1", "B.12", "AB.3", "G1.2", "I.7"):
        assert B.is_exploring_seat(seat), seat
    for other in ("scout.1", "skeptic.1", "skeptic.leakage", "director", "host", "host.verify", "consolidator", "replicator", "A", "A.x", "A.1.2", None, 5, ["A.1"]):
        assert not B.is_exploring_seat(other), other
    assert B.blind_round("r2e1") == 2 and B.blind_round("r12e1") == 12 and B.blind_round(" R3E1 ") == 3
    for stage in ("r2e2", "r2e3", "r2e10", "r2verify", "r2scout", "none", "", None, "e1", "r2e1x", 21):
        assert B.blind_round(stage) is None, stage


def test_b10_search_hides_same_round_peers_from_a_blind_seat(bare):
    peer = bare.post(corr_fact(bare, "B.1"))["id"]
    other_group = bare.post(fact(bare, seat_file(bare, "o.txt", CORR, seat="A.1").relative_to(bare.paths.root).as_posix(), ["corr(a, y) = 0.806"],
                                 author="A.1", round_no=2, subtask=f"Which inputs correlate with the outcome, second look ({words()})?"))["id"]
    earlier = bare.post(fact(bare, seat_file(bare, "e.txt", CORR, seat="B.1").relative_to(bare.paths.root).as_posix(), ["corr(c, y) = -0.007"],
                             author="B.1", round_no=1, subtask=f"Which inputs correlate with the outcome in round one ({words()})?"))["id"]
    mine = bare.post(fact(bare, seat_file(bare, "m.txt", CORR, seat="B.2").relative_to(bare.paths.root).as_posix(), ["corr(a, y) = 0.806"],
                          author="B.2", round_no=2, subtask=f"Which inputs correlate with the outcome, my own draft ({words()})?"))["id"]
    visible_roles = set()
    for author in ("scout.1", "director", "consolidator", "host", "skeptic.source-check"):
        f = seat_file(bare, "r.txt", CORR, seat=author).relative_to(bare.paths.root).as_posix()
        visible_roles.add(bare.post(fact(bare, f, ["corr(a, y) = 0.806"], author=author, round_no=2,
                                         subtask=f"Which inputs correlate with the outcome, per {author.split('.')[0]} ({words()})?"))["id"])

    blind = ids(bare.bb.search(QUERY, k=50, seat="B.2", stage="r2e1"))
    assert peer not in blind and other_group not in blind, "same-round findings of other seats are hidden"
    assert blind == {earlier, mine} | visible_roles

    everything = {peer, other_group, earlier, mine} | visible_roles
    assert ids(bare.bb.search(QUERY, k=50, seat="B.2", stage="r2e2")) == everything, "the exchange stage shows them"
    assert ids(bare.bb.search(QUERY, k=50, seat="B.2", stage="r3e1")) == everything, "a later round's blind stage shows earlier rounds"
    assert ids(bare.bb.search(QUERY, k=50, seat="director", stage="r2direct")) == everything
    assert ids(bare.bb.search("", k=50, seat="B.2", stage="r2e1")) == {earlier, mine} | visible_roles, "also without a query"
    # the form TOOLS.md gives for the exchange stage, used in the blind stage
    assert ids(bare.bb.search(QUERY, k=50, channel="B", rounds=[2], exclude_author="B.2", seat="B.2", stage="r2e1")) == set()

    from swarmlab.util import load_records
    shown = [r for r in load_records(bare.paths.reads, "R") if r["seat"] == "B.2" and r["stage"] == "r2e1"]
    assert shown and not any(peer in r["ids"] or other_group in r["ids"] for r in shown), "a hidden message is not logged as shown"


def test_b10_read_refuses_same_round_peers_in_the_blind_stage(bare):
    from swarmlab.util import load_records

    peer = bare.post(corr_fact(bare, "B.1"))["id"]
    scout = bare.post(fact(bare, seat_file(bare, "s.txt", CORR, seat="scout.1").relative_to(bare.paths.root).as_posix(), ["corr(a, y) = 0.806"],
                           author="scout.1", round_no=2))["id"]
    mine = bare.post(fact(bare, seat_file(bare, "m.txt", CORR, seat="B.2").relative_to(bare.paths.root).as_posix(), ["corr(a, y) = 0.806"],
                          author="B.2", round_no=2))["id"]
    with pytest.raises(SwarmError, match="blind draft stage") as info:
        bare.bb.read([scout, peer], "B.2", "r2e1", budget=12)
    assert info.value.details["not_readable_yet"] == [peer] and "corr" not in json.dumps(info.value.details)
    assert load_records(bare.paths.reads, "R") == [], "a refused read is neither logged nor charged"

    out = bare.bb.read([scout, mine], "B.2", "r2e1", budget=12)
    assert [m["id"] for m in out["messages"]] == [scout, mine] and out["reading_budget"]["used"] == 1
    later = bare.bb.read([peer], "B.2", "r2e2", budget=12)
    assert later["messages"][0]["id"] == peer and "0.806" in later["messages"][0]["result"]
    assert bare.bb.read([peer], "B.2", "r3e1", budget=12)["messages"][0]["id"] == peer
    assert bare.bb.read([peer], "B.1", "r2e1", budget=12)["messages"][0]["id"] == peer, "its author may read it"


def test_b10_an_independent_same_round_duplicate_is_stored_as_a_replication(bare):
    original = bare.post(corr_fact(bare, "B.1"))["id"]
    stored = bare.post(corr_fact(bare, "B.2"))
    assert stored["replicates"] == original and stored["author"] == "B.2"
    assert "_warnings" not in stored, "the reply says nothing about the other message"
    third = bare.post(corr_fact(bare, "A.1"))
    assert third["replicates"] == original, "a further independent copy points at the earliest message"
    view = bare.bb.read([stored["id"]], "director", "r2direct")["messages"][0]
    assert view["replicates"] == original


def test_b10_other_duplicates_are_rejected_as_before(bare):
    original = bare.post(corr_fact(bare, "B.1"))["id"]

    def duplicate_error(draft) -> SwarmError:
        before = n_messages(bare)
        with pytest.raises(SwarmError, match="duplicate of an existing message") as info:
            bare.post(draft)
        assert n_messages(bare) == before
        return info.value

    # its own author
    assert duplicate_error(corr_fact(bare, "B.1")).details["duplicate_of"] == original
    # a seat that was shown the header by a search
    assert original in ids(bare.bb.search(QUERY, seat="C.1", stage="r2e2"))
    err = duplicate_error(corr_fact(bare, "C.1"))
    assert err.details["duplicate_of"] == original and "0.806" in err.details["duplicate_result"]
    # a seat that read it in full
    bare.bb.read([original], "C.2", "r2e2", budget=12)
    assert duplicate_error(corr_fact(bare, "C.2")).details["duplicate_of"] == original
    # a later round: the message was visible all along
    assert duplicate_error(corr_fact(bare, "D.1", round_no=3)).details["duplicate_of"] == original
    # a role is not an exploring seat drafting blind
    assert duplicate_error(corr_fact(bare, "scout.1")).details["duplicate_of"] == original
    # contact with a replication, though not with the original, is contact with the finding
    copy = bare.post(corr_fact(bare, "B.2"))["id"]
    bare.bb.read([copy], "D.2", "r2e2", budget=12)
    assert duplicate_error(corr_fact(bare, "D.2")).details["duplicate_of"] == copy
    # allow_duplicate still bypasses the check, and records no replication
    forced = bare.post(corr_fact(bare, "C.1"), allow_duplicate=True)
    assert "replicates" not in forced


def test_b10_a_blind_seat_that_replicates_is_not_handed_the_peers_text(bare):
    """WORKFLOW-8 end to end: search in the blind stage, then post the same finding."""
    original = bare.post(corr_fact(bare, "B.1"))["id"]
    assert bare.bb.search(QUERY, seat="B.2", stage="r2e1") == []
    stored = bare.post(corr_fact(bare, "B.2"))
    assert stored["replicates"] == original


# ------------------------------------------------------------- B12 who asked a question


def test_b12_a_question_shows_its_author_and_other_kinds_do_not(bare):
    question = bare.post({"kind": "question", "author": "B.2", "round": 2,
                          "subtask": "Is the candidate allowed to import numpy inside predict, or only math?",
                          "result": "The interface file says numpy is available; proceeding with math only.", "rationale": "Brief unclear."})["id"]
    method = bare.method(author="B.2", topic="numpy helper import predict math candidate")["id"]
    guess = bare.post(conjecture(author="B.2", subtask=f"Is numpy import allowed inside predict ({words()})?"))["id"]

    headers = {h["id"]: h for h in bare.bb.search("numpy import predict", k=20, kinds=["question", "method", "conjecture"])}
    assert headers[question]["author"] == "B.2"
    assert "author" not in headers[method] and "author" not in headers[guess]
    only_questions = bare.bb.search("", kinds=["question"], include_open=True, k=30)
    assert [h["author"] for h in only_questions] == ["B.2"]

    views = {m["id"]: m for m in bare.bb.read([question, method, guess], "director", "r3direct")["messages"]}
    assert views[question]["author"] == "B.2"
    assert "author" not in views[method] and "author" not in views[guess]
    assert B.full_view(bare.bb.get(method), "unverified", [], [], show_author=True)["author"] == "B.2"


def test_b10_thread_withholds_same_round_peers_when_given_a_blind_stage(bare):
    peer = bare.post(corr_fact(bare, "B.1"))["id"]
    mine = bare.post(fact(bare, seat_file(bare, "m.txt", CORR, seat="B.2").relative_to(bare.paths.root).as_posix(), ["corr(a, y) = 0.806"],
                          author="B.2", round_no=2, refs=[peer], rationale=f"Extends {peer}."))["id"]
    full = bare.bb.thread(mine)
    assert [n["id"] for n in full["nodes"]] == [mine, peer] and "0.806" in full["nodes"][1]["result"], "unchanged without a stage"
    blind = bare.bb.thread(mine, seat="B.2", stage="r2e1")
    assert blind["nodes"][1] == {"id": peer, "withheld": "blind stage"} and blind["nodes"][0]["id"] == mine
    with pytest.raises(SwarmError, match="blind draft stage"):
        bare.bb.thread(peer, seat="B.2", stage="r2e1")
    assert bare.bb.thread(peer, seat="B.2", stage="r2e2")["nodes"][0]["id"] == peer


# ----------------------------------------------- cases added by the independent verification
#
# Each of these raised (OverflowError, ValueError, UnicodeEncodeError) or gave the wrong answer in the
# version of the package that was handed over for verification.


@pytest.mark.parametrize("round_value", [10 ** 400, -(10 ** 400), 10 ** 30])
def test_b1_a_round_of_hundreds_of_digits_is_a_plain_rejection(bare, round_value):
    one_reason(bare, conjecture(round=round_value), "round must be a whole number from 0 to 100000")


@pytest.mark.parametrize("confidence", [10 ** 400, -(10 ** 400), 0, 1, True, "0.5", float("nan"), 0.0, 1.0])
def test_b1_confidence_outside_the_open_interval_is_a_plain_rejection(bare, confidence):
    one_reason(bare, conjecture(confidence=confidence), "confidence must be a number strictly between 0 and 1")


def test_b1_ids_with_thousands_of_digits_are_plain_rejections(bare):
    long_id = "E" + "9" * 5000  # int() of this raises ValueError in Python 3.11+
    one_reason(bare, conjecture(rationale=f"see {long_id}"), "rationale is 5005 chars")
    one_reason(bare, conjecture(evidence={"eval_id": long_id}), "evidence.eval_id must be an evaluation id")
    one_reason(bare, conjecture(refs=["E" + "9" * 1999], rationale="x"), "unrecognised reference")
    one_reason(bare, conjecture(evidence={"eval_id": "E\u0661"}), "evidence.eval_id must be an evaluation id")  # ARABIC-INDIC ONE
    assert B._ids_named("E" + "9" * 1400 + " and E7 and M000012") == {("E", 7), ("M", 12)}


@pytest.mark.parametrize("field,value", [("subtask", "tails \ud800 probe"), ("tags", ["a\udfff"]), ("evidence", {"artifact": "\ud800/../.host/token"}),
                                         ("lineage", ["\ud800"]), ("variant", "\udc00")])
def test_b1_text_that_cannot_be_stored_is_rejected_before_anything_is_written(bare, field, value):
    events: list[dict] = []
    one_reason(bare, conjecture(**{field: value}), "not valid Unicode", audit=events.append)
    assert not list(bare.paths.msgs.iterdir()), "no record and no temporary file may be left behind"
    assert events == []


def test_b11_a_single_slash_file_url_is_read_the_same_way_as_a_reference_and_as_an_artifact(bare):
    path = seat_file(bare, "out.txt", "lag 1: -0.0612\n")
    url = "file:/" + path.as_posix().lstrip("/")  # file:/C:/... on Windows, file:/home/... elsewhere
    events: list[dict] = []
    stored = bare.post(fact(bare, url, ["lag 1: -0.0612"], refs=[url]), audit=events.append)
    assert stored["evidence"]["artifact"] == path.relative_to(bare.paths.root).as_posix() and stored["refs"] == [url]
    assert events == [], "a legitimate reference must not be reported to the audit log"


def test_b4_a_typeset_minus_is_a_sign_too(bare):
    path = seat_file(bare, "pretty.txt", "gain \u20130.3100 (se 0.05)\nloss \u22120.2500 x\n")  # en dash, minus sign
    rel = path.relative_to(bare.paths.root).as_posix()
    for cut in ("0.3100 (se 0.05)", "0.2500 x"):
        one_reason(bare, fact(bare, rel, [cut]), "cut out of a longer number or word")
    assert bare.post(fact(bare, rel, ["\u20130.3100 (se 0.05)", "loss \u22120.2500 x"]))["evidence"]["quotes_verified"] is True


def test_b8_only_host_ids_have_the_hosts_powers(bare):
    target = bare.method(author="A.1", topic=f"solver under review {words()}")["id"]
    refutation = refute(bare, target, author="skeptic.leakage")["id"]
    # "hostile.1" starts with the letters h-o-s-t; it is not the host
    reasons = rejected(bare, {"kind": "verdict", "author": "hostile.1", "round": 1, "target": target, "verdict": "verified", "lens": "x",
                              "subtask": f"Does {target} hold ({words()})?", "result": "It holds, says a seat whose id begins with host.",
                              "rationale": f"Re {target}.", "supersedes": [refutation]})
    assert any("superseded only by its own author or by the host" in r for r in reasons), reasons
    reasons = rejected(bare, {"kind": "verdict", "author": "hostile.1", "round": 1, "target": target, "verdict": "refuted", "lens": "x", "decisive": True,
                              "subtask": f"Does {target} hold ({words()})?", "result": "A long enough text that only a host mechanical check may rely on.",
                              "rationale": f"Re {target}."})
    assert any("must carry its demonstration" in r for r in reasons), reasons
    assert bare.status(target) == "refuted"
    # the same on stored records, however they got there
    r1 = {"id": "M000001", "kind": "verdict", "verdict": "refuted", "author": "skeptic.a"}
    for author, want in (("hostile.1", "contested"), ("hosts", "contested"), (None, "contested"), ("host", "verified"), ("host.verify", "verified"),
                         ("skeptic.a", "verified")):
        later = {"id": "M000002", "kind": "verdict", "verdict": "verified", "author": author, "supersedes": ["M000001"]}
        assert B.derive_status({"kind": "result"}, [r1, later]) == want, author
    nobody = [{"id": "M000001", "kind": "verdict", "verdict": "refuted"}, {"id": "M000002", "kind": "verdict", "verdict": "verified", "supersedes": ["M000001"]}]
    assert B.derive_status({"kind": "result"}, nobody) == "contested", "two verdicts without an author are not 'the same reviewer'"


def test_b9_a_stored_round_that_is_not_a_number_does_not_break_a_round_filter(bare):
    kept = bare.method(author="A.1", topic=f"round filter probe {words()}", round_no=3)["id"]
    for name, value in (("M000801", "abc"), ("M000802", None), ("M000803", [3]), ("M000804", 1e400)):
        (bare.paths.msgs / f"{name}.json").write_text(json.dumps({
            "schema": "swarm-msg/1", "id": name, "ts": "2026-01-01T00:00:00Z", "round": value, "channel": "A", "author": "A.1", "kind": "method",
            "subtask": "round filter probe legacy record", "result": "legacy", "rationale": "", "refs": [kept]}), encoding="utf-8")
    assert [h["id"] for h in bare.bb.search("", rounds=[3], k=20)] == [kept]
    assert {h["id"] for h in bare.bb.search("round filter probe", rounds=[0], k=20)} == {"M000801", "M000802", "M000803", "M000804"}


def test_b10_stage_ids_are_read_with_plain_digits(bare):
    assert B.blind_round("r2e01") == 2 and B.blind_round("r02e1") == 2 and B.blind_round("r2e10") is None
    assert B.blind_round("r\u0662e1") is None and B.blind_round("r" + "9" * 30 + "e1") is None
    assert not B.is_exploring_seat("A.\u0661")

