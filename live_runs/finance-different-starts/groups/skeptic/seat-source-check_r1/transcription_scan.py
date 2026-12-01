"""skeptic.source-check.r1: mechanical transcription scan.

For every number written in the `result` text of M000003 .. M000008, look for a number in the message's
own artifact that rounds to it at the precision the message gives (also as a percentage and as an
absolute value). A number with no match is listed: it is either derived (a ratio, a count, a rounded
combination), taken from another artifact, or a transcription error; each is resolved by hand in NOTEBOOK.md.

Regenerate (from the run directory):
  uv run --no-project --python 3.12 python -I groups/skeptic/seat-source-check_r1/transcription_scan.py
Output: groups/skeptic/seat-source-check_r1/transcription_scan.txt
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "transcription_scan.txt")
NUM = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?(?![A-Za-z0-9_])|(?<=[=:(\[ ])[-+]?\d+(?:\.\d+)?(?=x\b|%|d\b)")
lines = []


def P(s=""):
    lines.append(s)
    print(s, flush=True)


def tokens(text):
    out = []
    for m in NUM.finditer(text):
        s = m.group(0).replace(",", "")
        try:
            v = float(s)
        except ValueError:
            continue
        mant = s.lower().split("e")[0]
        dec = len(mant.split(".")[1]) if "." in mant else 0
        out.append((m.group(0), v, dec, m.start()))
    return out


def all_numbers(text):
    vals = set()
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", text):
        try:
            vals.add(float(m.group(0)))
        except ValueError:
            pass
    return vals


def close(a, b, dec):
    # does b round to a at `dec` decimals (allowing the half-way case either way)?
    return abs(a - b) <= 0.5 * 10 ** (-dec) + 1e-12


with open(os.path.join(HERE, "msgs.json"), encoding="utf-8") as fh:
    MSGS = {m["id"]: m for m in json.load(fh)["messages"]}

for mid in sorted(MSGS):
    m = MSGS[mid]
    with open(os.path.join(RUN, m["evidence"]["artifact"]), encoding="utf-8") as fh:
        art = fh.read()
    nums = all_numbers(art)
    absn = {abs(x) for x in nums}
    toks = tokens(m["result"])
    missing = []
    for raw, v, dec, pos in toks:
        ok = any(close(v, x, dec) for x in nums) or any(close(abs(v), x, dec) for x in absn)
        if not ok:
            ok = any(close(v, 100 * x, dec) for x in nums) or any(close(abs(v), 100 * x, dec) for x in absn)   # percentages
        if not ok:
            ok = any(close(v, 1e4 * x, dec) for x in nums)                                                      # fractions given as bp
        if not ok:
            ctx = m["result"][max(0, pos - 38):pos + len(raw) + 22].replace("\n", " ")
            missing.append((raw, ctx))
    P(f"{mid} ({os.path.basename(m['evidence']['artifact'])}): numbers in the result text: {len(toks)}; with a match in the artifact: {len(toks) - len(missing)}; without: {len(missing)}")
    for raw, ctx in missing:
        P(f"   no match for {raw!r} in: ...{ctx}...")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
