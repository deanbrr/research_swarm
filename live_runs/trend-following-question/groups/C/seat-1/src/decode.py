"""Decode the shifted-font table text of a pdftotext extraction (glyph codes offset by -29).
usage: python -I decode.py <in.txt> <first_line> <last_line>"""
import sys

raw = open(sys.argv[1], "rb").read().split(b"\n")
a, b = int(sys.argv[2]), int(sys.argv[3])
for i in range(a - 1, min(b, len(raw))):
    line = raw[i]
    out = []
    for c in line:
        if c in (32, 13, 12):
            out.append(" " if c == 32 else "")
        elif c + 29 < 127:
            out.append(chr(c + 29))
        else:
            out.append("<%d>" % c)
    print("%4d %s" % (i + 1, "".join(out).rstrip()))
