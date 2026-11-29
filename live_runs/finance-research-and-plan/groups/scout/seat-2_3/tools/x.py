import sys, os
from pypdf import PdfReader
src, dst = sys.argv[1], sys.argv[2]
r = PdfReader(src)
with open(dst, "w", encoding="utf-8") as f:
    for i, p in enumerate(r.pages):
        try: t = p.extract_text() or ""
        except Exception as e: t = "[ERR %s]" % e
        f.write("\n\n=====PAGE %d=====\n" % (i+1)); f.write(t)
print(dst, len(r.pages))
