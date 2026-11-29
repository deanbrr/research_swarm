"""Render PDF pages to PNG, or list pages containing a keyword.
usage: python -I render.py <pdf> <outdir> find <word>   |   python -I render.py <pdf> <outdir> png <page0> [zoom] [rotate]"""
import sys
import fitz

pdf, outdir, mode = sys.argv[1], sys.argv[2], sys.argv[3]
doc = fitz.open(pdf)
if mode == "find":
    for i, p in enumerate(doc):
        t = p.get_text()
        if sys.argv[4].lower() in t.lower():
            print(i, len(t), len(p.get_images()))
else:
    i = int(sys.argv[4])
    zoom = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
    rot = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    m = fitz.Matrix(zoom, zoom).prerotate(rot)
    pix = doc[i].get_pixmap(matrix=m)
    out = "%s/%s_p%d.png" % (outdir, pdf.replace("\\", "/").split("/")[-1][:-4], i)
    pix.save(out)
    print(out, pix.width, pix.height)
