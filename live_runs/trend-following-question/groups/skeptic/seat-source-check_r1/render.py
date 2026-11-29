import sys, fitz
pdf, out = sys.argv[1], sys.argv[2]
d = fitz.open(pdf)
print(len(d))
for p in sys.argv[3:]:
    i = int(p)
    d[i].get_pixmap(dpi=110).save(f"{out}/hurst_p{i+1}.png")
