import sys, fitz
doc = fitz.open(sys.argv[1])
for i, p in enumerate(doc):
    if "Average Return Three-Month" in p.get_text():
        p.get_pixmap(dpi=130).save(sys.argv[2] + f"/harvey_ex5_p{i+1}.png"); print("page", i+1)
