import sys, openpyxl, hashlib
p = sys.argv[1]
print("sha256", hashlib.sha256(open(p,'rb').read()).hexdigest())
wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
for ws in wb.worksheets:
    rows = list(ws.iter_rows(values_only=True))
    print("SHEET", ws.title, len(rows))
    data = [r for r in rows if r and hasattr(r[0], 'year')]
    for r in rows[:22]:
        if any(c is not None for c in r): print("  ", [c for c in r if c is not None])
    if data:
        print("  first", data[0][:6]); print("  last", data[-1][:6]); print("  n", len(data))
        full = [r for r in data if r[1] is not None]
        print("  n nonnull col1", len(full), full[0][0], full[-1][0])
