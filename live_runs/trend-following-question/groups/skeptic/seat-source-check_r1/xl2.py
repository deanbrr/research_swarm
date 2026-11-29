import sys, openpyxl, re
wb = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)
for name in ["Definitions","Data Sources","Disclosures"]:
    for r in wb[name].iter_rows(values_only=True):
        for c in r:
            if isinstance(c,str):
                for s in re.split(r'(?<=[.])\s+', c):
                    if re.search(r'cost|fee|gross|net of|hypothetical|backtest', s, re.I): print(name, '|', s[:300].encode('ascii','replace').decode())
