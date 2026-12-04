s = open("audit2.py", encoding="utf-8").read()
old = "    se = np.sqrt(np.diag(np.linalg.inv(H)))\n    return b, se, -nll(b)"
new = "    se = np.sqrt(np.abs(np.diag(np.linalg.pinv(H))))\n    return b, se, -nll(b)"
assert old in s
s = s.replace(old, new, 1)
open("audit2.py", "w", encoding="utf-8", newline=chr(10)).write(s)
print("patched")
