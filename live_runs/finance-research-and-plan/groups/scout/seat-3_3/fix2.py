import io
p='mk_posts.py'
s=io.open(p,encoding='utf-8').read()
a="Their words: 'robustness comes at the expense of \"\n  \"nominal performance'; the design is worst-case optimal, not SINR-optimal. "
assert a in s
s=s.replace(a,"The design is worst-case optimal, not SINR-optimal. ")
io.open(p,'w',encoding='utf-8').write(s)
