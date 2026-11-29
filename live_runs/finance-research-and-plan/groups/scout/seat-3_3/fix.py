import io,sys
p=sys.argv[1]
s=io.open(p,encoding='utf-8').read()
reps=[
("deterministic-style RMSE 9% and 8% below the two best bias-corrected members;","deterministic-style RMSE 9% and 8% below the mean of the raw ensemble and the mean of the bias-corrected ensemble;"),
("(attributed to Cox, Zeskind, Owen 1987); the tutorial's own","(the tutorial's reference [53]); the tutorial's own"),
("come from scenarios with interference 20+ dB above noise, where a wrong \"\n  \"direction is actively nulled;","come from scenarios where the wanted signal is 20 dB above noise per channel and sits in the covariance, so a wrong \"\n  \"direction is actively nulled;"),
("optimal memory is longer (the bound's dependence on the gap is 1/gap^2-type), so these windows are a \"\n  \"LOWER guide;","optimal memory should be longer, so I read these windows as a LOWER guide (my condition, not a result of the paper);"),
("(EURECOM; IEEE ICASSP-era conference paper, c. 2004)","(EURECOM publication 1474, conference paper, c. 2004; date not printed in the text I read)"),
]
for a,b in reps:
    if a not in s: print("MISSING:",a[:50])
    s=s.replace(a,b)
io.open(p,'w',encoding='utf-8').write(s)
