import sys
p=sys.argv[1]
s=open(p,encoding='utf-8').read()
R=[
('Tiers: A verified, B backed but unchecked, D open, X refuted. Scores are evaluator net Sharpe; dev se about 0.42; selection is coarse (bucket 0.8418, 355 days). "Slow" = partial adjustment a=0.25; R2 = rank of z(f01)+z(f03); "tilt" = 0.5 of the f05 rank book mixed in on f05 burst days. "Simulation" = a seat\'s own run on modified dev data, not an evaluator score.',
 'Tiers: A verified, B backed but unchecked. Scores: evaluator net Sharpe; dev se about 0.42; selection coarse (bucket 0.8418, 355 days). "Slow" = partial adjustment a=0.25; R2 = rank of z(f01)+z(f03); "tilt" = 0.5 of the f05 rank book on f05 burst days. "Simulation" = a seat\'s own run on modified dev data, not an evaluator score.'),
('- Panel complete; one common return factor; no autocorrelation; only correlated pair f03-f06; f09 mean drifts by third (M000001-M000003, M000008, M000009, B).\n',
 '- Panel complete; one common return factor; no autocorrelation; only correlated pair f03-f06 (M000001-M000003, B).\n'),
('- f00 slow book obtained independently by B.1 with identical dev score (M000114, B).\n',''),
('Round 1 construction: clip-2 over rank-linear, no smoothing, +0.1955 (t 2.38) on R2 (M000030); EMA 0.14 below partial adjustment at matched turnover (M000036); stress simulation of trailing-window rules (M000045, A; M000043, B).',
 'Round 1 construction: clip-2 over rank-linear, no smoothing, +0.1955 (t 2.38) on R2 (M000030); EMA 0.14 below partial adjustment at matched turnover (M000036).'),
('| M000100, M000086 | B | `0d3808b923ec`: slow f00 (null feature, rule fixed in advance) |','| M000100, M000086, M000114 | B | `0d3808b923ec`: slow f00 (null feature; dev score replicated by B.1) |'),
('''- `groups/B/seat-1/pa_R2_a0p25.py`, `pa_F01_a0p25.py`, `pa_R1_a0p25.py`: stateless partial adjustment (M000028, M000089, M000027).
- `groups/B/seat-1/paired_r2.py`, `sel_table.py`; `groups/B/seat-2/r2/analyze.py`: paired differences, window buckets (M000091, M000105, M000087).
- `groups/A/seat-1/ewr_h080.py`, `sim.py`, `sim_r2e2.py`: online EW-ridge; stress simulations (M000093, M000096, M000127).
- `groups/A/seat-2/r2_R1_k050.py`, `sim_r2.py`: self-calibrating tilt; detector stress (M000108, M000112).
- `groups/skeptic/seat-leakage_M000099/`, `seat-leakage_M000113/invariance.py`: invariance tests (M000148, M000149).''',
'''- `groups/B/seat-1/pa_R2_a0p25.py`: stateless partial adjustment (M000028).
- `groups/B/seat-1/paired_r2.py`, `groups/B/seat-2/r2/analyze.py`: paired differences, window buckets (M000091, M000087).
- `groups/A/seat-1/ewr_h080.py`, `sim.py`: online EW-ridge; stress simulations (M000093, M000096).
- `groups/A/seat-2/r2_R1_k050.py`, `sim_r2.py`: self-calibrating tilt; detector stress (M000108, M000112).
- `groups/skeptic/seat-leakage_M000113/invariance.py`: invariance test (M000149).'''),
('- Top-8/bottom-8: turnover gate violated on f03 (M000031). Inverse-volatility weights, beta removal, clip 3: within noise (M000032-M000034).',
 '- Top-8/bottom-8: turnover gate violated on f03 (M000031). Inverse-volatility weights, beta removal, clip 3: no gain beyond noise (M000032-M000034).'),
('- Director forecasts, round 2: 0.15 group A (M000084), 0.08 group B (M000085); round 1: 0.50, 0.35 (M000010, M000011).',
 '- Director forecasts, round 2: 0.15 group A (M000084), 0.08 group B (M000085).'),
]
for a,b in R:
    assert s.count(a)==1,a[:40]
    s=s.replace(a,b)
open(p,'w',encoding='utf-8',newline='\n').write(s)
import re
sec=re.split(r'\n## ',s)
for x in sec[1:]:
    print(x.split('\n')[0], sum(1 for l in x.split('\n') if l.startswith('- ')), sum(1 for l in x.split('\n') if l.startswith('| M')))
