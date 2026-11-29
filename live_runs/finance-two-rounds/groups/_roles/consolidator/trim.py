import sys,re
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
reps=[
("Tiers: A = evaluator-scored, host-reproduced, not refuted; B = backed by an existing artifact or evaluation, not independently checked; C = quoted external source; D = conjecture/question; X = refuted. Scores are net annualised Sharpe from the evaluator. Dev = days 0-1499 (se about 0.42). Selection = days 1505-1859, coarse: bucket step 0.8418, 355-day se about 0.84.",
 "Tiers as in the consolidator role card (A verified, B unverified but backed). Scores are evaluator net Sharpe. Dev se about 0.42. Selection is coarse: bucket step 0.8418, se about 0.84."),
("- Panel is complete, no NaN; features stored at half precision (M000001, B). Returns: one common factor (22.4%), no autocorrelation, no volatility clustering (M000002, B). Features not cross-sectionally standardised; f09 is mostly market-wide; only correlated pair is f03-f06 (+0.68); f04 and f05 serially independent (M000003, B).",
 "- Panel complete, no NaN (M000001, B). Returns: one common factor (22.4%), no autocorrelation or volatility clustering (M000002, B). Features not cross-sectionally standardised; f09 mostly market-wide; only correlated pair f03-f06 (+0.68); f04, f05 serially independent (M000003, B)."),
("- `groups/scout/seat-1/recon1.py`, `recon2.py`, `recon3.py`: dev data reconnaissance (M000001-M000009).\n",""),
(" Both verdicts state that the dev-to-selection gap and the choice of constants on dev are outside the lens."," Both verdicts state that the dev-to-selection gap is outside the lens."),
("- UNTESTED (no confidence stated): a stale-feature-row control for the adaptive rule (M000042).\n",""),
]
for a,b in reps:
    assert a in s, a[:40]
    s=s.replace(a,b)
s=s.replace("- UNTESTED (no confidence stated):","- UNTESTED:")
s=s.replace("Items declared untested inside evidence messages:","Items declared untested inside evidence messages (no confidence stated by their authors):")
open(p,'w',encoding='utf-8').write(s)
