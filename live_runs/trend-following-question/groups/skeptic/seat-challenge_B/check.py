# skeptic.challenge.B round 1: checks on group B's report. Inputs are figures printed in
# groups/B/seat-1/splits.txt (re-run identical, see splits_rerun.txt) and pages saved in dl/.
ag = {2018:-5.05, 2019:3.05, 2022:4.16, 2023:3.77}          # AG CTA Index, from splits.txt
sg = {2019:9.23, 2022:27.35, 2023:-4.17}                     # SG Trend: 2019 Hedgeweek (dl/hw2019.txt); 2022, 2023 MoneyScience
print("CHECK 1 (finding 1, M000015): is the AutumnGold AG CTA Index a trend index?")
for y in (2019, 2022, 2023):
    print(f"  year {y}: AG CTA Index {ag[y]:+.2f}% against SG Trend Index {sg[y]:+.2f}% ; difference {sg[y]-ag[y]:+.2f} pts")
ann = [55.14,21.84,11.42,29.56,7.33,26.87,26.90,22.97,20.28,8.81,19.66,10.26,19.75,16.24,9.31,8.52,9.93,15.85,18.82,3.43,9.88]
print(f"  AG CTA Index calendar years 1990-2010: negative years {sum(1 for a in ann if a<0)} of {len(ann)}; lowest year {min(ann):+.2f}%")
print(f"  SG Trend gap, published period figures: 9.2% (Jan 2000-Mar 2009) minus 1.8% (2010-2019) = {9.2-1.8:.2f} pts; minus 3.67% (2010-2025, derived by B.1) = {9.2-3.67:.2f} pts")
print("  AG CTA Index gap at the 2010 split, from splits.txt: 11.66 pts to 2019 and 10.29 pts to 2025")
print(f"  ratio of SG Trend gap to AG CTA gap: to 2019 {(9.2-1.8)/11.66:.2f} ; to 2025 {(9.2-3.67)/10.29:.2f}")
print()
print("CHECK 2 (finding 3, M000017): how far does the live 0.05 depend on the window ending Dec 2018?")
print("  ASSUMPTIONS (mine, not from a source): SG Trend volatility 10% to 13% a year; 3-month T-bill return in 2019 about 2.1%.")
for vol in (10.0, 13.0):
    ex9 = 0.05*vol; ex10 = (9*ex9 + (9.23-2.1))/10
    print(f"  vol {vol:.0f}%: mean excess 2010-2018 = {ex9:.2f} pts; adding 2019 (+9.23%) gives 2010-2019 mean excess {ex10:.2f} pts, Sharpe about {ex10/vol:.2f}")
print("  lowest decade of the Hurst backtest: 0.13 (1910-1919). Backtest 2000-2013 net Sharpe 0.62; live SG Trend 2000-2018 Sharpe 0.28 (Babu footnote 2).")
print()
print("CHECK 3 (finding 2, M000016): arithmetic and the cases not reported")
c = 1.49/1.2735
print(f"  2020-2025 excluding 2022: (1.490/1.2735)^(1/5)-1 = {(c**0.2-1)*100:.2f}% a year (B.1: 3.19%)")
print(f"  2010-2025: (1.018^10 * 1.490)^(1/16)-1 = {((1.018**10*1.49)**(1/16)-1)*100:.2f}% a year (B.1: 3.67%)")
print("  equity falls after 2010 named in B.1's own notebook (P1d: 2018 Q4, 2020 Q1, 2022): only 2022 is in the report.")
print("  public figures found for the other two: SG Trend +2.1% in Q1 2020 (dl/iasg.txt); Oct and Nov 2018 'challenging', Dec 2018 +0.94%, 2018 the worst year on record (dl/hw2018.txt)")
print("  SG Trend own drawdowns since 2010: -19.7% from 13 Apr 2015 to 31 Dec 2018 (Babu footnote 2); 20.4% since 2020 (Aussie Turtles page saved by B.1)")
