import json
ART = "groups/skeptic/seat-challenge_A/challenge.txt"
CMD = "cd groups/skeptic/seat-challenge_A && uv run --with openpyxl --with numpy python -I challenge.py ../../A/seat-1/dl > challenge.txt"
L = [l.rstrip("\n") for l in open("challenge.txt", encoding="utf-8")]
def q(*subs):
    out = [l for l in L if all(s in l for s in subs)]
    assert len(out) == 1, (subs, len(out)); return out[0][:300].rsplit(" ", 1)[0] if len(out[0]) > 300 else out[0]
fact = {"kind": "fact", "author": "skeptic.challenge.A", "round": 1,
 "subtask": "How much of the drawdown reduction from a trend-following sleeve in a 60/40 portfolio would a plain T-bill sleeve of the same size have delivered, in the gross backtest and in the live fund basket?",
 "result": "Control missing from M000026, M000027 and M000029, run with seat A.1's code and data: replace the sleeve by 1-month T-bills. 20% sleeve, pro rata. Gross AQR TSMOM backtest 1985-May 2026: trend sleeve changes max drawdown by +10.1pp, a T-bill sleeve by +5.5pp, so +4.5pp is specific to trend. Live net fund basket Sep 2010-Sep 2026: trend +8.7pp, T-bills +4.1pp, trend-specific +4.5pp. By period in the backtest the trend sleeve cut the period's worst drawdown by LESS than T-bills in 1985-89 (-0.5pp), 1990-99 (-1.1pp) and 2010-19 (-1.0pp), and by more only in 2000-09 (+4.5pp, the Oct 2007-Feb 2009 episode) and 2020-26 (+5.1pp, the 2022 episode). Live basket: 2010-19 -0.9pp against T-bills; without 2022 the trend sleeve beats T-bills on drawdown by +0.4pp (+2.2pp against +1.9pp). Funded from stocks only in the backtest: trend +15.7pp, T-bills +10.9pp. At equal volatility (portfolio with 20% trend levered to the 60/40 volatility) the drawdown change is +6.4pp in the backtest and +5.8pp live. One live fund in A.1's own data covers 2008 (RYMFX, Mar 2007-Sep 2026): Sharpe change +0.006, drawdown change +7.2pp against +5.5pp for T-bills. Leave-one-fund-out on the 17-fund basket moves the Sharpe change at 20% only between +0.042 and +0.062. Monthly data, no costs, same caveats as the source messages.",
 "rationale": "Extends M000026 (backtest table), M000027 (live basket table) and M000029 (funding leg) with a T-bill-sleeve control, an equal-volatility comparison and basket composition checks. Computed by challenge.py, which imports a byte copy of groups/A/seat-1/combine.py and reads that seat's dl/ inputs.",
 "refs": ["M000026", "M000027", "M000029", "file:groups/skeptic/seat-challenge_A/challenge.py"],
 "evidence": {"artifact": ART, "command": CMD, "quotes": [
   q("CASH-CONTROL A1", "sleeve 20% funded prorata"), q("CASH-CONTROL B1", "sleeve 20% funded prorata"),
   q("PERIOD-CASH-CONTROL A1 1990-1999"), q("PERIOD-CASH-CONTROL A1 2010-2019"), q("B1 WITHOUT 2022"),
   q("CASH-CONTROL A1", "funded stocks"), q("EQUAL-VOL A1", "+20% trend"), q("EQUAL-VOL B1", "+20% trend")]},
 "tags": ["control", "cash sleeve", "drawdown", "de-risking", "red-team"]}
json.dump(fact, open("msgs/fact.json", "w"), indent=1)
v1 = {"kind": "verdict", "author": "skeptic.challenge.A", "round": 1, "target": "M000028", "verdict": "inconclusive", "lens": "challenge",
 "subtask": "Does the 0.100 Sharpe gap between the gross backtest and the live fund basket in M000028 measure fees and costs?",
 "result": "The numbers in M000028 reproduce, but the reading of the gap as 'a lower bound on fees and costs' does not follow from them. Backtest Sharpe 0.393 times the 0.732 correlation is 0.288, the Sharpe a zero-fee, zero-alpha fund with that correlation would show; the live basket has 0.292. Correlation below 1 therefore accounts for the whole gap (0.105 of 0.100, remainder -0.005), consistent with M000028's own regression alpha of 0.04%/yr. Over 2010-2026 the net funds kept pace with the gross backtest per unit of exposure, so the gap carries no information on fees; what settles it is a comparison of each fund's stated expense ratio and a gross series from the same managers. The 1985-2009 against 2010-2026 backtest split (1.411 against 0.402) is unaffected.",
 "rationale": "Checked M000028 against section C of my challenge.txt, computed from the same series.",
 "refs": ["M000028"], "evidence": {"artifact": ART, "command": CMD, "quotes": [q("GAP-DECOMP")]}}
json.dump(v1, open("msgs/v1.json", "w"), indent=1)
v2 = {"kind": "verdict", "author": "skeptic.challenge.A", "round": 1, "target": "M000029", "verdict": "inconclusive", "lens": "challenge",
 "subtask": "Is the funding-leg difference in M000029 (stocks +15.7pp against bonds +2.1pp of drawdown reduction) an effect of trend following?",
 "result": "The cells of M000029 reproduce, but most of the funding-leg difference is the effect of selling stocks, not of what is bought. In the gross backtest a 20% T-bill sleeve funded from stocks changes max drawdown by +10.9pp (trend sleeve +15.7pp) and one funded from bonds by -2.1pp (trend +2.1pp); the trend-specific part is +4.8pp and +4.2pp, nearly the same for both legs and for pro rata (+4.5pp). Live basket: trend-specific part +4.6pp, +4.5pp, +4.5pp. So the sign is robust and the trend-specific size does not depend on the funding leg; the apparent dependence is de-risking. Also 'two bond series' holds only for the 2010-2026 live record; the backtest rows use one bond series. Not settled: whether the +4.5pp survives outside the two episodes it comes from (Oct 2007-Feb 2009 and 2022).",
 "rationale": "Checked M000029 against the CASH-CONTROL lines of my challenge.txt, computed with the same code and data.",
 "refs": ["M000029"], "evidence": {"artifact": ART, "command": CMD, "quotes": [q("CASH-CONTROL A1", "funded stocks"), q("CASH-CONTROL A1", "funded bonds"), q("CASH-CONTROL B1", "funded stocks"), q("CASH-CONTROL B1", "funded bonds")]}}
json.dump(v2, open("msgs/v2.json", "w"), indent=1)
