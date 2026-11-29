import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
msgs = {
    "c1_claim1": {
        "kind": "conjecture", "author": "B.1", "round": 1,
        "subtask": "Owner claim 1: has the benefit of trend following largely disappeared since about 2010? Verdict of seat B.1 after the split and long-sample tests.",
        "result": "Supported in part, contradicted in part. SUPPORTED (my probability 0.85): the standalone net return of live trend/CTA indices after about 2009 is far below 2000-2009, at every split from 2008 to 2012 and with the sample run to 2025 (M000015); the SG Trend Index made 1.8% a year in the 2010s against 9.2% a year for Jan 2000-Mar 2009, and its Sharpe for 2010-2018 was 0.05 (M000016, M000010). 'Since 2010' is therefore not a choice of window, and the 2020-2025 recovery (6.9% a year, 3.19% a year without 2022) does not restore the earlier level. NOT SUPPORTED (my probability 0.2 that it is true): that the benefit has 'largely disappeared' as a portfolio matter or permanently. The index gained 27.35% in 2022 when a 60/40 mix lost 15.79% (M000016); the ten years to Dec 2025 still show 1.49 pts a year over T-bills; the 'before' period is ten years containing two equity bear markets; a long backtest has decades with net Sharpe as low as 0.13 (M000017), although the live 2010-2018 figure is below all of them. Untested here: in-portfolio statistics before and after 2010, and volatility-adjusted figures for the SG Trend Index by sub-period. The confidence field is for the joint statement 'standalone decline real and not a window artefact, AND drawdown protection not gone'.",
        "rationale": "M000015 is the split table for two CTA indices; M000016 the SG Trend period and derived figures including the 2022 exclusion; M000010 the published Sharpe of 0.05 for 2010-2018; M000017 the placement against a long-sample backtest. Judgement on top of those facts; not itself tested.",
        "refs": ["M000015", "M000016", "M000010", "M000017"],
        "confidence": 0.7,
        "tags": ["trend-following", "claim-1", "decline", "verdict"],
    },
    "c2_claim2": {
        "kind": "conjecture", "author": "B.1", "round": 1,
        "subtask": "Owner claim 2: is crowding the cause of the post-2010 decline in trend-following returns? Verdict of seat B.1 against rival explanations.",
        "result": "Crowding is not what the evidence supports; my probability that crowding is the main cause is 0.12. Prediction by prediction. (P2a) Returns should fall as strategy assets rise: one asset series rises to 2013 and peaks in 2022 (M000012), the other falls from 2008 (M000011); on the first the peak comes years after returns went flat, on the second assets fell while returns fell. Neither shows assets and returns moving against each other, and the series disagree (M000018). (P2b) The decline should be worst where trend followers are the largest share: one 2026 working paper finds it concentrated in equity-index and currency futures, the deepest markets, and absent in yields and most commodities (M000013). (P2c) Trend should convert a given market move into less profit: one 2020 paper finds that conversion unchanged through 2018 and attributes the shortfall to smaller moves (M000010); the 2026 paper finds fast signals did break after 2008 but with costs removed, which impact from crowding would not produce (M000013). (P2d) No regulator or central-bank data on trend-follower positions was found (M000018). Rivals: smaller market moves has direct support from one source to 2018 (M000010); near-zero cash rates explain part of the total-return gap (bills paid 2.18% a year in the ten years to Dec 2025 against 3.67% for the index, M000016), not sized for the 2010s here; fee drag alone is not enough since gross backtests also weakened (M000013); sampling variation was the 2014 reading (M000014) and is harder to hold after 16 years; a market-structure break in fast signals is a fifth candidate (M000013). Every study cited is by trend managers or their staff, who have an interest in 'not crowded'. No official-sector source confirms or contradicts them.",
        "rationale": "M000010 (AQR 2020: market moves, efficacy unchanged), M000011 and M000012 (the two asset series), M000013 (2026 working paper rejecting capacity, heterogeneity by market and speed), M000014 (2014 two-century study), M000016 (index against T-bills), M000018 (data that could not be obtained). Judgement on top of those sources; no test of my own on positions.",
        "refs": ["M000010", "M000011", "M000012", "M000013", "M000014", "M000016", "M000018"],
        "confidence": 0.12,
        "tags": ["trend-following", "claim-2", "crowding", "verdict"],
    },
}
for k, v in msgs.items():
    for f, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
        assert len(v[f]) <= lim, (k, f, len(v[f]))
    json.dump(v, open(os.path.join(HERE, f"msg_{k}.json"), "w", encoding="utf-8"), ensure_ascii=True, indent=1)
    print(k, len(v["result"]))
