"""Seat B.1: build the fact message about the what-if table, copying the quoted lines verbatim from the artifact."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
lines = (HERE / "out" / "sizing_whatif.txt").read_text(encoding="utf-8").splitlines()


def pick(prefix):
    hits = [l for l in lines if l.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0].strip()


quotes = [
    pick("unshifted:"),
    pick("0.50  1.00"),
    pick("1.50  1.00"),
    pick("1.00  0.50"),
    pick("1.00  0.25"),
    pick("break-even at kc = 1"),
    pick("third2:"),
    pick("block6"),
]
msg = {
    "kind": "fact",
    "author": "B.1",
    "round": 1,
    "subtask": "How much does the dev sizing gain of group B's two-level book (ordinary days at gross 0.7, f05 burst days at gross 1) depend on the carrier and the burst leg keeping their dev returns out of sample, and when does it turn into a loss?",
    "result": "What-if arithmetic on the evaluator's daily net series of the merged forecast at gross 1 (E000063) and as a two-level 0.7 book (E000065). No new evaluation: the Sharpe ratios of shifted series are hypothetical, not scores. The mean of each kind of day is shifted as if the carrier earned kc times and the burst leg kb times its dev gross return (carrier 9.52 bp per unit of gross on the 1416 ordinary days, burst leg 60.3 bp on the 84 burst days); each day's deviation from its mean, the costs and the trips stay as measured. Gain of the two-level book over gross 1: dev itself +5.33%; carrier at 1.5, 0.75, 0.5, 0.25 of its dev return with the burst leg unchanged: +2.1%, +8.6%, +14.9%, +31.9%; burst leg at 0.75, 0.5, 0.25, 0 of its dev return with the carrier unchanged: +4.2%, +1.8%, -2.2%, -8.2%; both at 0.5: +8.0%. Break-even: with the carrier at dev strength the two-level book stops beating gross 1 when the burst leg earns less than 0.375 of its dev gross return (22.6 bp of 60.3). The sizing is therefore a bet on the burst leg against the carrier: it gains more if the carrier fades, and it loses only if f05's burst relation loses more than about five eighths of its size while the carrier keeps all of its own. The same dose-response is visible inside dev: by third, the days that are neither burst days nor days after one earned +7.10, +10.30, +6.95 bp net at gross 1, and the two-level book's gain was +6.2%, +3.4%, +6.9%: smallest where the carrier earned most. In the last 250 dev days, the block next to the held-out data, those days earned +3.46 bp, against +6.95 to +12.54 bp in the five blocks before, while the 20 burst days earned +38.6 bp: the carrier was at about 0.43 of its dev average (+8.12 bp) there. Not checked: any held-out data. A shift of the means is the only change considered: no change in volatility, in the number of burst days (84 on dev, 5.6% of days) or in the cost of the trips.",
    "rationale": "Computed by groups/B/seat-1/scratch/whatif.py from the daily series the evaluator returned for E000063 (M000073) and E000065 (M000074), both this seat's evaluations. M000010 is the conjecture whose sizing this is; M000077 gives the measured optimum. M000007 and M000006 are the scout's reports that f03 and f07*f10 weaken in the last 250 dev days, which the last quote shows in this book's own returns.",
    "refs": ["E000063", "E000065", "M000073", "M000074", "M000077", "M000010", "M000007", "M000006"],
    "evidence": {
        "artifact": "groups/B/seat-1/out/sizing_whatif.txt",
        "command": "from the run directory, after E000063 and E000065 exist: uv run --no-project --with numpy python groups/B/seat-1/scratch/whatif.py",
        "quotes": quotes,
    },
    "tags": ["sizing", "two-level", "sensitivity", "burst-days", "carrier-decay", "red-team", "M000010", "f01-free"],
}
out = HERE / "msgs" / "r2_m7_whatif_fact.json"
out.write_text(json.dumps(msg, indent=2), encoding="utf-8")
print("wrote", out.name)
for q in quotes:
    print(len(q), "|", q)
