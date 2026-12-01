"""Builds the two round-1 charter messages (JSON) for `swarm bb post`. Writes next to this file.

Run:  uv run --no-project --python 3.12 python -I groups/_roles/director/build_charter_msgs.py
It reads nothing but its own text and prints the length of every limited field.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMITS = {"subtask": 300, "result": 2400, "rationale": 1500}

A = {
    "kind": "charter",
    "author": "director",
    "round": 1,
    "channel": "A",
    "subtask": (
        "Round 1 charter, group A: what does a conventional book on f01 (rank or z-score, smoothed in time, "
        "gross 1) earn after costs next to the incumbent, and does it survive lag, cost and sub-period tests?"
    ),
    "result": (
        "GROUP A, round 1, 2 seats, status new. Full text: groups/A/charter-r1.md.\n"
        "APPROACH FAMILY: conventional cross-sectional book: one slow signal turned into dollar-neutral weights by "
        "rank or z-score, smoothed in time, gross 1 every day (the incumbent's construction, changed one axis at a time).\n"
        "VARIANT: the full problem on one share of the features, f01 and the incumbent's f03. No burst-day leg, no "
        "interaction term.\n"
        "INFORMATION SHARE: f01 (M000004 strength, horizon, linearity; M000003 persistence and smoothing; M000007 "
        "stability) and the incumbent's code. Not in this share: f05's burst days and the f07*f10 product, which are "
        "group B's (one control evaluation at most, no candidate built on them).\n"
        "DOES WITHOUT: nothing. This group holds the round's most attractive lead, f01; group B does without it.\n"
        "SEAT A.1, time axis: keep the incumbent's rank construction, put f01 in place of f03, then a causal per-asset "
        "EMA before ranking; find the range of half-lives over which dev net Sharpe is flat and bring the simplest book "
        "in its middle. Red team: one more day of lag should cost about 8% of the IC, not nothing and not everything; "
        "the half-life must not flip between 1x and 2x cost; the advantage must hold in each third.\n"
        "SEAT A.2, cross-section axis: forecast in return units with slopes estimated inside positions() from history, "
        "weights proportional to forecast over variance; what rank against z-score against volatility scaling is worth "
        "with no smoothing, and whether f03 earns a place when its weight is learned from trailing data. Red team: "
        "gains that are turnover in disguise (compare at 2x cost), a learned weight that chases noise (thirds), leakage "
        "through the estimate.\n"
        "SUCCESS: at most one finalist per seat on selection, inside both hard limits, ahead of the incumbent in each "
        "third and at 2x cost, selection bit true; plus posted answers on the half-life plateau and on shape at equal "
        "turnover.\n"
        "STOP WHEN: a change's paired gain (sharpe_diff_test) is under one standard error; dead_end if the advantage "
        "is gone at 2x cost, sits in one third, or fails the lag test.\n"
        "FORECAST: 0.50 that a finalist of this group is not refuted, keeps the limits and is released by the gate "
        "this round. LONG SHOT: no."
    ),
    "rationale": (
        "M000004 contributes the lead itself (f01: mean daily IC +0.058, slope +10.8 bp per unit, stable by third) and "
        "the linear, volatility-proportional form that A.2 tests. M000003 contributes f01's persistence and the EMA "
        "table behind A.1's question. M000007 contributes the late weakness of f03 behind A.2's learned weight. "
        "M000008 contributes the alignment and in-sample cautions behind the red-team tests. M000002 contributes the "
        "volatility and factor structure A.2 uses. Different starts: f01 is the round's most attractive lead and is "
        "written into this charter only; group B does without it, and this group leaves group B's two leads alone. "
        "The file is the full charter with both briefs."
    ),
    "refs": ["M000004", "M000003", "M000007", "M000008", "M000002", "file:groups/A/charter-r1.md"],
    "evidence": {"artifact": "groups/A/charter-r1.md"},
    "tags": ["charter", "round-1", "f01", "smoothing", "rank", "z-score", "volatility-scaling", "holds-the-lead"],
}

B = {
    "kind": "charter",
    "author": "director",
    "round": 1,
    "channel": "B",
    "subtask": (
        "Round 1 charter, group B (long shot): do day-level sizing (M000010) and a no-trade band (M000011) beat "
        "daily gross-1 scaling and EMA smoothing on one forecast, tested without f01?"
    ),
    "result": (
        "GROUP B, round 1, 2 seats, status new, LONG SHOT from conjectures M000010 and M000011. Full text: "
        "groups/B/charter-r1.md.\n"
        "APPROACH FAMILY: book construction derived from the objective and the cost model: exposure sized by the day's "
        "forecast and never renormalised to gross 1 (M000010), and a per-asset no-trade band in place of smoothing "
        "(M000011), each a paired comparison on one forecast.\n"
        "VARIANT: stepping stone: the same forecast under two constructions, on a forecast without f01 (f05 on burst "
        "days over a slow carrier).\n"
        "INFORMATION SHARE: f05's burst days (M000005), the f07*f10 product (M000006), the two conjectures and the "
        "synthesist's solver, the incumbent's f03 as a carrier.\n"
        "DOES WITHOUT: f01, the feature the scout ranked first on dev, in any form, for the whole round. One control "
        "evaluation allowed; no candidate built on it, none containing it brought to selection. Past-return signals "
        "are f01 by another route (M000002) and are left out too.\n"
        "SEAT B.1, M000010: write down what m/(v + m^2) predicts for the forecast used; first test = two dev "
        "evaluations on one forecast (EMA of f03 at half-life about 2 days, plus f05 on burst days): arm A "
        "weights/sum|w| daily, arm B weights/K with ordinary gross averaging 0.7 and burst days at the cap. Killed if B "
        "is not at least 1% above A in dev net Sharpe or active_fraction is under 0.9. Red team: the gain may be only "
        "'less of a weak carrier': the formula must predict its size, and it must hold by third.\n"
        "SEAT B.2, M000011: put the seat's own regime through the solver first; first test = two dev evaluations, same "
        "forecast and sizing (f07*f10 slow target, f05 on burst days): arm A best-half-life EMA plus a one-day burst "
        "leg, arm B one band on the whole target at the solver's half-width. Killed if B is not at least 1.5% above A. "
        "Red team: the control must be the best EMA; the lead must come from cost, not from gross exposure; a lead more "
        "than twice the solver's prediction means the scalar model is wrong.\n"
        "SUCCESS: a posted verdict on each first test with both evaluation ids and the prediction written beforehand; "
        "at most one f01-free finalist per seat on selection.\n"
        "STOP WHEN: a leap that fails its first test is closed as a dead_end and its seat turns to the f01-free "
        "control book.\n"
        "FORECAST: 0.15 that a finalist of this group is not refuted, keeps the limits and is released by the gate "
        "this round."
    ),
    "rationale": (
        "M000010 and M000011 are the two conjectures whose first tests open the briefs. M000005 contributes the burst "
        "days both conjectures turn on. M000006 contributes the f07*f10 slow target of B.2. M000004 and M000003 "
        "contribute f03's slope and persistence for B.1's carrier. M000002 contributes the separability across assets "
        "that M000011 assumes and the momentum remark behind leaving out past-return signals. M000008 contributes the "
        "alignment caution for the burst leg. The first tests are run without f01 because this is the group that does "
        "without the round's most attractive lead; each seat computes the conjecture's prediction for its own forecast "
        "before it evaluates anything. The solver file is M000011's model computation. The charter file is the full "
        "text with both briefs."
    ),
    "refs": ["M000010", "M000011", "M000005", "M000006", "M000004", "M000003", "M000002", "M000008",
             "file:groups/B/charter-r1.md", "file:groups/_roles/synthesist/leap2_scalar_control.py"],
    "evidence": {"artifact": "groups/B/charter-r1.md"},
    "tags": ["charter", "round-1", "long-shot", "sizing", "no-trade-band", "burst-days", "f07*f10", "does-without-f01"],
}

for name, msg in (("charter-A-r1.json", A), ("charter-B-r1.json", B)):
    for field, limit in LIMITS.items():
        n = len(msg[field])
        print(f"{name} {field}: {n} of {limit}{'  TOO LONG' if n > limit else ''}")
    text = json.dumps(msg, indent=1, ensure_ascii=True)
    assert all(ord(ch) < 128 for ch in text)
    (HERE / name).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {HERE / name}")
