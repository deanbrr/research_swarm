"""Build blackboard messages as JSON files in msgs/. Quotes are cut verbatim from the artifact by a search key."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = "groups/I/seat-1/"
UV = "cd groups/I/seat-1 && uv run --no-project --python 3.12 --with numpy --with scipy python -B "


def quote(artifact, key):
    """The whole line of the artifact that contains `key`, stripped (verbatim passage)."""
    for line in (HERE / artifact).read_text(encoding="utf-8").splitlines():
        if key in line:
            q = line.strip()
            assert 6 <= len(q) <= 300, (len(q), q)
            return q
    raise KeyError(key)


def art(artifact, command, keys):
    return {"artifact": REL + artifact, "command": UV + command, "quotes": [quote(artifact, k) for k in keys]}


MSGS = {}


def msg(name, **kw):
    kw.setdefault("author", "I.1")
    kw.setdefault("round", 1)
    assert len(kw["subtask"]) <= 300, (name, len(kw["subtask"]))
    assert len(kw["result"]) <= 2400, (name, len(kw["result"]))
    assert len(kw["rationale"]) <= 1500, (name, len(kw["rationale"]))
    MSGS[name] = kw


F = "file:" + REL

msg("m01_prior_only",
    kind="result",
    subtask="Do the published claims, taken at face value as fixed log odds ratios with only the base rate fitted, beat the running loss rate walk-forward on the dev split?",
    result=("Prior-only candidate: the eleven usable claims (N06 left out, add_ons is known only at resolution) as fixed "
            "coefficients on the notes' scales; centres multiplied by the van Zwet factor for z = claim/s (s^2 = 1/(n_note*0.21*residual "
            "variance of the cue)); N10 entered as a prior on the combination a univariable comparison estimates; intercept refitted "
            "every quarter from resolved history with a prior worth 10 deals at 0.30. No slope is learned from local outcomes. "
            "Paired with the incumbent on the 374 dev deals (evaluator series, year-clustered): +0.02098 per deal, se 0.01303, "
            "7 of 10 years positive; first five dev years +0.03338, last five +0.00732. AUC 0.694, calibration slope 0.71: the "
            "probabilities are too extreme."),
    rationale=("Scored as E000005. E000001 is the incumbent's dev evaluation used for the pairing. cmp_e1e2e3.txt holds the "
               "by-year paired differences computed from the two series files."),
    refs=["E000005", "E000001", F + "cmp_e1e2e3.txt", F + "cands/e1_prior_only_wf.py"],
    evidence={"eval_id": "E000005"},
    tags=["claims", "prior-only", "walk-forward"])

msg("m02_claims_refit",
    kind="result",
    subtask="Does centring the per-quarter penalised logistic refit on the published claims (single-source prior, variance s^2 + 2 tau^2) beat the same refit centred on zero?",
    result=("Posterior-mode logistic refit each quarter on resolved history, independent normal priors centred on the shrunk "
            "claims, tau by provenance .25 (N01 N03 N07 N11) / .35 (N09 N10 N05) / .5 (N04 N08 N02 N12). Against the identical "
            "refit with the same variances centred on zero (E000006), paired on dev: +0.00492 per deal, year-clustered se 0.00287, "
            "8 of 10 years; first five dev years +0.00924, last five +0.00016. Against the incumbent: +0.01343, se 0.01170, 6 of 10 "
            "years. Calibration slope 0.66. So the centring helps while resolved outcomes are few (17 to about 200) and stops "
            "mattering once there are a few hundred."),
    rationale=("Scored as E000004. E000006 is the zero-centred control, E000001 the incumbent; cmp_e1e2e3.txt has the paired "
               "differences by year from the evaluator's series files."),
    refs=["E000004", "E000006", "E000001", F + "cmp_e1e2e3.txt", F + "cands/e3_claims_wf.py"],
    evidence={"eval_id": "E000004"},
    tags=["claims", "MAP prior", "walk-forward"])

msg("m03_wide_tau_dead_end",
    kind="dead_end",
    subtask="Are the prior widths the borrowing literature suggests (between-population tau 0.25 to 0.5 on the log odds ratio) the right widths for refitting the claims on resolved deals?",
    result=("No. With tau .25/.35/.5 the refit is worse than not refitting at all. Walk-forward on dev, refit minus prior-only: "
            "-0.00755 per deal, year-clustered se 0.00399, 3 of 10 years positive (first five years -0.01314, last five -0.00140). "
            "Leave-one-year-out diagnostic (model fitted on the public table minus the scored year, about 530 outcomes; not "
            "walk-forward): refit minus prior-only -0.00230, se 0.00291; claims-centred minus zero-centred +0.00037, se 0.00056. "
            "Priors that wide are overrun by 17 to 200 noisy local outcomes early and carry no weight once outcomes are plentiful."),
    rationale=("E000004 is the walk-forward refit, E000005 the prior-only model. E000008 (claims-centred), E000009 (zero-centred) "
               "and E000007 (prior-only) are the leave-one-year-out diagnostics. cmp_e1e2e3.txt and cmp_loyo1.txt hold the paired "
               "differences from the evaluator's series files."),
    refs=["E000004", "E000005", "E000007", "E000008", "E000009", F + "cmp_e1e2e3.txt", F + "cmp_loyo1.txt"],
    evidence=art("cmp_loyo1.txt", "cmp.py E000008 E000007 ; cmp.py E000008 E000009   (cmp_loyo1.txt holds these and two more pairings)",
                 ["E000008 vs E000007", "E000008 vs E000009"]),
    tags=["tau", "prior width", "dead end"])

msg("m04_local_vs_claims",
    kind="fact",
    subtask="Which of the published claims do the 570 resolved public deals contradict, and by how much?",
    result=("Multivariable logistic fit of the eleven claim cues on the 570 resolved deals (years 0-14, unpenalised, year-clustered "
            "se), local ln OR against the claim: consistent: N03 quartile step +0.186 (se .089) vs +0.263; N07 price premium +0.290 "
            "(.086) vs +0.336; N09 no request -0.556 (.210) vs -0.431. Right sign, smaller: N01 response days +0.118 (.119) vs "
            "+0.405; N02 syndicate +0.369 (.175) vs +0.916; N05 leverage +0.180 (.097) vs +0.405; N12 GP commitment -0.423 (.120) vs "
            "-0.799. Not found locally: N08 rollover +0.032 (.038) vs -0.223; N10 decision window -0.006 (.096) vs +0.336 (univariable "
            "+0.232: it is carried by response days and syndicate breadth); N11 deal-to-fund -0.020 (.158) vs +0.470. Wrong sign: N04 "
            "first-time sponsor +0.253 (.187) vs -0.357. Spread of local minus claim beyond se^2 + s^2 pooled over the eleven: tau = "
            "0.196. These are in-sample estimates over all resolved years, dev years included."),
    rationale="Computed by explore2.py; output in explore2.txt.",
    refs=[F + "explore2.txt", F + "explore2.py"],
    evidence=art("explore2.txt", "explore2.py > explore2.txt",
                 ["first  N04 local=+0.253", "roll   N08 local=+0.032", "days   N10 local=-0.006", "dfr    N11 local=-0.020",
                  "price  N07 local=+0.290", "mean excess (all 11)"]),
    tags=["claims", "local estimates"])

msg("m05_era_slope",
    kind="fact",
    subtask="Why does a model that never updates the claims do as well on the dev split as one that learns from resolved deals?",
    result=("The strength of the claims differs by era. Calibration slope of the prior-only linear predictor (sd 1.027 logits) on "
            "the 570 resolved deals: 0.608 (model se .097, year-clustered .124). By era: years 0-4 0.342 (se .151), years 5-9 "
            "1.016 (.198), years 10-14 0.591 (.177); by single year from -0.29 to +1.90. The first five dev years (5-9) are "
            "exactly the era in which the claims hold at full strength, while the only outcomes resolved by then (years 0-4) say "
            "they are weak. A model that learns is therefore pulled the wrong way for those years, and one that does not learn is "
            "right by the luck of the era. Per-cue heterogeneity across years is concentrated in syndicate breadth (Q = 33.0 on "
            "about 14 df); the other cues have Q between 6.0 and 16.6."),
    rationale="Computed by explore6.py; output in explore6.txt. In-sample over all resolved years.",
    refs=[F + "explore6.txt", F + "explore6.py"],
    evidence=art("explore6.txt", "explore6.py > explore6.txt",
                 ["calibration slope on all 570", "years 0-4: slope", "years 5-9: slope", "years 10-14: slope", "synd   Q="]),
    tags=["calibration slope", "era", "year heterogeneity"])

if __name__ == "__main__":
    out = HERE / "msgs"
    out.mkdir(exist_ok=True)
    extra = HERE / "mkmsg2.py"
    if extra.exists():
        exec(compile(extra.read_text(encoding="utf-8"), str(extra), "exec"))
    names = sys.argv[1:] or list(MSGS)
    for nm in names:
        (out / f"{nm}.json").write_text(json.dumps(MSGS[nm], indent=1), encoding="utf-8")
        print("wrote", nm, "result chars", len(MSGS[nm]["result"]))
