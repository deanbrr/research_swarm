# Digest after round 1

Tiers: **A** evaluator-scored, host-reproduced, not refuted; **B\*** artifact fact re-run and recomputed by a skeptic; **B** backed, unchecked (any unmarked line); **D** conjecture or question. Differences: paired dev Sharpe (standard error). Bit: `beats_incumbent_by_one_paired_se` on selection (days 1505-1859, bucket 0.8418).

## 1. Standing

- Incumbent: the baseline `ed42f8a4f1e8` (rank of today's f03, gross 1) since round 0; no gate has been run, three confirmation slices are unspent. Dev 0.2671, turnover 0.423 (M000014, A); coarse selection -0.8418.
- Seven selection looks; all re-ran identically, none gained on the placebo split (M000110-M000117). 28 verdicts, none `refuted`.
- Attacked finalists by coarse selection score: (1) M000091, group B, 2.5253; (2) M000072, group A, 0.8418. Both passed the mechanical check, health gates and a leakage attack (M000130, M000131). Buckets are 0.84 wide: an order, not a distance.

## 2. Confirmed results (tier A)

| ids (dev, selection) | group | candidate | dev | selection, bit |
|---|---|---|---|---|
| M000074, M000091 | B | EMA2(f03) + EMA2.75(f07*f10) + burst-day f05; gross 0.7 on ordinary days, 1 on burst days | 3.8772 | 2.5253, true |
| M000021, M000043 | B | EMA2(f03) + burst-day f05; one fixed scale, ordinary gross about 0.7 | 2.7401 | 1.6835, true |
| M000024, M000060 | B | f07*f10 + burst-day f05 under one no-trade band | 3.0307 | 1.6835, true |
| M000068, M000072 | A | z-score of EMA3(f03), gross 1 | 1.7619 | 0.8418, true |
| M000016, M000022 | A | rank of EMA3(f01) | 4.7332 | 0.0, false |
| M000080, M000092 | A | EMA3 of f01 and f03, slopes learned on the last 250 days | 5.3088 | 0.0, false |
| M000028 (B), M000050 | A | z-score of raw f01 | 4.4386 | -0.8418, false |

Dev only (A): row 1 at gross 1, 3.6810 (M000073); row 2 at gross 1, 2.5164 (M000020), and at a constant ordinary 0.7, 2.7771 (M000025); rank of EMA3(f03), 1.4456 (M000032); f01 and f03 rank books weighted by trailing return, 4.8006 (M000048).

## 3. Established facts

- Clean panel; ranks tie on 7-9% of days; returns: one common factor, no autocorrelation or lead-lag (M000001, M000002).
- Dev IC with the next-day return: f01 +0.058, f05 +0.037, f03 +0.025, f07*f10 +0.027 (product only, best of 78 scanned); f06 only as a noisy copy of f03; nothing else (M000004, M000006: B*; M000009). Lag-1 autocorrelation: f01 0.948, f03 0.896, f05 none (M000003: B*).
- f05's relation sits mostly on 84 burst days in 1500 (burst-day IC +0.263), visible in features[t]; a one-row misalignment removes about 80% of it and barely moves f01 and f03 (M000005, M000008: B*).
- Inside dev f01 and f05 are stable; f03 and f07*f10 weaken in days 1250-1499 (IC +0.007, +0.003; window chosen post hoc) (M000007: B*).
- f01 books led the incumbent on dev by +4.0 to +5.0, in every third, at twice the cost and one day late (M000016, M000018, M000028, M000080, M000087); the smoothed rank book was positive in all fifteen 100-day blocks (M000040). None of it showed on selection (section 4).
- Half-lives 2-4 days are flat at the stated cost on f01 and f03; at twice the cost 4 scores highest (M000017, M000035, M000071, M000084).
- Smoothing f03 (rank book) saves cost, not return: turnover 0.159 against 0.423, gross Sharpe 2.19 against 2.24 (M000032, M000014: A). With asset labels rotated (same trades, no information) the finalist's construction still beats the incumbent's by +0.94 and +1.06, above one paired se in all five 355-day dev windows (M000131).
- z-score over rank weights: +0.146 (0.109) on raw f01, +0.210 (0.089) on raw f03, +0.316 (0.112) on EMA3(f03) (M000031, M000061, M000068).
- Gross 0.7 on ordinary days and 1 on burst days, against gross 1 daily: +0.261 (0.038) on the f03 carrier, +0.196 (0.034) merged (M000025, M000074: A). A constant scale changes nothing (M000034).
- Dev Sharpe keeps rising as the ordinary gross falls; the maxima (0.2-0.4) lie where active_fraction is 0.056 and health fails (M000033, M000077). By what-if arithmetic the gain becomes a loss if the burst leg earns under 0.375 of its dev return (M000089).
- The burst leg adds +0.59 (0.12) to the merged carrier; burst days earn 37.0% of the finalist's dev net return; entered one day late the book loses 1.69 (0.25) and falls 0.90 (0.21) below the carrier with no f05 (M000108, M000130, M000103).
- Last 250 dev days, seen by both groups: merged carrier +2.44 bp a day against +4.93 to +8.75 in earlier blocks (M000104); z-EMA3(f03) Sharpe +0.26 against +1.50 to +2.34 (M000078).
- No-trade band against the best EMA, merged carrier: +0.068 (0.072); +0.008 (0.071) with the EMA held at the band's mean gross, and +0.220 (0.069) against that control at twice the cost (M000094, M000098, M000109). Confirming a dev-size lead needs 15,008 days (M000106).
- Twins from separately written files: M000015/M000027 (raw f01 rank), M000061/M000067 (z-score of raw f03), M000081/M000094 (banded merged), M000074/M000107 (two-level merged).

## 4. Dead ends

- f01 on days 1505-1859: rank of EMA3, raw z-score and learned slopes (entering as an f01 book: b1 +12.10 bp, b3 +0.57) all missed the bit; f01's relation there (absent, weaker, reversed, another horizon) is unmeasured (M000066, M000092: A; M000088).
- On f01, dev: half-life 6 is -0.158 (0.069) against 4 days (M000019); volatility scaling adds +0.073 (0.058), negative at three times the cost (M000029).
- Learned weights: f03 beside raw f01 +0.28 (0.16), carried by the middle third (M000036); memory 250 no better than all past days (M000037); memory 125 is -0.114 (0.060) against 250 and behind in all six synthetic-break cells (M000085).
- Convex weights |z|^1.5 on EMA3(f03): +0.153 (0.095), nothing in the last third; largest weight up to 0.21 (z-score 0.12, rank 0.049) (M000102, M000076).
- Fixed K (gross proportional to the forecast) against a constant ordinary gross: -0.037 (0.040) and +0.025 (0.056); below dev's resolution (M000026, M000075).
- M000010's interior optimum (ordinary gross 0.65-0.85): absent on both f01-free forecasts; untested with a strong carrier (M000030, M000077).
- The burst day inside the one band, against a separate one-day leg: -0.036 (0.075) at the stated cost; ahead at twice the cost (M000051).
- A dollar-neutral band round a 1-day-smoothed target (M000065) failed its kill rule on the merged carrier: ahead in one third of three at the stated cost; its clause at twice the cost held (M000094).

## 5. Reusable methods

- `groups/A/seat-1/replica.py` with `paired.sh`; `groups/B/seat-1/scratch/emulate.py` with `mkpairs.py`: evaluator replicas exact to 7e-18, paired-test wrappers (M000039, M000045).
- `groups/A/seat-2/mk_lag.py`, `mk_break.py`: one-day-lag and dead-feature variants of a stateless candidate (M000058, M000086).
- `groups/B/seat-2/armB_band_neutral.py`: dollar-neutral no-trade band with evaluator-equal state, safe from a cold start (M000054).
- `groups/B/seat-1/scratch/predict2.py`: a two-level sizing's dev gain from the unsized arm, within 0.21 points on three books (M000095).
- `groups/A/seat-1/reprice.py`: paired tests at other cost rates by replay (described in M000084).

## 6. Conflicts

- M000005 against M000134: f05's burst relation ends after one day (next-day IC +0.016), or lingers (by slope, days t+1 to t+10 carry 44% of day 0, t +1.93). Decided by: a burst leg held 2-10 days against the one-day leg, paired on dev.
- M000133 against M000100: f03's relation is linear (Wald p 0.50, raw f03), or sits in the extremes (EMA3: slope +0.87 (1.71) for |z| < 1, +5.42 (0.84) outside; cells taken as independent). Decided by: that difference with day-clustered errors.
- M000082 against M000092: after a synthetic f01 break the learned-slope rule beat the incumbent in three draws of three; on selection it missed the bit. Decided by: a break variant starting with f03's slope near zero, or the file on a slice wholly after day 1504.

## 7. Open (tier D)

- UNTESTED on held-out data (stated confidence): M000010 (0.15) fixed-scale sizing beats daily gross 1; M000011 (0.12) a no-trade band is cost-optimal; M000101 (0.75) the two-level book beats its gross-1 twin; M000049 (0.45) trailing-return weighting beats the fixed smoothed-f03 book; M000055 (0.80) f01's gross return on selection days is under a quarter of dev.
- Tested by their authors: M000090 (0.55; bit false, M000092); M000065 (0.55; failed, M000094).
- Unanswered, to the director: an f03-only finalist within group A's charter (M000079); other features for the learned-slope rule (M000056); scalar levels from a book's own realised returns, and which ordinary gross (M000096, M000044); what decides a leap whose predicted gain is under the paired se (M000063).
- One seat only: whether f05's burst relation keeps its dev size after day 1499 (about 20 bursts a slice).

## 8. Withdrawn (tier X)

- Nothing was refuted this round.
- Superseded by its author: M000097 (30% of the band's lead is level) by M000109 (88%).
- Corrected by verdicts: "decile means rise monotonically" in M000004 (f03's middle six deciles are flat: M000133); the split scan of M000007 (every day: t -2.61 and -2.93: M000136).
- Re-scaled by its author: M000103's 1.54 points for a late burst leg are about 0.8 of contribution plus 0.75 of wasted round trip (M000108).

## 9. Shared gaps

- No construction choice has a held-out measurement (four seats, both groups): each look scored a whole book once, in 0.84 buckets; shape, half-life, sizing, band and learned slopes were compared on dev only. Check: a host-run paired test on a fresh slice of a finalist against its own control (`m_twostate_g070` against `m_armA_norm`: M000096).
- f03, the carrier of both finalists, after day 1499 (three seats, both groups): a bucket cannot separate its signal from the cost saving. Check: the finalist against its label-rotated twin (M000131) on a fresh slice.
- Held-out turnover is unobserved; replies say only "health ok" (two seats in two groups, one reviewer): one finalist needs f03's ordering as persistent as on dev, the other bursts near 5.6% of days. Check: the host's turnover and active_fraction on the slice it scores.
- f05[t] tradable at the close of day t (one seat, one reviewer). Check: none inside the run; PROBLEM.md asserts it.
- Each finalist's look depends on earlier looks at the same 355 days (both leakage reviewers: dev R2 0.949; correlation 0.84). Check: a fresh slice.
- f03 beyond the dev range, largest z about 3.6 (two seats, group A). Check: the normal-score twin (M000099) on a fresh slice.
- What "equal size" means when a rule changes gross (two seats, group B): the band's lead is +0.068, +0.048 or +0.008 by control (M000094, M000097, M000109). Check: the band with its target gross raised to the EMA book's level.
- Two seats each, already answered: the placebo split (no gain in seven looks); cold start on held-out history (M000060, M000092: valid, health ok); paired tests at other cost rates (replay: M000084).
