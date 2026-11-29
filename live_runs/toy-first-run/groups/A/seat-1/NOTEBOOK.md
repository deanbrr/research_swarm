# A.1 notebook - round 1 stage r1e1 (blind draft)

Brief: is 1,a,b,a^2,a*b the right size? Smallest form that holds out-of-fold error.

## Plan
1. cv.py: reproduce five-term OLS (expect M000004 coefs const +0.0058 a +2.0443 b -0.7797 a^2 +0.2978 a*b +0.8999);
   repeated 10-fold CV (20 repeats) over nested forms -> cv.txt. Changes my mind: if +c or full quadratic
   has lower OOF MSE than five-term beyond repeat spread, or five-term not better than a smaller form.
2. candidate.py = lowest OOF form (ties -> fewer terms); lint; dev eval.
3. cand_linear.py dev eval (reference for per-row red-team comparison).
4. Red team: refit without rows |a|>2 or |b|>2 -> redteam.txt; per-row dev errors inside/outside that region.
5. Post: CV fact, dev result, dead ends; one selection look.

## Log
- cv.py -> cv.txt. Five-term OLS reproduces M000004. OOF MSE (20x10-fold, diagnostic): mean 7.4479, linear 2.1411,
  a,b,a*b 1.2566, a,b,a^2 1.9723, five-term 1.0597, +c 1.0617, +b^2 1.0640, full quad 1.0765, +a^3 1.0256.
  Among brief forms five-term is lowest. a^3 improves OOF by 0.0340 in all repeats (A.2 lane; not built here).
- candidate.py (five-term): lint clean; dev E000003 score -1.0332 (se 0.0686), health ok.
- cand_linear.py (reference): dev E000004 score -2.1010.
- redteam.py -> redteam.txt. Core-only refit (457 rows): a^2 +0.3205, a*b +0.9855 (all rows +0.2978, +0.8999).
  Gain over linear: 65.6% in core rows, 34.4% in 43 tail rows, 11.5% in 9 corner rows. Terms NOT corner-only -> survived.
  Corner rows five-term mse 2.3421 (n=9), about 2x elsewhere.
- Selection look 1 of 2: E000008 coarse -0.6718285301, beats_incumbent_by_one_paired_se true (baseline -6.7182853014).
- Posted: M000017 (CV fact), M000019 (dead end c/b^2/full quad), M000020 (a^3 OOF fact), M000021 (dev result),
  M000022 (linear ref result), M000023 (red-team fact), M000024 (selection result). mkmsgs.py writes msgs/*.json.
- Used: 2 dev evals, 1 selection look. Note: bash heredocs with these JSON bodies failed to parse; use Write + python.

## Next
- Stage 2: read A.2 on a^3/sin/tanh with clipping; if it holds on held-out tail, merge into five-term + clipped a^3.
- Check whether a*b coef shift (0.90 all vs 0.99 core) reflects saturation in tails (links to a^3/tanh question).

# A.1 notebook - round 1 stage r1e2 (exchange and build)
Read A.2 headers M000011-M000018 and A.2 analysis.txt. A.2: tanh(a) term lowers OOF by 0.0405 (50/50 repeats), survives
held-out-tail test where a^3 and sin fail; dev E000006 -0.9927; selection bucket same as my five-term (E000007 vs E000008).
## Plan (cv2.py -> cv2.txt, offline diagnostics; then at most 4 dev evals)
X1 Replicate A.2 tanh OOF gain in MY harness (20x10-fold, seeds 0..19). Changes mind: gain not reproduced.
X2 Size test around six-term (five+tanh): does any of c, b^2, a^3, b*tanh(a), a^2 removal change OOF beyond repeat spread?
   Changes mind: a^2 or a*b no longer defended once tanh is in; or another term defended.
X3 Shape: tanh(k*a) profile over k, a/(1+|a|), and "a*b saturation" (tanh(a)*b in place of a*b) - tests my stage-1 note
   that a*b coef shifts 0.90 -> 0.99 core vs all.
X4 Red team for the winner: fit on core rows (|a|<=2 and |b|<=2), predict excluded rows; compare five vs six.
Then build winner as candidate, dev eval, per-row comparison vs five-term E000003 inside/outside corners.
## Log r1e2
- cv2.py -> cv2.txt (offline diagnostics). Six-term (five + tanh(a)) OOF 1.0194 vs five 1.0597, 20/20 repeats (replicates A.2 M000011).
  All six terms defended (drop a^2 +0.2117, a*b +0.9360, b +0.5197). No 7th term defended (c, b^2, a^3, sin, c*tanh worse 20/20;
  b*tanh(a) -0.0019, 15/20, sign unstable). tanh scale / a/(1+|a|) not distinguishable (diffs within 0.004).
- Held-out regions: six better on |a|>2 or |b|>2 (-0.3485, se 0.2607), |a|>1.5 (-0.4770, se 0.1755), corner (-1.1893, se 0.5943);
  worse on |b|>2 (+0.1002, se 0.1322). tanh coef ranges -0.9464 .. -1.3464 over subsets. a*b core-vs-all shift remains with tanh in.
- candidate6.py = six-term, NO clip (tanh bounded; drops A.2's two clip constants). Lint clean. Dev E000010 -0.992711332030035
  (se 0.0655), health ok, twin of A.2 E000006.
- redteam2.py -> redteam2.txt (evaluator unit files E000003 vs E000010, in-sample): gain 0.0405 (se 0.0182); 73.5% in core rows,
  41.1% in the 9 corner rows. Gain is ~2.2 row-level se: real in CV repeats but small.
- Selection look 1 of 2 (r1e2): E000011 coarse -0.6718285301, same bucket as E000008 / E000007. Nothing changed in response.
- Posted M000032 (size fact), M000033 (dead end 7th terms/scale), M000034 (held-out red-team fact), M000035 (dev result),
  M000036 (per-row red-team fact), M000037 (selection result). mkmsgs2.py writes msgs2/*.json (heredoc with quotes fails: use Write).
- Used this stage: 1 dev eval, 1 selection look.
## Next
- The six-vs-five gain (0.04 MSE) is below what selection buckets (0.67) can see; only fresh data can confirm it.
- Open: b*tanh(a) (unstable sign); whether held-out a exceeds the train range [-3.26, 2.73] (five and six differ up to ~1.2 there).
