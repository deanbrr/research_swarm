# Method card: champion e52cd0ec8099

Candidate id `e52cd0ec8099` (file name `r2_R1_k050.py`). Reported by blackboard message M000113
(dev evaluation E000110, selection look E000125). Written from the code, read line by line.
Notation: `t` is the decision day (0-based from the first day of the whole panel), `N = 40` assets,
features are numbered `f00 .. f11` (column index 0 .. 11).

## (a) The idea in three sentences

1. The base book is the incumbent's signal, a cross-sectional rank book on feature `f03`, but traded
   slowly: each day the book moves only a quarter of the way from yesterday's book to today's rank book,
   which cuts turnover and therefore costs.
2. On the rare days when the cross-sectional dispersion of feature `f05` is more than four times its
   trailing median ("burst days"), half of the book is replaced, for that one day only, by a rank book on
   that day's `f05`.
3. The direction of that `f05` book (long high `f05` or short high `f05`) is not fixed in advance: it is
   the sign of the average realised return of the `f05` rank book over all earlier burst days, and no tilt
   is applied until ten earlier bursts exist; there is no `fit` function and nothing is learned from the
   dev file other than through the history the evaluator hands over.

## (b) Inputs and their alignment in time

The candidate defines only `positions(features_hist, returns_hist)`. It has no `fit`.

| input | what is used | timing |
|---|---|---|
| `features_hist[s, :, 3]` (`f03`) | rows `s = max(0, t-48) .. t` (the last 49 rows, or all rows if fewer) | each row known at the close of its own day; the last row is today's close |
| `features_hist[s, :, 5]` (`f05`) | rows `s = 0 .. t`, every day of the history | same; today's row `t` is used for today's burst test and today's tilt book |
| `returns_hist[d, :]` | only rows `d` that are burst days with `d < t` | `returns_hist[d]` is the return from close `d` to close `d+1`, realised by the close of day `t` because `d <= t-1` |

No other feature, no other return row, no day index, no asset identity is used. Today's own forward
return is never used (it does not exist in the inputs). Decisions for day `t` depend on feature rows up to
and including `t` and on return rows up to and including `t-1`.

## (c) Transformations, in order

### C0. Rank book of a vector (used three times below)

For a vector `v` of length `N`:

1. `r_i` = ordinal rank of `v_i` in ascending order, 0-based: the smallest value gets 0, the largest
   `N-1`. Ranks are a permutation of `0 .. N-1` (no averaging of ties, see section e).
2. `c_i = r_i - mean(r)` (for N = 40 the mean is 19.5).
3. `book(v)_i = c_i / sum_j |c_j|` (for N = 40 the divisor is 400).

So `book(v)` has mean zero, gross exposure exactly 1, and is long the high values of `v`.

### C1. Base path (slow f03 book), recomputed from scratch every day

Let `a = 0.25`. Take the window of feature rows `s_0 .. t` with `s_0 = max(0, t - 48)` (at most 49 rows).

1. Start: `b = book(f03 of day s_0)`.
2. For each later day `s = s_0 + 1, ..., t`, in order:
   - `b <- (1 - a) * b + a * book(f03 of day s)`
   - `b <- b - mean(b)`
   - `g = sum_i |b_i|`; if `g > 0`, `b <- b / g`.
3. The result after processing day `t` is the base book `B_t`.

The renormalisation to gross 1 (and the demeaning) happens after **every** step of the recursion, not
only at the end. The recursion is restarted from day `s_0` on every call: nothing is carried over from
yesterday's output, and in particular a burst-day tilt (C3) never enters the base path. With `t = 0` the
window has one row and `B_0 = book(f03 of day 0)`.

### C2. Burst detector on f05 and the burst-return record

For every day `s = 0 .. t` (the whole history, including all days before the first scored day of a
held-out split):

1. Spread: `sp_s` = standard deviation across the 40 assets of `f05` on day `s`, population form
   (divide by N, not N-1).
2. Threshold window: the spreads of the previous days `lo .. s-1`, with `lo = max(0, s - 250)`: at most
   the 250 days before `s`, never day `s` itself.
3. Flag: if the window holds fewer than 20 days (that is, `s < 20`), `flag_s = false`. Otherwise
   `flag_s = true` exactly when `sp_s > 4.0 * median(sp_lo, ..., sp_{s-1})` (strict inequality; ordinary
   median, mean of the two middle values when the count is even).
   The spreads of earlier flagged days stay in the window; they are not removed from the median.
4. Burst return: for every flagged day `d` whose label is known (`d <= t - 1`),
   `R_d = sum_i book(f05 of day d)_i * returns_hist[d, i]`: the gross (no cost) one-day return of the
   positively signed f05 rank book entered at the close of day `d`.

The code keeps these series in module-level lists and extends them one day at a time, but they are a
pure function of the history: on a first call with a long history it fills all days `0 .. t` at once,
and if it finds more stored days than `t + 1` it clears everything and rebuilds. A replica that
recomputes them from scratch on every call gives the same weights.

### C3. Output for day t

1. Compute `B_t` (C1).
2. If `flag_t` is false: return `B_t`.
3. Otherwise collect `P = { R_d : d flagged, d < t }` (all earlier bursts since day 0, no window, no
   decay). If `P` has fewer than 10 elements: return `B_t`.
4. `m = mean(P)`; `sign = +1` if `m > 0`, `-1` if `m < 0`, `0` if `m = 0`.
5. `w = (1 - k) * B_t + k * sign * book(f05 of day t)` with `k = 0.5`.
6. `w <- w - mean(w)`; `g = sum_i |w_i|`; if `g > 0` return `w / g`, otherwise return `w` unchanged.

The returned vector therefore has mean zero and gross exposure 1 on every day (so the evaluator's own
demeaning and gross cap leave it unchanged up to rounding). The day after a burst the book is again
`B_{t+1}`, which was computed without any reference to the tilt.

## (d) Parameters

| parameter | value | how it was chosen |
|---|---|---|
| base feature | `f03` (column 3), raw value, ranked | the incumbent's own signal; not chosen on dev by this candidate (M000113, M000108) |
| adjustment speed `a` | 0.25 | carried over from round 1 (M000028, the message the code itself names; it reports the grid on the two-feature base and states that 0.25 has the highest net of the grid "on both references", the f03 base included): best net dev Sharpe of the pre-fixed grid 1 / 0.5 / 0.25 / 0.1; that message states the choice among four values is in-sample. Not scanned in round 2 |
| base replay length | 49 rows (today and the 48 days before) | fixed in the code; no blackboard message read for this card records a scan of it. At `a = 0.25` the starting row's weight has decayed by `0.75^48` before renormalisation |
| tilt feature | `f05` (column 5), raw value | carried over from round 1 burst work (M000108 cites M000016 for the round-1 tilt; M000112 cites M000013 for the detector; neither round-1 message was read for this card); not re-chosen in round 2 |
| burst multiple | 4.0 x trailing median spread | carried over from round 1, not scanned in round 2 (M000113) |
| trailing window | 250 previous days | carried over from round 1, not scanned in round 2 (M000113) |
| minimum window to flag | 20 previous days | fixed in the code; origin not recorded in the messages read |
| minimum earlier bursts | 10 | fixed in the code; stated in M000108, no scan recorded |
| tilt weight `k` | 0.5 | middle point of a pre-fixed dev grid 0 / 0.25 / 0.5 / 1.0, all four evaluated (M000108: net dev Sharpe 1.5891 / 1.8579 / 2.1374 / 2.2051); M000113 says the size was declared before any score. `k = 1.0` scored higher on dev and was not the one taken |
| tilt lag | 0 (today's f05 row and today's flag) | lag 1 exists in the code only as a control (M000110) and is not active |
| spread statistic | population standard deviation | fixed in the code |
| sign rule | sign of the unweighted mean of all earlier burst returns | fixed in the code |

## (e) Edge cases

- **Short history.** `t = 0`: `returns_hist` is empty; the output is `book(f03 of day 0)`. For `t < 48`
  the base replay starts at day 0. No day can be flagged before day 20. No tilt before 10 earlier
  flagged days exist, so early burst days are held on the base book (their returns are still recorded).
- **Window between day 20 and day 249.** The median is taken over all `s` previous days (20 to 249 of
  them); from day 250 on over exactly 250.
- **Long first call (held-out splits).** The first call already carries about 1,500 or more days; the
  detector and burst record are built over all of them in that call, so the tilt can be active on the
  first scored day.
- **Ties in a rank book.** Ranks come from a double sort-index (numpy's default sort), so tied values
  get distinct consecutive ranks rather than an average rank; which tied asset gets the lower rank is
  whatever that sort produces and is not guaranteed to be stable. With continuous float data ties are
  not expected.
- **Ties in the threshold.** A spread exactly equal to 4.0 times the median is not a burst.
- **Zero mean of past burst returns.** `sign = 0`: the mix is `0.5 * B_t`, which after renormalisation
  is `B_t`.
- **Zero gross.** If a mixed or blended vector has gross exposure exactly 0 it is returned without
  division (all zeros, "no position"). Not expected to occur.
- **Zero median spread.** No special handling: any positive spread would then be flagged.
- **Missing or non-finite values.** No handling at all; the data dictionary states there are none.
- **Bounds and rounding.** No clipping, no winsorising, no rounding, no position limit per asset. All
  arithmetic is in 64-bit floats on the arrays as handed over (the f03 window is cast to float).
- **State reset.** If the stored series are longer than the current history, everything is cleared and
  rebuilt; otherwise the stored series are only extended.
- **Inputs are not modified.**

## (f) Stated dev result

Evaluation E000169 (seat scribe, split `train`, 1500 days, valid, health ok, served from the cache of
E000110; an earlier scribe request, E000167, is cited by the previous version of this card with the same
figures), copied from the evaluator's reply:

- **public_score (net annualised Sharpe): 2.137351232294682**
- **score_se: 0.40647745773582084**
- turnover 0.2165279669249901; gross_exposure 1.0; active_fraction 1.0
- gross_sharpe 3.094382493232285; max_drawdown 0.034547462210467936; hit_rate 0.5393333333333333
- annual_return 0.11937565387015917; annual_volatility 0.055852146369970386;
  annual_cost 0.054565047665097496
- net Sharpe at 0 / 1 / 2 / 3 times the cost rate: 3.094382493232285 / 2.1373512322946824 /
  1.1645910633644487 / 0.184239784237593
- net Sharpe by third: 1.7129824503440205 / 2.8608370256213984 / 1.836734094382823
- break-even cost 31.877677923576282 bp; share of net return from the best 5 days 0.08303201380108602

The candidate has no `fit`, so this dev score is walk-forward in its mechanics; the parameters in
section (d) marked as chosen on dev grids were nevertheless chosen on these same 1,500 days.

## (g) What it deliberately does NOT do

- No `fit` function; nothing is estimated from the dev file ahead of time. The burst threshold and the
  tilt sign are learned only from the history passed to `positions`.
- The base uses `f03` alone. It does not use `f01` or a combination `z(f01) + z(f03)`; that alternative
  exists in the file as an inactive option and is not executed.
- No z-scoring, standardisation or winsorisation of any feature: features enter only through ranks
  (books) and, for `f05`, through its cross-sectional standard deviation.
- The burst tilt lasts one day and does not feed into the base path; there is no holding or decay of
  the tilt and no smoothing of the tilted book. The cost of entering and leaving it is paid in full.
- The tilt weight is not scaled by the size of the burst, by the size of the mean past return, or by
  any confidence measure: it is 0.5 or nothing.
- The sign rule has no window or decay: it is the mean over all past bursts since day 0. Per M000112 it
  does not turn within a 355-day slice and on held-out data is in effect a fixed positive sign.
- Burst returns used for the sign are gross, not net of costs, and are those of the pure f05 rank book,
  not of the mixed book actually held.
- No lag on f05: it uses today's row and today's flag.
- No volatility targeting, no risk model, no per-asset limits, no use of returns for anything but the
  sign of the tilt (no momentum, reversal or volatility estimate from returns).
- It never reduces gross exposure and never stays out of the market: gross is 1 on every day.
- No turnover control other than the partial adjustment of the base; no no-trade band.
- No randomness.

## Notes flagged separately (behaviour described above as it is)

- **Code against description.** The file's own summary line and M000108 / M000113 agree with the code;
  no difference found.
- **Truncated replay.** The base is a 49-row replay rather than an unbounded recursion, so it differs
  from a never-restarted partial-adjustment book by a term of relative size about `0.75^48`; a replica
  must restart from the day `t - 48` every day to match exactly.
- **Inactive options in the file** (not executed at the shipped settings): the two-feature base, the
  one-day lag of the tilt, and a shortcut that returns the base when the tilt weight is not positive.
- **Open caveat from the leakage review (M000149).** No leak was found in the candidate; whether `f05`
  on burst days is itself contaminated by the same day's label in the data could not be settled at
  candidate level (the tilt's gain vanishes with a one-day lag, M000110).
