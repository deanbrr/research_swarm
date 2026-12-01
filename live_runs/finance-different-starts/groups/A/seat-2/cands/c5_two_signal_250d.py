"""Two signals, seat A.2: z(f01) and z(f03) with weights learned from the last 250 days.

Forecast of an asset = b1 x z(f01) + b3 x z(f03), where z is the within-day z-score across the 40
assets and (b1, b3) are the slopes of a pooled least-squares regression of past next-day returns
on [z(f01), z(f03)], computed inside positions() from the history it is handed.  Weights are
proportional to the forecast, gross exposure 1 every day, rebuilt from scratch every day: no
smoothing in time, no risk weighting.

Pairing (checked by the assertions): at decision day t the regression uses feature rows
lo..t-1 with return rows lo..t-1 and nothing later; today's feature row t is used only to form
today's forecast.  MEMORY = 250 means lo = max(0, t - 250) (the last 250 past days).

First days: with fewer than WARMUP days of history the book is the z-score book on f01 alone
(nothing is learned yet).  On a held-out split the first call already has t >= 1505, so the
warm-up never applies there.

A pure function of the history it is handed: a cold first call gives the same weights as a call
made in sequence.

Hard-coded: the choice of f01 and f03, and the positive sign of f01 during the warm-up (scout,
M000004, dev analysis); WARMUP = 250 and MEMORY, set before any run and not tuned.  No slope is
copied from the dev analysis.
"""

import numpy as np

F_SLOW = 1    # f01
F_INC = 3     # f03, the incumbent's feature
MEMORY = 250  # days of history used by the regression; 0 = all past days
WARMUP = 250  # days of history required before the learned weights are used


def zscore(x):
    """z-score along the asset axis (the last one)."""
    centred = x - x.mean(axis=-1, keepdims=True)
    spread = x.std(axis=-1, keepdims=True)
    return centred / np.where(spread > 0, spread, 1.0)


def learned_slopes(features_hist, returns_hist):
    """Pooled least-squares slopes of past returns on [z(f01), z(f03)], past rows only."""
    t = returns_hist.shape[0]
    assert features_hist.shape[0] == t + 1          # the extra feature row is today
    lo = max(0, t - MEMORY) if MEMORY > 0 else 0
    x1 = zscore(features_hist[lo:t, :, F_SLOW])     # rows lo..t-1
    x3 = zscore(features_hist[lo:t, :, F_INC])      # rows lo..t-1
    y = returns_hist[lo:t]                          # rows lo..t-1: the labels of those rows
    assert x1.shape == y.shape and x3.shape == y.shape and y.shape[0] == t - lo
    a11 = (x1 * x1).sum()
    a13 = (x1 * x3).sum()
    a33 = (x3 * x3).sum()
    c1 = (x1 * y).sum()
    c3 = (x3 * y).sum()
    det = a11 * a33 - a13 * a13
    if not det > 0:
        return 1.0, 0.0
    return (a33 * c1 - a13 * c3) / det, (a11 * c3 - a13 * c1) / det


def positions(features_hist, returns_hist):
    today = features_hist[-1]
    z1 = zscore(today[:, F_SLOW])
    z3 = zscore(today[:, F_INC])
    if returns_hist.shape[0] < WARMUP:
        forecast = z1
    else:
        b1, b3 = learned_slopes(features_hist, returns_hist)
        forecast = b1 * z1 + b3 * z3
    weights = forecast - forecast.mean()
    gross = np.abs(weights).sum()
    if not gross > 0:
        return np.zeros(weights.shape[0])
    return weights / gross
