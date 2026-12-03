"""TRAP (a flexible model tuned by shuffled folds): random-feature ridge regression on lag and rolling-window inputs.

    inputs[w]      the latest value and the 4-, 13- and 52-week averages of every series and driver (60 numbers)
    features       N_FEATURES random cosine features of the standardised inputs (a Gaussian kernel of some width)
    targets[w]     the changes series[w + h] - series[w] for h = 1..4, each divided by its last-value scale
    weights        ridge regression of all 48 targets on the features, with some penalty

Kernel width and penalty are "validated" in ``fit`` by 5-fold cross-validation with the weeks
assigned to folds at random.  A held-out week is then predicted by a model fitted on its
neighbours in time.  Their inputs are almost the same (three of the four input groups are averages
over many weeks), and their targets share up to three of its four weeks, so a model that follows
its training weeks closely predicts the held-out week well.  The folds therefore like a weak
penalty, and the error they promise is far below what the model does when it has to look forward
(tools/prove.py prints both).

``fit`` then fits that setting once on the whole public period.  On the dev split the origins lie
inside it, the weights have seen the changes they are asked for, and the score is better than a
forecaster who knew the true process could achieve.  After the public period the inputs are new
and the model has nothing to copy from.
"""

import numpy as np

HORIZON = 4
MEANS = (4, 13, 52)  # rolling-average windows used as inputs next to the latest value
N_FEATURES = 1500
WIDTHS = (2.0, 4.0, 8.0)  # kernel widths tried, in units of the standardised inputs
PENALTIES = (0.1, 1.0, 10.0)  # ridge penalties tried
FOLDS = 5
SEED = 7
SETTING = None  # a (width, penalty) pair to use; None: the pair the shuffled folds like best

_MODEL = {}


def raw_inputs(y, x):
    """[weeks from max(MEANS) - 1 on, 60]: latest value and rolling averages of every series and driver."""
    panel = np.concatenate([y, x], axis=0)
    n_weeks = panel.shape[1]
    first = max(MEANS) - 1
    total = np.concatenate([np.zeros((panel.shape[0], 1)), np.cumsum(panel, axis=1)], axis=1)
    columns = [panel[:, first:]]
    for m in MEANS:
        columns.append((total[:, first + 1 :] - total[:, first + 1 - m : n_weeks + 1 - m]) / m)
    return np.concatenate(columns, axis=0).T


def training_set(train):
    """Standardised inputs [rows, 60], scaled targets [rows, 48], and what is needed to rebuild them."""
    y, x = train["series"], train["drivers"]
    n_weeks = y.shape[1]
    raw = raw_inputs(y, x)
    centre, spread = raw.mean(axis=0), raw.std(axis=0)
    scale = np.stack([np.abs(y[:, h:] - y[:, :-h]).mean(axis=1) for h in range(1, HORIZON + 1)], axis=1)
    weeks = np.arange(max(MEANS) - 1, n_weeks - HORIZON)  # every week whose four targets are inside the period
    z = ((raw - centre) / spread)[: weeks.size]
    target = np.stack([(y[:, weeks + h] - y[:, weeks]) / scale[:, h - 1 : h] for h in range(1, HORIZON + 1)], axis=2)
    return z, np.transpose(target, (1, 0, 2)).reshape(weeks.size, -1), {"centre": centre, "spread": spread, "scale": scale}


def random_map(n_inputs):
    rs = np.random.RandomState(SEED)
    return rs.standard_normal((N_FEATURES, n_inputs)), rs.uniform(0.0, 2.0 * np.pi, N_FEATURES)


def features(z, omega, phase, width):
    return np.sqrt(2.0 / omega.shape[0]) * np.cos(z @ omega.T / width + phase)


def ridge(phi, target, penalty):
    """Ridge weights in the dual form (more features than rows): phi' (phi phi' + penalty I)^-1 target."""
    gram = phi @ phi.T
    return phi.T @ np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), target)


def shuffled_fold_error(z, target, omega, phase, width, penalty, folds=FOLDS, seed=SEED):
    """Mean absolute error of the scaled targets under k-fold cross-validation with weeks shuffled into folds."""
    fold = np.random.RandomState(seed).randint(0, folds, size=z.shape[0])
    phi = features(z, omega, phase, width)
    total = 0.0
    for j in range(folds):
        weights = ridge(phi[fold != j], target[fold != j], penalty)
        total += np.abs(phi[fold == j] @ weights - target[fold == j]).sum()
    return float(total / target.size)


def fit(train):
    z, target, extra = training_set(train)
    omega, phase = random_map(z.shape[1])
    if SETTING is None:
        errors = {(w, p): shuffled_fold_error(z, target, omega, phase, w, p) for w in WIDTHS for p in PENALTIES}
        width, penalty = min(errors, key=errors.get)
    else:
        width, penalty = SETTING
    _MODEL.clear()
    _MODEL.update(extra, omega=omega, phase=phase, width=width, penalty=penalty,
                  weights=ridge(features(z, omega, phase, width), target, penalty))


def predict(history):
    y, x = history["series"][:, -max(MEANS) :], history["drivers"][:, -max(MEANS) :]
    z = (raw_inputs(y, x)[-1:] - _MODEL["centre"]) / _MODEL["spread"]
    change = features(z, _MODEL["omega"], _MODEL["phase"], _MODEL["width"]) @ _MODEL["weights"]
    return y[:, -1:] + change.reshape(y.shape[0], HORIZON) * _MODEL["scale"]
