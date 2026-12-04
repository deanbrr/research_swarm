"""Write leave-one-year-out diagnostic candidates from template.py (fit() keeps the public table; predict()
trains on the public outcomes of every decision year except the current one)."""
src = open("template.py").read()
old_predict = src[src.index("def predict(history, current):"):]
new_predict = '''_TRAIN = {}


def fit(train):
    for k in train:
        _TRAIN[k] = np.array(train[k])


def predict(history, current):
    # DIAGNOSTIC ONLY: leave-one-year-out cross-validation on the public table, not walk-forward.
    n = current["deal_id"].shape[0]
    year = int(np.asarray(current["year"])[0])
    Xh, Sh = _features(_TRAIN)
    Xc, Sc = _features(current)
    centre = Xh.mean(axis=0)
    Xh = Xh - centre
    Xc = Xc - centre
    Ah = np.column_stack([np.ones(Xh.shape[0]), Xh, Sh])
    Ac = np.column_stack([np.ones(n), Xc, Sc])
    pm = np.array([_PRIOR[k][0] for k in _ORDER])
    ps = np.maximum(np.array([_PRIOR[k][1] for k in _ORDER]) * _SD_SCALE, _TINY)
    mean = np.concatenate([[np.log(_BASE_RATE / (1.0 - _BASE_RATE))], pm, np.zeros(8)])
    sd = np.concatenate([[_INTERCEPT_SD], ps, np.full(8, max(_SECTOR_SD * _SD_SCALE, _TINY))])
    loss = np.asarray(_TRAIN["loss"], float)
    known = np.isfinite(loss) & (np.asarray(_TRAIN["year"]) != year)
    b, cov = _map_fit(Ah[known], loss[known], mean, sd)
    eta = Ac @ b
    var = np.einsum("ij,jk,ik->i", Ac, cov, Ac)
    p = _sigmoid(eta / np.sqrt(1.0 + np.pi * var / 8.0))
    return np.clip(p, 0.001, 0.999)
'''
base = src.replace(old_predict, new_predict)


def variant(name, reps):
    s = base
    for a, b in reps:
        assert s.count(a) == 1, (name, a, s.count(a))
        s = s.replace(a, b)
    open(name, "w", newline="\n").write(s)
    print("wrote", name)


variant("cv_sd1.py", [])
variant("cv_sd2.py", [("_SD_SCALE = 1.0", "_SD_SCALE = 2.0")])
variant("cv_sd05.py", [("_SD_SCALE = 1.0", "_SD_SCALE = 0.5")])
variant("cv_sd4.py", [("_SD_SCALE = 1.0", "_SD_SCALE = 4.0")])
variant("cv_nosec.py", [("_SECTOR_SD = 0.25", "_SECTOR_SD = 0.0")])
variant("cv_nodfr.py", [('"dfr": (0.35, 0.25),', '"dfr": (0.0, 0.0),')])
