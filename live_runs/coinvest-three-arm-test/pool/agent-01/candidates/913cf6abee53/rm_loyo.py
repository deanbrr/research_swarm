"""Co-investment loss probability: penalised (prior-centred) logistic / cumulative-logit refit each quarter.

Borrowing of the published claims follows clinical-trial practice for historical evidence:
  * each claim is a normal prior on one coefficient (or on one linear combination of coefficients),
    centred at its shrunk log odds ratio, with variance s^2 + 2 tau^2 (single-source predictive prior);
  * robust mixture: a claim keeps its tight prior only as long as the resolved deals do not contradict it;
  * one common calibration slope for all claims (recalibration before re-estimation);
  * the fit is the posterior mode (penalised likelihood), recomputed from the resolved deals every quarter.
"""
import numpy as np

# CFG-BEGIN
CFG = dict(
    mode='loyo',
    centre='claims',
    lev_split=False,
    ordinal=False,
    omega=0.2,
    commensurate=False,
    sector_sd=0.0,
    sponsor_sd=0.0,
    tau=(0.25, 0.35, 0.5),
    shrink_centre=True,
    combo_n10=True,
    icpt_pseudo=10.0,
    own_days_sd=0.3,
    robust=True,
    tau_tight=0.1,
    vague_sd=0.5,
    w_tight=(0.8, 0.6, 0.4),
    slope_sd=0.3,
    slope_mean=1.0,
)
# CFG-END

_LN = np.log
# cue: (ln odds ratio of the note, sample of the note, provenance class 0 keep / 1 discount / 2 discount most)
_CLAIM = {
    "resp": (_LN(1.5), 2300.0, 0),          # N01
    "noreq": (_LN(0.65), 2300.0, 1),        # N09 (the data of N01 again)
    "synd": (_LN(2.5), 64.0, 2),            # N02 (one investor's log)
    "quart": (_LN(2.2) / 3.0, 3100.0, 0),   # N03
    "first": (_LN(0.7), 410.0, 2),          # N04 (growth investments)
    "lev": (_LN(1.5), 880.0, 1),            # N05 unsplit: its sample covers three sectors only
    "lev_in": (_LN(1.5), 880.0, 0),         # N05 inside its three sectors
    "lev_out": (_LN(1.5), 880.0, 1),        # N05 carried outside its sample
    "price": (_LN(1.4), 2700.0, 0),         # N07
    "roll": (_LN(0.8), 520.0, 2),           # N08 (survey)
    "days": (_LN(1.4), 1150.0, 1),          # N10 (unadjusted)
    "dfr": (_LN(1.6), 2900.0, 0),           # N11
    "gp": (_LN(0.45), 48.0, 2),             # N12
}
_N05_SECTORS = (1, 4, 6)
_BASE_RATE = 0.30          # PROBLEM.md: a constant equal to the loss rate scores about -0.21
_CUTS = (1.0, 1.35, 1.8)   # cut points of the multiple for the ordinal likelihood; the first is the loss
_ZK = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
_MK = np.array([0.50, 0.55, 0.63, 0.74, 0.85, 0.92, 0.96, 0.98])

_STATE = {"train": None, "cache": {}, "fallbacks": 0, "last": None, "weights": None}


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _cue_names():
    names = ["resp", "noreq", "synd", "quart", "first"]
    names += ["lev_in", "lev_out"] if CFG["lev_split"] else ["lev"]
    names += ["price", "roll", "days", "dfr", "gp"]
    return names


def _cues(d):
    f = {}
    rd = np.asarray(d["response_days"], float)
    mis = np.isnan(rd)
    f["resp"] = np.where(mis, 0.0, np.log2(np.maximum(np.where(mis, 6.0, rd), 0.5) / 6.0))
    f["noreq"] = mis.astype(float)
    f["synd"] = np.log2(np.maximum(np.asarray(d["syndicate_breadth"], float), 1.0) / 2.0)
    q = np.asarray(d["sponsor_prior_quartile"], float)
    qm = np.isnan(q)
    f["quart"] = np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5)
    f["first"] = qm.astype(float)
    lev = np.asarray(d["leverage"], float) - 5.0
    lev = np.where(np.isnan(lev), 0.0, lev)
    in3 = np.isin(np.asarray(d["sector"]), _N05_SECTORS)
    f["lev"] = lev
    f["lev_in"] = np.where(in3, lev, 0.0)
    f["lev_out"] = np.where(in3, 0.0, lev)
    em = np.asarray(d["entry_multiple"], float)
    sm = np.asarray(d["sector_median_multiple"], float)
    pr = np.log(np.maximum(em, 0.1) / np.maximum(sm, 0.1)) / np.log(1.25)
    f["price"] = np.where(np.isnan(pr), 0.0, pr)
    r = np.asarray(d["management_rollover"], float)
    rm = np.isnan(r)
    f["roll"] = np.where(rm, 0.0, (np.where(rm, 35.0, r) - 35.0) / 10.0)
    f["days"] = -np.log2(np.maximum(np.asarray(d["days_to_decide"], float), 1.0) / 15.0)
    dfr = np.asarray(d["deal_to_fund_ratio"], float)
    f["dfr"] = (np.clip(np.where(np.isnan(dfr), 0.1, dfr), 0.10, 0.20) - 0.10) / 0.05
    gp = np.asarray(d["gp_commitment"], float)
    f["gp"] = np.log2(np.maximum(np.where(np.isnan(gp), 2.0, gp), 0.05) / 2.0)
    return f, in3


def _design(d, sponsors):
    """Columns: claim cues, then sector effects, then sponsor effects (no intercept)."""
    f, in3 = _cues(d)
    names = _cue_names()
    cols = [f[k] for k in names]
    n = cols[0].shape[0]
    if CFG["sector_sd"] > 0:
        sec = np.asarray(d["sector"])
        for s in range(8):
            cols.append((sec == s).astype(float))
    if CFG["sponsor_sd"] > 0:
        sp = np.asarray(d["sponsor"])
        for s in sponsors:
            cols.append((sp == s).astype(float))
    return np.column_stack(cols) if n else np.zeros((0, len(cols))), in3


def _claims_info(Xall, in3_all):
    """What the notes give for each cue: s^2 (sampling variance of the claim), shrunk centre, class,
    and for N10 the combination of coefficients that a univariable comparison estimates."""
    names = _cue_names()
    pc = len(names)
    p = Xall.shape[1]
    C = Xall[:, :pc]
    n = C.shape[0]
    s2 = np.zeros(pc)
    centre = np.zeros(pc)
    cls = np.zeros(pc, int)
    for j, k in enumerate(names):
        y, ns, cl = _CLAIM[k]
        if k == "lev_in" and in3_all.sum() > 5:
            rv = float(np.var(C[in3_all, j]))
        else:
            others = np.column_stack([np.ones(n)] + [C[:, i] for i in range(pc) if i != j])
            res = C[:, j] - others @ np.linalg.lstsq(others, C[:, j], rcond=None)[0]
            rv = float(np.var(res))
        rv = max(rv, 0.02)
        s2[j] = 1.0 / (ns * 0.21 * rv)
        z = abs(y) / np.sqrt(s2[j])
        mult = float(np.interp(z, _ZK, _MK)) if CFG["shrink_centre"] else 1.0
        centre[j] = mult * y
        cls[j] = cl
    jd = names.index("days")
    xd = C[:, jd] - C[:, jd].mean()
    c = np.zeros(p)
    for i in range(pc):
        c[i] = float(((C[:, i] - C[:, i].mean()) @ xd) / max(xd @ xd, 1e-9))
    c[jd] = 1.0
    return dict(names=names, pc=pc, p=p, s2=s2, centre=centre, cls=cls, jd=jd, combo=c)


def _add_other_priors(P, info):
    q = info["pc"]
    p = info["p"]
    if CFG["sector_sd"] > 0:
        for s in range(8):
            P[q + s, q + s] = 1.0 / CFG["sector_sd"] ** 2
        q += 8
    if CFG["sponsor_sd"] > 0:
        for s in range(q, p):
            P[s, s] = 1.0 / CFG["sponsor_sd"] ** 2
    return P


def _assemble_plain(info, v=None):
    """Independent normal priors, variance s^2 + 2 tau^2 by class. Penalty 0.5 b'Pb - h'b."""
    pc, p = info["pc"], info["p"]
    s2, centre, cls, jd = info["s2"], info["centre"], info["cls"], info["jd"]
    tau2 = np.array([CFG["tau"][c] ** 2 for c in cls])
    if v is None:
        v = s2 + 2.0 * tau2
    P = np.zeros((p, p))
    h = np.zeros(p)
    zero = CFG["centre"] == "zero"
    for j in range(pc):
        if j == jd and CFG["combo_n10"] and not zero:
            c = info["combo"]
            P += np.outer(c, c) / v[j]
            h += c * centre[j] / v[j]
            P[j, j] += 1.0 / CFG["own_days_sd"] ** 2
        else:
            P[j, j] += 1.0 / v[j]
            h[j] += 0.0 if zero else centre[j] / v[j]
    return _add_other_priors(P, info), h, v, tau2


def _local_fit(X, y, years):
    """Fit without the claims (N(0, 2^2) ridge only) and its variance, the larger of model and year-clustered."""
    n, p = X.shape
    a, b, H = _fit_binary(X, y, np.eye(p) * 0.25, np.zeros(p))
    Hi = np.linalg.inv(H)
    V = Hi.copy()
    uy = np.unique(years)
    if len(uy) >= 4:
        Z = np.column_stack([np.ones(n), X])
        mu = _sig(Z @ np.r_[a, b])
        S = Z * (y - mu)[:, None]
        B = np.zeros_like(H)
        for t in uy:
            s = S[years == t].sum(0)
            B += np.outer(s, s)
        Vc = Hi @ B @ Hi * (len(uy) / (len(uy) - 1.0))
        dg = np.maximum(np.diag(Vc), np.diag(Hi))
        V = Vc + np.diag(dg - np.diag(Vc))
    return b, V[1:, 1:]


def _assemble_robust(info, X, y, years):
    """Robust mixture prior per claim: tight N(centre, s^2 + 2 tau_tight^2) with prior weight by provenance,
    vague N(0, vague_sd^2). The posterior weight of the tight part comes from the local estimate; the two
    quadratic penalties are then mixed with that weight. A common slope multiplies all centres."""
    pc, p = info["pc"], info["p"]
    s2, centre, cls, jd = info["s2"], info["centre"], info["cls"], info["jd"]
    n = X.shape[0]
    vt = s2 + 2.0 * CFG["tau_tight"] ** 2
    vv = CFG["vague_sd"] ** 2
    w = np.array([CFG["w_tight"][c] for c in cls], float)
    lam = CFG["slope_mean"]
    if n >= 20 and y.sum() >= 3 and (n - y.sum()) >= 3:
        b, V = _local_fit(X, y, years)
        for j in range(pc):
            if j == jd:
                continue
            var = max(float(V[j, j]), 1e-6)
            dt = (b[j] - lam * centre[j]) ** 2 / (vt[j] + var)
            dv = b[j] ** 2 / (vv + var)
            lt = np.log(w[j]) - 0.5 * dt - 0.5 * np.log(vt[j] + var)
            lv = np.log(1.0 - w[j]) - 0.5 * dv - 0.5 * np.log(vv + var)
            w[j] = 1.0 / (1.0 + np.exp(np.clip(lv - lt, -50.0, 50.0)))
    _STATE["weights"] = w.copy()
    veff = np.zeros(pc)
    meff = np.zeros(pc)
    for j in range(pc):
        if j == jd:
            veff[j] = CFG["own_days_sd"] ** 2
            meff[j] = 0.0
        else:
            prec = w[j] / vt[j] + (1.0 - w[j]) / vv
            veff[j] = 1.0 / prec
            meff[j] = veff[j] * w[j] * centre[j] / vt[j]
    # common slope: b = lambda * meff + d, lambda ~ N(slope_mean, slope_sd^2), d ~ N(0, veff)
    Sig = np.diag(veff) + CFG["slope_sd"] ** 2 * np.outer(meff, meff)
    Pc = np.linalg.inv(Sig)
    P = np.zeros((p, p))
    h = np.zeros(p)
    P[:pc, :pc] = Pc
    h[:pc] = Pc @ (lam * meff)
    if CFG["combo_n10"]:
        c = info["combo"]
        v10 = s2[jd] + 2.0 * CFG["tau"][1] ** 2
        P += np.outer(c, c) / v10
        h += c * centre[jd] / v10
    return _add_other_priors(P, info), h


def _icpt_prior():
    m = float(np.log(_BASE_RATE / (1.0 - _BASE_RATE)))
    prec = CFG["icpt_pseudo"] * 0.21
    return m, prec


def _fit_binary(X, y, P, h, b_start=None, fixed_b=None):
    """Posterior mode of logit P(loss) = a + X b. Returns (a, b, H)."""
    n, p = X.shape
    m0, pr0 = _icpt_prior()
    Z = np.column_stack([np.ones(n), X])
    PP = np.zeros((p + 1, p + 1))
    PP[1:, 1:] = P
    PP[0, 0] = pr0
    hh = np.zeros(p + 1)
    hh[1:] = h
    hh[0] = pr0 * m0
    ps = CFG["icpt_pseudo"]
    rate = (y.sum() + ps * _BASE_RATE) / (n + ps) if (n + ps) > 0 else _BASE_RATE
    rate = min(max(rate, 0.02), 0.98)
    th = np.zeros(p + 1)
    th[0] = np.log(rate / (1 - rate))
    if fixed_b is not None:
        # prior-only: coefficients fixed, intercept fitted
        off = X @ fixed_b
        a = th[0] - (off.mean() if n else 0.0)
        for _ in range(50):
            mu = _sig(a + off)
            g = np.sum(y - mu) - pr0 * (a - m0)
            H = np.sum(mu * (1 - mu)) + pr0 + 1e-9
            step = g / H
            a += step
            if abs(step) < 1e-10:
                break
        return a, fixed_b, None
    if b_start is not None:
        th[1:] = b_start
        th[0] -= float((X @ b_start).mean()) if n else 0.0

    def logpost(t):
        eta = Z @ t
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * t @ PP @ t + hh @ t)

    cur = logpost(th)
    H = PP + 1e-9 * np.eye(p + 1)
    for _ in range(100):
        mu = _sig(Z @ th)
        g = Z.T @ (y - mu) - PP @ th + hh
        H = (Z * (mu * (1 - mu))[:, None]).T @ Z + PP + 1e-9 * np.eye(p + 1)
        step = np.linalg.solve(H, g)
        t = 1.0
        new = th + step
        val = logpost(new)
        while val < cur - 1e-12 and t > 1e-4:
            t *= 0.5
            new = th + t * step
            val = logpost(new)
        th, cur = new, val
        if np.max(np.abs(t * step)) < 1e-9:
            break
    return th[0], th[1:], H


def _fit_ordinal(X, mult, P, h, pd, b_start):
    """Cumulative logit on the multiple: P(m < cut_k) = sig(a_k + x b + [k>=1] x_d d), d ~ N(0, omega^2).
    pd = number of leading columns that get an upper-cut deviation. Returns (a_0, b)."""
    n, p = X.shape
    K = len(_CUTS)
    om = CFG["omega"]
    nd = pd if om > 0 else 0
    T = K + p + nd
    cat = np.searchsorted(np.asarray(_CUTS), mult, side="right")   # 0 = loss ... K = top
    m0, pr0 = _icpt_prior()
    PP = np.zeros((T, T))
    hh = np.zeros(T)
    PP[K:K + p, K:K + p] = P
    hh[K:K + p] = h
    PP[0, 0] = pr0
    hh[0] = pr0 * m0
    for k in range(1, K):
        PP[k, k] = 0.25            # weak N(0, 2^2) on the upper cut intercepts
    for j in range(nd):
        PP[K + p + j, K + p + j] = 1.0 / om ** 2
    Zs = []
    for k in range(K):
        Zk = np.zeros((n, T))
        Zk[:, k] = 1.0
        Zk[:, K:K + p] = X
        if k >= 1 and nd:
            Zk[:, K + p:] = X[:, :nd]
        Zs.append(Zk)
    th = np.zeros(T)
    off = float((X @ b_start).mean()) if n else 0.0
    for k in range(K):
        fr = (np.sum(cat <= k) + 2.0 * (0.3 + 0.2 * k)) / (n + 2.0)
        fr = min(max(fr, 0.02), 0.98)
        th[k] = np.log(fr / (1 - fr)) - off
    th[K:K + p] = b_start

    def parts(t):
        return [np.zeros(n)] + [_sig(Z @ t) for Z in Zs] + [np.ones(n)]

    def logpost(t):
        Gm = np.column_stack(parts(t))
        pr = Gm[np.arange(n), cat + 1] - Gm[np.arange(n), cat]
        if np.any(pr <= 1e-10):
            return -np.inf
        return float(np.sum(np.log(pr)) - 0.5 * t @ PP @ t + hh @ t)

    cur = logpost(th)
    if not np.isfinite(cur):
        return float("nan"), np.full(p, np.nan)
    for _ in range(100):
        G = parts(th)
        g = [np.zeros(n)] + [G[k + 1] * (1 - G[k + 1]) for k in range(K)] + [np.zeros(n)]
        grad = -PP @ th + hh
        info = PP + 1e-9 * np.eye(T)
        for c in range(K + 1):
            D = np.zeros((n, T))
            if c < K:
                D += g[c + 1][:, None] * Zs[c]
            if c >= 1:
                D -= g[c][:, None] * Zs[c - 1]
            pr = np.maximum(G[c + 1] - G[c], 1e-8)
            info += D.T @ (D / pr[:, None])
            sel = cat == c
            if sel.any():
                grad += D[sel].T @ (1.0 / pr[sel])
        step = np.linalg.solve(info, grad)
        t = 1.0
        new = th + step
        val = logpost(new)
        while (not np.isfinite(val) or val < cur - 1e-12) and t > 1e-5:
            t *= 0.5
            new = th + t * step
            val = logpost(new)
        if not np.isfinite(val) or val < cur - 1e-12:
            break
        th, cur = new, val
        if np.max(np.abs(t * step)) < 1e-8:
            break
    return th[0], th[K:K + p]


def _commensurate(info, X, y, years):
    """Conflict-adaptive variance (closed form): data can only take weight away from a claim."""
    pc = info["pc"]
    s2, centre, cls, jd = info["s2"], info["centre"], info["cls"], info["jd"]
    tau2 = np.array([CFG["tau"][c] ** 2 for c in cls])
    v = s2 + 2.0 * tau2
    n = X.shape[0]
    if n < 30 or y.sum() < 5 or (n - y.sum()) < 5:
        return v
    b, V = _local_fit(X, y, years)
    for j in range(pc):
        if j == jd and CFG["combo_n10"]:
            c = info["combo"]
            loc = float(c @ b)
            var = float(c @ V @ c)
        else:
            loc = float(b[j])
            var = float(V[j, j])
        extra = (loc - centre[j]) ** 2 - var - s2[j]
        v[j] = s2[j] + max(2.0 * tau2[j], min(max(extra, 0.005), 200.0))
    return v


def _model(feat_all, feat_res, loss, mult, years):
    """Fit on resolved deals; return a function that maps a table of deals to probabilities."""
    sponsors = []
    if CFG["sponsor_sd"] > 0:
        sponsors = sorted(set(int(s) for s in np.asarray(feat_res["sponsor"])))
    Xall, in3_all = _design(feat_all, sponsors)
    info = _claims_info(Xall, in3_all)
    X, _ = _design(feat_res, sponsors)
    n = X.shape[0]
    pc = info["pc"]
    if CFG["robust"]:
        P, h = _assemble_robust(info, X, loss, years)
    else:
        v = _commensurate(info, X, loss, years) if (CFG["commensurate"] and n) else None
        P, h, _, _ = _assemble_plain(info, v)
    b_prior = np.linalg.solve(P + 1e-9 * np.eye(P.shape[0]), h)
    if CFG["centre"] == "prior_only":
        a, b, _ = _fit_binary(X, loss, P, h, fixed_b=b_prior)
    else:
        a, b, _ = _fit_binary(X, loss, P, h, b_start=b_prior)
        if CFG["ordinal"] and n >= 8:
            ok = ~np.isnan(mult)
            if ok.sum() >= 8:
                pd = pc + (8 if CFG["sector_sd"] > 0 else 0)
                a2, b2 = _fit_ordinal(X[ok], mult[ok], P, h, pd, b)
                if np.all(np.isfinite(b2)) and np.isfinite(a2):
                    a, b = a2, b2
    _STATE["last"] = (float(a), np.array(b, float))

    def score(d):
        Xn, _ = _design(d, sponsors)
        return np.clip(_sig(a + Xn @ b), 0.01, 0.99)

    return score


def fit(train):
    if CFG["mode"] == "loyo":
        _STATE["train"] = {k: np.asarray(v).copy() for k, v in train.items()}


def predict(history, current):
    n = np.asarray(current["deal_id"]).shape[0]
    try:
        if CFG["mode"] == "loyo" and _STATE["train"] is not None:
            # DIAGNOSTIC ONLY (dev split): the public table minus the scored decision year
            tr = _STATE["train"]
            yr = int(np.asarray(current["year"])[0])
            if yr not in _STATE["cache"]:
                loss = np.asarray(tr["loss"], float)
                keep = (~np.isnan(loss)) & (np.asarray(tr["year"]) != yr)
                res = {k: np.asarray(v)[keep] for k, v in tr.items()}
                _STATE["cache"][yr] = _model(tr, res, loss[keep], np.asarray(tr["multiple"], float)[keep],
                                             np.asarray(tr["year"])[keep])
            return _STATE["cache"][yr](current)
        loss = np.asarray(history["loss"], float)
        keep = ~np.isnan(loss)
        keys = [k for k in current.keys()]
        feat_all = {k: np.concatenate([np.asarray(history[k]), np.asarray(current[k])]) for k in keys}
        res = {k: np.asarray(history[k])[keep] for k in keys}
        mult = np.asarray(history["multiple"], float)[keep]
        years = np.asarray(history["year"])[keep]
        score = _model(feat_all, res, loss[keep], mult, years)
        out = np.asarray(score(current), float)
        if out.shape != (n,) or not np.all(np.isfinite(out)):
            raise ValueError("bad output")
        return out
    except Exception:
        _STATE["fallbacks"] += 1
        loss = np.asarray(history["loss"], float)
        known = ~np.isnan(loss)
        rate = (loss[known].sum() + 10 * _BASE_RATE) / (known.sum() + 10)
        return np.full(n, float(min(max(rate, 0.01), 0.99)))
