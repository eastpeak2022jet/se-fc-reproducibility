"""Grouped source-site training and prediction for the additive edge model."""
from __future__ import annotations

import hashlib
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .sefc.data import EdgeStandardizer
from .sefc.fc import vectorize_upper_triangular_numpy
from .sefc.utils import parse_float_list, parse_int_list

# Evaluation grid: exact multiples of 0.01 on [-12, 12]; GRID[IDX0] == 0.0 exactly.
GRID_HALF = 12.0
INV_STEP = 100.0
NG = int(2 * GRID_HALF * INV_STEP) + 1
IDX0 = int(GRID_HALF * INV_STEP)
GRID = (np.arange(NG, dtype=np.float64) - IDX0) / INV_STEP


# ----------------------------------------------------------------------------- grid helpers
def grid_position(d):
    """Lower grid index and interpolation fraction. d = 0 maps to (IDX0, 0.0) exactly."""
    x = (np.clip(np.asarray(d, dtype=np.float64), -GRID_HALF, GRID_HALF) + GRID_HALF) * INV_STEP
    lo = np.minimum(x.astype(np.int64), NG - 2)
    return lo, x - lo


def eval_bases(phi_grid, lo, fr):
    """Linear interpolation of grid bases. phi_grid (NG, K); lo, fr (...). Returns (..., K)."""
    return phi_grid[lo] * (1.0 - fr)[..., None] + phi_grid[lo + 1] * fr[..., None]


def grid_weights(d):
    idx = np.rint((np.clip(d, -GRID_HALF, GRID_HALF) + GRID_HALF) * INV_STEP).astype(np.int64).ravel()
    w = np.bincount(idx, minlength=NG).astype(np.float64)
    return w / w.sum()


def normalize_bases(P, omega):
    """Zero at t=0, remove the omega-weighted linear component, unit omega-RMS per basis."""
    P0 = P - P[IDX0]
    tw = omega * GRID
    c = float(tw @ GRID)
    P1 = P0 - np.outer(GRID, (tw @ P0) / c)
    rho = np.sqrt((omega[:, None] * P1 ** 2).sum(0)) + 1e-12
    return P1 / rho, (tw, c, rho)


def normalize_backward(dPhi, Phi, omega, cache):
    tw, c, rho = cache
    dP1 = (dPhi - omega[:, None] * Phi * (dPhi * Phi).sum(0)) / rho
    dP0 = dP1 - np.outer(tw, GRID @ dP1) / c
    dP = dP0.copy()
    dP[IDX0] -= dP0.sum(0)
    return dP


def target_shapes(K):
    t = GRID
    shapes = [
        np.abs(t),                                          # deviation in either direction
        np.maximum(t - 1, 0) - np.maximum(-t - 1, 0),       # amplified tails (odd)
        np.maximum(np.abs(t) - 1, 0),                       # extremes only (even)
        np.clip(t, -1, 1),                                  # saturation (odd)
    ]
    if K > len(shapes):
        raise ValueError("K must be <= 4 for the pretraining targets")
    return np.stack(shapes[:K], 1)


# ----------------------------------------------------------------------------- basis MLP
class BasisMLP:
    """Shared 1 -> hidden -> K tanh network, only ever evaluated on GRID."""

    def __init__(self, K, hidden=32, seed=0):
        rng = np.random.default_rng(seed)
        centers = rng.uniform(-4.0, 4.0, hidden)
        self.W1 = rng.normal(0.0, 1.5, hidden)
        self.b1 = -self.W1 * centers
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, K))
        self.K = K
        self._m = [np.zeros_like(p) for p in self.params()]
        self._v = [np.zeros_like(p) for p in self.params()]
        self._t = 0

    def params(self):
        return [self.W1, self.b1, self.W2]

    def forward(self):
        hid = np.tanh(GRID[:, None] * self.W1[None, :] + self.b1[None, :])
        return hid @ self.W2, hid

    def backward(self, hid, dP):
        dpre = (dP @ self.W2.T) * (1.0 - hid ** 2)
        return [(dpre * GRID[:, None]).sum(0), dpre.sum(0), hid.T @ dP]

    def adam(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        for p, g, m, v in zip(self.params(), grads, self._m, self._v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= lr * (m / (1 - b1 ** self._t)) / (np.sqrt(v / (1 - b2 ** self._t)) + eps)

    def reset_optimizer(self):
        self._m = [np.zeros_like(p) for p in self.params()]
        self._v = [np.zeros_like(p) for p in self.params()]
        self._t = 0

    def bases(self, omega):
        P, hid = self.forward()
        Phi, cache = normalize_bases(P, omega)
        return Phi, hid, cache

    def pretrain(self, omega, steps=1500, lr=1e-2):
        nu = 0.5 * omega + 0.5 * (np.abs(GRID) <= 6.0) / (np.abs(GRID) <= 6.0).sum()
        target, _ = normalize_bases(target_shapes(self.K), omega)
        for _ in range(steps):
            Phi, hid, cache = self.bases(omega)
            dPhi = 2.0 * nu[:, None] * (Phi - target)
            self.adam(self.backward(hid, normalize_backward(dPhi, Phi, omega, cache)), lr)
        self.reset_optimizer()
        Phi, _, _ = self.bases(omega)
        r2 = 1.0 - (nu[:, None] * (Phi - target) ** 2).sum(0) / (nu[:, None] * target ** 2).sum(0)
        return r2


_PRETRAIN_CACHE: dict = {}


def pretrained_mlp(K, hidden, seed, omega):
    """BasisMLP pretrained on omega. Pretraining is deterministic in (K, hidden, seed, omega), so the result is
    cached: the fixed and learned families of the same split reuse it (identical weights, half the work)."""
    key = (K, hidden, seed, hashlib.sha1(np.ascontiguousarray(omega).tobytes()).hexdigest())
    mlp = BasisMLP(K, hidden=hidden, seed=seed)
    hit = _PRETRAIN_CACHE.get(key)
    if hit is None:
        r2 = mlp.pretrain(omega)
        _PRETRAIN_CACHE[key] = ([p.copy() for p in mlp.params()], r2.copy())
        while len(_PRETRAIN_CACHE) > 64:
            _PRETRAIN_CACHE.pop(next(iter(_PRETRAIN_CACHE)))
        return mlp, r2
    for p, saved in zip(mlp.params(), hit[0]):
        p[...] = saved
    mlp.reset_optimizer()
    return mlp, hit[1].copy()


# ----------------------------------------------------------------------------- additive model
class ShapeModel:
    """Frozen snapshot: everything needed to predict and explain."""

    def __init__(self, w, A, b, Phi, s):
        self.w, self.A, self.b, self.Phi, self.s = w, A, float(b), Phi, s

    @property
    def K(self):
        return 0 if self.A is None else self.A.shape[1]

    def margin(self, d, chunk=256):
        out = d @ self.w + self.b
        if self.K:
            for i in range(0, len(d), chunk):
                lo, fr = grid_position(d[i:i + chunk])
                out[i:i + chunk] += self.s * np.einsum("nek,ek->n", eval_bases(self.Phi, lo, fr), self.A)
        return out

    def contributions(self, d):
        e = d * self.w[None, :]
        if self.K:
            lo, fr = grid_position(d)
            e = e + self.s * np.einsum("nek,ek->ne", eval_bases(self.Phi, lo, fr), self.A)
        return e

    def edge_shape_indices(self, omega):
        """Per edge: fraction of response energy that is nonlinear, and correlation of the nonlinear part with |t|."""
        lin_energy = self.w ** 2 * float(omega @ GRID ** 2)
        if not self.K:
            z = np.zeros_like(self.w)
            return z, z
        M = self.Phi.T @ (omega[:, None] * self.Phi)
        nl_energy = self.s ** 2 * np.einsum("ek,kl,el->e", self.A, M, self.A)
        frac = nl_energy / np.maximum(lin_energy + nl_energy, 1e-300)
        absc = np.abs(GRID) - float(omega @ np.abs(GRID))
        proj = self.s * self.A @ (self.Phi.T @ (omega * absc))
        denom = np.sqrt(np.maximum(nl_energy, 1e-300) * float(omega @ absc ** 2))
        return frac, proj / denom


def design(d, Phi, s):
    if Phi is None:
        return d
    lo, fr = grid_position(d)
    B = eval_bases(Phi, lo, fr)
    return np.concatenate([d] + [s * B[:, :, k] for k in range(B.shape[2])], axis=1)


def design_blocks(d, Phi, s):
    """Column blocks of the design [d, s*phi_1(d), ..., s*phi_K(d)] (never concatenated)."""
    if Phi is None:
        return [d]
    lo, fr = grid_position(d)
    B = eval_bases(Phi, lo, fr)
    return [d] + [s * B[:, :, k] for k in range(B.shape[2])]


class LinearFit:
    """Minimal sklearn-like result (coef_, intercept_, decision_function)."""

    def __init__(self, coef, intercept):
        self.coef_ = np.asarray(coef, dtype=np.float64)[None, :]
        self.intercept_ = np.array([float(intercept)])

    def decision_function(self, X):
        return X @ self.coef_[0] + self.intercept_[0]


def dual_newton(Kmat, ys, cw, C, tol=1e-13, max_iter=200):
    """L2 logistic regression with sklearn's objective
           0.5*||beta||^2 + C * sum_i cw_i * log(1 + exp(-ys_i * (x_i . beta + b)))      (b unpenalized)
    solved by Newton's method in the n-dimensional dual: beta = X^T alpha, Kmat = X X^T (representer theorem).
    Same unique optimum as sklearn's lbfgs, reached to machine precision. Returns alpha, b, iterations."""
    n = len(ys)
    alpha, b = np.zeros(n), 0.0
    Ka, f = np.zeros(n), np.zeros(n)
    J = C * float(cw @ np.logaddexp(0.0, -ys * f))
    diag = np.arange(n)
    it = 0
    for it in range(1, max_iter + 1):
        sig = expit(-ys * f)
        lp = -ys * sig                      # d loss / d margin
        Wd = cw * sig * (1.0 - sig)         # cw * d2 loss / d margin2
        r = alpha + C * cw * lp             # primal gradient = X^T r
        gb = float(cw @ lp)                 # intercept gradient / C
        M = np.empty((n + 1, n + 1))
        M[:n, :n] = (C * Wd)[:, None] * Kmat
        M[diag, diag] += 1.0
        M[:n, n] = C * Wd
        M[n, :n] = Wd @ Kmat
        M[n, n] = Wd.sum()
        rhs = np.concatenate([-r, [-gb]])
        try:
            step = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(M, rhs, rcond=None)[0]
        da, db = step[:n], float(step[n])
        Kda = Kmat @ da
        slope = float((Kmat @ r) @ da) + C * gb * db       # directional derivative (<= 0)
        if -slope <= tol * max(1.0, abs(J)):
            break
        t = 1.0
        while True:
            Ka_new = Ka + t * Kda
            f_new = Ka_new + (b + t * db)
            a_new = alpha + t * da
            J_new = 0.5 * float(a_new @ Ka_new) + C * float(cw @ np.logaddexp(0.0, -ys * f_new))
            if J_new <= J + 1e-4 * t * slope or t < 1e-12:
                break
            t *= 0.5
        alpha, Ka, b, f, J = a_new, Ka_new, b + t * db, f_new, J_new
    return alpha, b, it


def fit_lr_blocks(blocks, y, c_list, solver="dual"):
    """One LinearFit per C for the design made of `blocks` (list of (n, p_b) arrays).
    'dual' builds the kernel once and reuses it for every C; 'sklearn' reproduces the original runs."""
    if solver == "sklearn":
        X = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        out = []
        for C in c_list:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=10000, tol=1e-6).fit(X, y)
            out.append(LinearFit(clf.coef_.ravel(), clf.intercept_[0]))
        return out
    if solver != "dual":
        raise ValueError(f"unknown solver {solver}")
    Kmat = blocks[0] @ blocks[0].T
    for blk in blocks[1:]:
        Kmat += blk @ blk.T
    ys = 2.0 * np.asarray(y) - 1.0
    cw = balanced_weights(np.asarray(y))
    out = []
    for C in c_list:
        alpha, b, _ = dual_newton(Kmat, ys, cw, C)
        out.append(LinearFit(np.concatenate([blk.T @ alpha for blk in blocks]), b))
    return out


def fit_lr(X, y, C, solver="dual"):
    return fit_lr_blocks([X], y, [C], solver)[0]


def fit_snapshots(d, y, Phi, c_list, s, solver="dual"):
    """ShapeModel per C for the design [d, s*phi(d)] (kernel computed once)."""
    E = d.shape[1]
    return [snapshot(fit, E, Phi, s) for fit in fit_lr_blocks(design_blocks(d, Phi, s), y, c_list, solver)]


def snapshot(clf, E, Phi, s):
    coef = clf.coef_.ravel()
    A = None if Phi is None else coef[E:].reshape(Phi.shape[1], E).T.copy()
    return ShapeModel(coef[:E].copy(), A, clf.intercept_[0], None if Phi is None else Phi.copy(), s)


def balanced_weights(y):
    counts = np.bincount(y, minlength=2).astype(np.float64)
    return (len(y) / (2.0 * np.maximum(counts, 1.0)))[y]


def weighted_logloss(m, y, cw):
    return float((cw * np.logaddexp(0.0, -(2 * y - 1) * m)).sum() / cw.sum())


def grid_histograms(lo, fr, A):
    """V[i, g, k] = sum_j A_jk * (interpolation weight of d_ij on grid point g).
    With A fixed, sum_j A_jk * phi_k(d_ij) = V[i, :, k] @ Phi[:, k] exactly, for any bases Phi."""
    n, E = lo.shape
    base = (np.arange(n, dtype=np.int64) * NG)[:, None]
    i0 = (lo + base).ravel()
    w0, w1 = (1.0 - fr).ravel(), fr.ravel()
    V = np.empty((n, NG, A.shape[1]))
    for k in range(A.shape[1]):
        a = np.broadcast_to(A[:, k], (n, E)).ravel()
        V[:, :, k] = (np.bincount(i0, weights=a * w0, minlength=n * NG)
                      + np.bincount(i0 + 1, weights=a * w1, minlength=n * NG)).reshape(n, NG)
    return V


def step_b(mlp, model, d, y, omega, steps, batch, lr, wd, rng):
    """Update the shared MLP with (b, w, A) fixed. Returns training loss before and after.
    Same updates as evaluating every edge, computed through the per-subject grid histograms V."""
    n, _ = d.shape
    cw = balanced_weights(y)
    lo_all, fr_all = grid_position(d)
    lin = d @ model.w + model.b
    A, s, K = model.A, model.s, model.K
    V = grid_histograms(lo_all, fr_all, A)
    before = weighted_logloss(model.margin(d), y, cw)
    for _ in range(steps):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        Phi, hid, cache = mlp.bases(omega)
        Vb = V[idx]
        m = lin[idx] + s * np.einsum("ngk,gk->n", Vb, Phi)
        p = 0.5 * (1.0 + np.tanh(0.5 * m))
        g = cw[idx] * (p - y[idx]) / cw[idx].sum()
        dPhi = s * np.einsum("n,ngk->gk", g, Vb)
        grads = mlp.backward(hid, normalize_backward(dPhi, Phi, omega, cache))
        mlp.adam([gr + wd * p_ for gr, p_ in zip(grads, mlp.params())], lr)
    Phi, _, _ = mlp.bases(omega)
    after = weighted_logloss(ShapeModel(model.w, A, model.b, Phi, s).margin(d), y, cw)
    mlp.reset_optimizer()
    return before, after


def fit_family(d, y, K, C, rounds, args, seed, log=None):
    """Returns the list of round snapshots [round0 (fixed bases), round1, ...] and omega."""
    solver = getattr(args, "solver", "dual")
    if K == 0:
        return fit_snapshots(d, y, None, [C], args.s, solver), None, None
    omega = grid_weights(d)
    mlp, r2 = pretrained_mlp(K, args.hidden, seed, omega)
    rng = np.random.default_rng(seed + 7)
    snaps = []
    for r in range(rounds + 1):
        Phi, _, _ = mlp.bases(omega)
        model = fit_snapshots(d, y, Phi, [C], args.s, solver)[0]
        snaps.append(model)
        if r < rounds:
            before, after = step_b(mlp, model, d, y, omega, args.b_steps, args.b_batch, args.b_lr, args.b_wd, rng)
            if log is not None:
                log.append({"K": K, "C": C, "round": r + 1, "train_loss_before_stepB": before,
                            "train_loss_after_stepB": after, "pretrain_r2_min": float(r2.min())})
    return snaps, omega, r2


# ----------------------------------------------------------------------------- data helpers
def edges(data, idx, std):
    return std.transform_edges(vectorize_upper_triangular_numpy(data.fc[idx])).astype(np.float64)


def reference_rows(z_fit, sites_fit, z_eval, sites_eval, mode):
    """Row-wise references. 'source': mean of fit rows. 'site': mean of the same site's fit rows;
    sites without fit rows use the mean of their own evaluation rows (label-free)."""
    if mode == "source":
        r = z_fit.mean(0, keepdims=True)
        return np.broadcast_to(r, z_fit.shape), np.broadcast_to(r, z_eval.shape)
    r_fit = np.empty_like(z_fit)
    means = {}
    for s in np.unique(sites_fit):
        mask = sites_fit == s
        means[s] = z_fit[mask].mean(0)
        r_fit[mask] = means[s]
    r_eval = np.empty_like(z_eval)
    for s in np.unique(sites_eval):
        mask = sites_eval == s
        r_eval[mask] = means[s] if s in means else z_eval[mask].mean(0)
    return r_fit, r_eval


def site_macro_auc(y, score, sites):
    vals = [roc_auc_score(y[sites == s], score[sites == s]) for s in np.unique(sites)
            if len(np.unique(y[sites == s])) == 2]
    return float(np.mean(vals)) if vals else float("nan")


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def prepare(data, fit_idx, eval_idx, args):
    std = EdgeStandardizer(args.num_nodes, clip=args.standardize_clip).fit(data.fc[fit_idx])
    z_fit, z_eval = edges(data, fit_idx, std), edges(data, eval_idx, std)
    s_fit, s_eval = data.sites[fit_idx].astype(str), data.sites[eval_idx].astype(str)
    r_fit, r_eval = reference_rows(z_fit, s_fit, z_eval, s_eval, args.reference)
    return z_fit - r_fit, z_eval - r_eval


# ----------------------------------------------------------------------------- selection
def inner_cv(data, train_idx, args, seed, cv_log, train_log):
    """Grouped source-site CV inside the source training subset. Returns per-candidate mean site-macro AUC."""
    sites = data.sites[train_idx].astype(str)
    y_all = data.labels
    n_groups = min(args.inner_folds, len(np.unique(sites)))
    splits = list(GroupKFold(n_splits=n_groups).split(train_idx, groups=sites))
    c_grid = parse_float_list(args.c_grid)
    Ks = [k for k in parse_int_list(args.K) if k > 0]
    scores = {}  # key -> list of per-split AUCs

    def add(key, val):
        scores.setdefault(key, []).append(val)

    cache = []
    for f, (itr, iva) in enumerate(splits):
        tr, va = train_idx[itr], train_idx[iva]
        d_tr, d_va = prepare(data, tr, va, args)
        y_tr, y_va, s_va = y_all[tr], y_all[va], data.sites[va].astype(str)
        cache.append((d_tr, d_va, y_tr, y_va, s_va))
        solver = getattr(args, "solver", "dual")
        for C, m in zip(c_grid, fit_snapshots(d_tr, y_tr, None, c_grid, args.s, solver)):
            add(("lr", 0, C, 0), site_macro_auc(y_va, m.margin(d_va), s_va))
        for K in Ks:
            omega = grid_weights(d_tr)
            mlp, _ = pretrained_mlp(K, args.hidden, seed, omega)
            Phi, _, _ = mlp.bases(omega)
            for C, m in zip(c_grid, fit_snapshots(d_tr, y_tr, Phi, c_grid, args.s, solver)):
                add(("fixed", K, C, 0), site_macro_auc(y_va, m.margin(d_va), s_va))
    mean = {k: float(np.mean(v)) for k, v in scores.items()}
    best_c = {}
    for K in Ks:
        cand = {k: v for k, v in mean.items() if k[0] == "fixed" and k[1] == K}
        best_c[K] = pick(cand)[2]
    for f, (d_tr, d_va, y_tr, y_va, s_va) in enumerate(cache):
        for K in Ks:
            start = len(train_log)
            snaps, _, _ = fit_family(d_tr, y_tr, K, best_c[K], args.rounds, args, seed, train_log)
            for entry in train_log[start:]:
                entry["stage"] = f"inner_split_{f}"
            for r, snap in enumerate(snaps[1:], start=1):
                add(("learned", K, best_c[K], r), site_macro_auc(y_va, snap.margin(d_va), s_va))
    mean = {k: float(np.mean(v)) for k, v in scores.items()}
    for k, v in mean.items():
        cv_log.append({"family": k[0], "K": k[1], "C": k[2], "round": k[3], "inner_cv_site_macro_auc": v,
                       "n_splits": len(scores[k])})
    return mean


def pick(cands):
    """Highest score; ties -> smaller K, fewer rounds, smaller C (stronger regularization)."""
    return max(cands, key=lambda k: (round(cands[k], 12), -k[1], -k[3], -k[2]))


# ----------------------------------------------------------------------------- outer fold
def fit_lr_valsel(d_tr, y_tr, d_va, y_va, args):
    """LR with C chosen on the source validation subset (lr_baseline protocol); ties -> smaller C."""
    c_grid = parse_float_list(args.c_grid)
    fits = fit_snapshots(d_tr, y_tr, None, c_grid, args.s, getattr(args, "solver", "dual"))
    scored = [(safe_auc(y_va, m.margin(d_va)), -C, m) for C, m in zip(c_grid, fits)]
    return max(scored, key=lambda t: (round(t[0], 12), t[1]))[2]


def deletion_check(model, d, rng, ks=(1, 30, 67, 334), reps=8):
    worst = 0.0
    base = model.margin(d)
    e = model.contributions(d)
    E = d.shape[1]
    for k in ks:
        for _ in range(reps):
            masked = d.copy()
            pred = np.empty(len(d))
            for i in range(len(d)):
                S = rng.choice(E, size=k, replace=False)
                masked[i, S] = 0.0
                pred[i] = e[i, S].sum()
            worst = max(worst, float(np.abs((base - model.margin(masked)) - pred).max()))
    return worst


def run_fold(data, target_site, seed, args, out, split):
    t0 = time.time()
    train_idx, val_idx, target_idx = split
    cv_log, train_log = [], []
    mean = inner_cv(data, train_idx, args, seed, cv_log, train_log)

    fam = {f: pick({k: v for k, v in mean.items() if k[0] == f}) for f in ("lr", "fixed", "learned")
           if any(k[0] == f for k in mean)}
    overall = fam["lr"]
    for f in ("fixed", "learned"):
        if f in fam and mean[fam[f]] >= mean[overall] + args.min_gain:
            overall = fam[f]

    eval_idx = np.concatenate([val_idx, target_idx])
    d_tr, d_ev = prepare(data, train_idx, eval_idx, args)
    d_va, d_te = d_ev[:len(val_idx)], d_ev[len(val_idx):]
    y_tr, y_va, y_te = data.labels[train_idx], data.labels[val_idx], data.labels[target_idx]

    models, omegas = {}, {}
    for f, key in fam.items():
        _, K, C, R = key
        start = len(train_log)
        snaps, omega, _ = fit_family(d_tr, y_tr, K, C, R, args, seed, train_log)
        for entry in train_log[start:]:
            entry["stage"] = f"final_{f}"
        models[f], omegas[f] = snaps[-1], omega
    # plain LR with the lr_baseline protocol (C chosen on the source validation subset), for continuity
    models["lr_valsel"] = fit_lr_valsel(d_tr, y_tr, d_va, y_va, args)

    row = {"dataset": args.dataset_name, "seed": seed, "held_out_site": target_site,
           "reference": args.reference, "n_train": len(train_idx), "n_val": len(val_idx),
           "n_test": len(target_idx), "n_test_label1": int(y_te.sum())}
    rng = np.random.default_rng(seed * 1000 + 17)
    for f, model in models.items():
        m_te = model.margin(d_te)
        row[f"{f}_test_auc"] = safe_auc(y_te, m_te)
        row[f"{f}_val_auc"] = safe_auc(y_va, model.margin(d_va))
        if f in fam:
            _, K, C, R = fam[f]
            row.update({f"{f}_K": K, f"{f}_C": C, f"{f}_rounds": R, f"{f}_inner_cv_auc": mean[fam[f]]})
        e = model.contributions(d_te)
        row[f"{f}_completeness_max"] = float(np.abs(e.sum(1) + model.b - m_te).max())
    row["overall_family"] = overall[0]
    row["overall_test_auc"] = row[f"{overall[0]}_test_auc"]
    chosen = models[overall[0]]
    row["overall_deletion_identity_max"] = deletion_check(chosen, d_te, rng)
    if "learned" in models:
        lm = models["learned"]
        row["learned_deletion_identity_max"] = deletion_check(lm, d_te, rng)
        row["learned_phi_at_zero_max"] = float(np.abs(lm.Phi[IDX0]).max())
        om = omegas["learned"]
        row["learned_phi_dot_t_max"] = float(np.abs((om * GRID) @ lm.Phi).max())
        frac, ushape = lm.edge_shape_indices(om)
        row["learned_frac_edges_mostly_nonlinear"] = float((frac > 0.5).mean())
        row["learned_median_nonlinear_fraction"] = float(np.median(frac))
    row["seconds"] = round(time.time() - t0, 1)

    save = {"train_idx": train_idx, "val_idx": val_idx, "test_idx": target_idx, "grid": GRID}
    for f, model in models.items():
        save[f"{f}_w"], save[f"{f}_b"] = model.w, np.array(model.b)
        save[f"{f}_test_margin"] = model.margin(d_te)
        if model.K:
            save[f"{f}_A"], save[f"{f}_phi_grid"] = model.A, model.Phi
            save[f"{f}_omega"] = omegas[f]
            frac, ushape = model.edge_shape_indices(omegas[f])
            save[f"{f}_nonlinear_fraction"], save[f"{f}_ushape_index"] = frac, ushape
        if args.save_contrib:
            save[f"{f}_test_contrib"] = model.contributions(d_te).astype(np.float32)
    np.savez_compressed(out / "fold.npz", **save)
    for r in cv_log:
        r.update({"seed": seed, "held_out_site": target_site})
    for r in train_log:
        r.update({"seed": seed, "held_out_site": target_site})
    return row, cv_log, train_log
