"""Transductive / semi-supervised few-shot methods operating on ALL images (train+test+extra).

Every function has signature f(X, sup_idx, sup_y, **kw) -> scores [N, C] so it can be plugged
into fewshot.loo_eval(transductive_fn=...). X rows are unit-norm (see fewshot.fuse).
"""
import numpy as np

from common import CLASSES

C = len(CLASSES)


def _onehot(sup_idx, sup_y, n):
    Y = np.zeros((n, C), np.float32)
    Y[sup_idx, sup_y] = 1.0
    return Y


def softmax(z, axis=1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


# ------------------------------------------------------------------ kNN graph (cached per X)
_GRAPH_CACHE = {}


def knn_graph(X, k=15, gamma=3.0, chunk=1024):
    """Symmetric normalised affinity S = D^-1/2 W D^-1/2 with W_ij = max(cos,0)^gamma on a kNN graph.
    Returned as (rows, cols, vals) sparse COO-ish arrays via scipy.sparse."""
    import scipy.sparse as sp
    key = (id(X), X.shape, k, gamma)
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key]
    n = len(X)
    rows, cols, vals = [], [], []
    for s in range(0, n, chunk):
        sim = X[s:s + chunk] @ X.T
        for r in range(sim.shape[0]):
            sim[r, s + r] = -np.inf  # no self loops
        nb = np.argpartition(-sim, k, axis=1)[:, :k]
        v = np.take_along_axis(sim, nb, axis=1)
        rows.append(np.repeat(np.arange(s, s + sim.shape[0]), k))
        cols.append(nb.ravel())
        vals.append(np.clip(v.ravel(), 0, None) ** gamma)
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    W = W + W.T  # symmetrise
    d = np.asarray(W.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    S = sp.diags(dinv) @ W @ sp.diags(dinv)
    _GRAPH_CACHE[key] = S
    return S


def label_spreading(X, sup_idx, sup_y, k=15, gamma=3.0, alpha=0.99, iters=50, colnorm=True):
    """Zhou et al. label spreading; column normalisation counters class imbalance of the seeds."""
    S = knn_graph(X, k, gamma)
    Y = _onehot(sup_idx, sup_y, len(X))
    F = Y.copy()
    for _ in range(iters):
        F = alpha * (S @ F) + (1 - alpha) * Y
    if colnorm:
        F = F / (F.sum(0, keepdims=True) + 1e-12)
    return F


# ------------------------------------------------------------------ prototype refinement
def sinkhorn(P, prior, iters=50):
    """Rescale soft assignments P [N,C] so column sums match prior*N (rows still sum to 1)."""
    P = P.copy()
    target = prior * len(P)
    for _ in range(iters):
        P *= (target / (P.sum(0) + 1e-12))[None]
        P /= P.sum(1, keepdims=True)
    return P


def soft_kmeans(X, sup_idx, sup_y, tau=20.0, iters=10, balance="em", w_sup=1.0, prior=None):
    """Transductive prototype rectification.
    balance: None -> plain soft k-means;
             'uniform' -> Sinkhorn to uniform class marginals;
             'em' -> Sinkhorn to the class prior re-estimated (EM) every iteration;
             'fixed' -> Sinkhorn to a given `prior`."""
    Xs, n = X[sup_idx], len(X)
    P = np.stack([Xs[sup_y == c].mean(0) for c in range(C)])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    pi = np.full(C, 1.0 / C) if prior is None else np.asarray(prior, float)
    for _ in range(iters):
        logits = tau * X @ P.T + np.log(pi)[None]
        Q = softmax(logits)
        if balance == "em":  # EM prior update from the unbalanced posteriors
            pi = np.clip(Q.mean(0), 0.02, None)
            pi /= pi.sum()
        if balance == "uniform":
            Q = sinkhorn(Q, np.full(C, 1.0 / C))
        elif balance in ("em", "fixed"):
            Q = sinkhorn(Q, pi)
        Q[sup_idx] = 0
        Q[sup_idx, sup_y] = w_sup * 1.0 if w_sup else 0
        P = Q.T @ X
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    return tau * X @ P.T + np.log(pi)[None]


def estimate_prior(scores, tau=1.0, iters=100):
    """Saerens-style EM estimate of class priors on unlabelled scores (log-likelihood-like)."""
    L = scores * tau
    pi = np.full(C, 1.0 / C)
    for _ in range(iters):
        Q = softmax(L + np.log(pi)[None])
        pi = Q.mean(0)
    return pi


# ------------------------------------------------------------------ cluster-then-label
_KM_CACHE = {}


def kmeans_labels(X, K, seed=42, n_init=4):
    """Spherical-ish k-means on unit vectors (sklearn KMeans), cached per (X, K)."""
    from sklearn.cluster import KMeans
    key = (id(X), X.shape, K, seed)
    if key not in _KM_CACHE:
        km = KMeans(n_clusters=K, n_init=n_init, random_state=seed).fit(X)
        cent = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        _KM_CACHE[key] = (km.labels_, cent)
    return _KM_CACHE[key]


def cluster_label(X, sup_idx, sup_y, K=50, assign="1nn", generic=None, reject_q=None, seed=42):
    """Cluster all images, label each cluster by its centroid's nearest seed class.
    assign: '1nn' (max sim over seeds of a class) or 'proto' (class-mean prototype).
    reject_q: if set, clusters whose best NON-generic score is below the reject_q-quantile of the
              seeds' own held-in scores are relabelled `generic` (open-set rejection).
    Returns one-hot-ish scores [N, C] (cluster score broadcast to members, + small point-level term)."""
    lab, cent = kmeans_labels(X, K, seed)
    Xs = X[sup_idx]
    S = cent @ Xs.T  # [K, n_seeds]
    if assign == "1nn":
        cs = np.stack([S[:, sup_y == c].max(1) for c in range(C)], 1)
    else:
        P = np.stack([Xs[sup_y == c].mean(0) for c in range(C)])
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        cs = cent @ P.T
    if reject_q is not None and generic is not None:
        spec = [c for c in range(C) if c != generic]
        # reference: how similar each seed's own cluster centroid is to its class
        ref = np.array([cs[lab[i], y] for i, y in zip(sup_idx, sup_y) if y != generic])
        thr = np.quantile(ref, reject_q)
        weak = cs[:, spec].max(1) < thr
        cs = cs.copy()
        cs[weak, generic] = cs[weak].max(1) + 1.0
    point = X @ Xs.T
    ps = np.stack([point[:, sup_y == c].max(1) for c in range(C)], 1)
    return cs[lab] + 0.01 * ps  # point-level term only breaks ties
