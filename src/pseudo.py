"""Self-training: label spreading -> confident pseudo-labels -> linear classifier.

pseudo_label(X, sup_idx, sup_y, ...) has the transductive signature used by fewshot.loo_eval,
so the whole pipeline (spreading + selection + training) is re-run inside every LOO fold.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from common import SEED
from transductive import C, label_spreading

_PCA_CACHE = {}


def pca_reduce(X, dim=256):
    """Unsupervised PCA over all images (allowed: no labels involved). Cached per X."""
    key = (id(X), X.shape, dim)
    if key not in _PCA_CACHE:
        Z = PCA(n_components=dim, random_state=SEED).fit_transform(X)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        _PCA_CACHE[key] = Z.astype(np.float32)
    return _PCA_CACHE[key]


def select_confident(F, sup_idx, frac):
    """Per predicted class, keep the top `frac` most confident unlabelled points.
    Confidence = row-normalised spreading score of the argmax class."""
    P = F / (F.sum(1, keepdims=True) + 1e-12)
    pred, conf = P.argmax(1), P.max(1)
    unl = np.ones(len(F), bool)
    unl[sup_idx] = False
    keep = []
    for c in range(C):
        cand = np.where(unl & (pred == c))[0]
        if len(cand) == 0:
            continue
        n = max(1, int(round(frac * len(cand))))
        keep.append(cand[np.argsort(-conf[cand])[:n]])
    keep = np.concatenate(keep)
    return keep, pred[keep], P


def pseudo_label(X, sup_idx, sup_y, k=30, frac=0.5, Creg=1.0, w_seed=5.0, blend=0.0,
                 dim=256, rounds=1):
    """blend: final score = (1-blend)*logreg proba + blend*row-normalised spreading score."""
    Z = pca_reduce(X, dim) if dim else X
    F = label_spreading(X, sup_idx, sup_y, k=k)
    for _ in range(rounds):
        idx, yp, Pbase = select_confident(F, sup_idx, frac)
        Xtr = np.concatenate([Z[sup_idx], Z[idx]])
        ytr = np.concatenate([sup_y, yp])
        w = np.concatenate([np.full(len(sup_idx), w_seed), np.ones(len(idx))])
        clf = LogisticRegression(C=Creg, max_iter=1000, random_state=SEED)
        clf.fit(Xtr, ytr, sample_weight=w)
        proba = np.zeros((len(Z), C))
        proba[:, clf.classes_] = clf.predict_proba(Z)
        F = (1 - blend) * proba + blend * Pbase
    return F
