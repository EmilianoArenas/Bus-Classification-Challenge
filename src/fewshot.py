"""Few-shot utilities: feature loading/fusion, classifiers and leave-one-out evaluation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common import CLASSES, FEAT_DIR, SEED


def load_index() -> pd.DataFrame:
    return pd.read_csv(FEAT_DIR / "index.csv")


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def prep_block(x, center=True):
    """L2-normalise, centre on the mean of ALL images (unlabelled, transductive), re-normalise."""
    x = l2n(x.astype(np.float32))
    if center:
        x = l2n(x - x.mean(0, keepdims=True))
    return x


def fuse(blocks: dict, weights: dict, center=True):
    """blocks: name -> array [N,D]. Each block is unit-norm, scaled by sqrt(w) so that the
    cosine of the concatenation = weighted average of per-block cosines."""
    ws = np.array([weights[k] for k in blocks], dtype=np.float32)
    ws = ws / ws.sum()
    parts = [np.sqrt(w) * prep_block(blocks[k], center) for k, w in zip(blocks, ws)]
    return np.concatenate(parts, axis=1)


def load_blocks(names):
    return {n: np.load(FEAT_DIR / f"{n}.npy") for n in names}


# ---------------------------------------------------------------- classifiers
def proto_scores(Xs, ys, Xq):
    P = np.stack([Xs[ys == c].mean(0) for c in range(len(CLASSES))])
    return l2n(Xq) @ l2n(P).T


def nn1_scores(Xs, ys, Xq):
    S = l2n(Xq) @ l2n(Xs).T
    return np.stack([S[:, ys == c].max(1) for c in range(len(CLASSES))], axis=1)


def logreg_scores(Xs, ys, Xq, C=1.0):
    clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
    clf.fit(Xs, ys)
    return clf.predict_log_proba(Xq)


METHODS = {"proto": proto_scores, "1nn": nn1_scores, "logreg": logreg_scores}


def loo_eval(X, y, labeled_idx, method="proto", transductive_fn=None):
    """Leave-one-out over the labelled examples.
    X: features for ALL images, y: int labels for labelled rows (aligned with labeled_idx).
    transductive_fn(X, sup_idx, sup_y) -> scores for all rows (if given, used instead of method),
    so a transductive pipeline is re-run each fold with the held-out example unlabelled."""
    preds = []
    for k in range(len(labeled_idx)):
        keep = np.arange(len(labeled_idx)) != k
        sup_idx, sup_y = labeled_idx[keep], y[keep]
        q = labeled_idx[k]
        if transductive_fn is not None:
            s = transductive_fn(X, sup_idx, sup_y)[q]
        else:
            s = METHODS[method](X[sup_idx], sup_y, X[q:q + 1])[0]
        preds.append(int(np.argmax(s)))
    preds = np.array(preds)
    return {
        "acc": float((preds == y).mean()),
        "macro_f1": float(f1_score(y, preds, average="macro", labels=range(len(CLASSES)))),
        "preds": preds,
    }


def pred_distribution(pred_int):
    c = pd.Series(np.asarray(pred_int)).map(dict(enumerate(CLASSES))).value_counts()
    return c.reindex(CLASSES, fill_value=0)
