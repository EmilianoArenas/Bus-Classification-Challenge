"""Phase 4: transductive LOO evaluation. Usage: python src/exp_transductive.py color [dinov2_b_wide_cls ...]
Feature names are .npy stems in features/; multiple names are fused with equal weight
unless given as name:weight."""
import sys
from functools import partial

import numpy as np

from common import CLASSES
from fewshot import fuse, load_blocks, load_index, loo_eval, pred_distribution, proto_scores
from transductive import label_spreading, soft_kmeans


def parse(args):
    names, weights = [], {}
    for a in args:
        n, _, w = a.partition(":")
        names.append(n)
        weights[n] = float(w) if w else 1.0
    return names, weights


def main(args):
    names, weights = parse(args)
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    test = np.where(idx["split"] == "test")[0]
    X = fuse(load_blocks(names), weights)

    def proto(X, s, sy):
        return proto_scores(X[s], sy, X)

    methods = {"proto": proto}
    for tau in (10, 30):
        for bal in (None, "uniform", "em"):
            methods[f"skm_t{tau}_{bal}"] = partial(soft_kmeans, tau=tau, balance=bal)
    for k in (10, 30):
        methods[f"lspread_k{k}"] = partial(label_spreading, k=k)

    print("features:", weights)
    print(f"{'method':22s} {'acc':>5s} {'mF1':>5s}  test-pred-dist {CLASSES}")
    for name, fn in methods.items():
        r = loo_eval(X, y, lab, transductive_fn=fn)
        full = fn(X, lab, y)
        dist = pred_distribution(full[test].argmax(1)).to_numpy()
        print(f"{name:22s} {r['acc']:.3f} {r['macro_f1']:.3f}  {dist}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["color"])
