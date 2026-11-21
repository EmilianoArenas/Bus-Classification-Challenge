"""Cluster-then-label LOO experiments. Usage: python src/exp_cluster.py feat[:w] ..."""
import sys
from functools import partial

import numpy as np

from common import CLASSES
from exp_transductive import parse
from fewshot import fuse, load_blocks, load_index, loo_eval, pred_distribution
from transductive import cluster_label

GEN = CLASSES.index("bus_generic")


def main(args):
    names, weights = parse(args)
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    test = np.where(idx["split"] == "test")[0]
    X = fuse(load_blocks(names), weights)
    print("features:", weights)
    print(f"{'method':32s} {'acc':>5s} {'mF1':>5s}  test-pred-dist {CLASSES}")
    for K in (20, 40, 80, 150):
        for assign in ("1nn", "proto"):
            for rq in (None, 0.0, 0.25):
                fn = partial(cluster_label, K=K, assign=assign, generic=GEN, reject_q=rq)
                r = loo_eval(X, y, lab, transductive_fn=fn)
                dist = pred_distribution(fn(X, lab, y)[test].argmax(1)).to_numpy()
                name = f"clu_K{K}_{assign}_rej{rq}"
                print(f"{name:32s} {r['acc']:.3f} {r['macro_f1']:.3f}  {dist}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
