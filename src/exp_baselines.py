"""Phase 3: LOO evaluation of simple few-shot baselines over every cached feature block
and a few colour/shape fusions. Usage: python src/exp_baselines.py"""
import itertools

import numpy as np

from common import CLASSES, FEAT_DIR
from fewshot import fuse, load_index, loo_eval, METHODS, pred_distribution


def main():
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    test = np.where(idx["split"] == "test")[0]

    names = sorted(p.stem for p in FEAT_DIR.glob("*.npy") if p.stem != "geom")
    blocks = {n: np.load(FEAT_DIR / f"{n}.npy") for n in names}

    print(f"{'features':45s} {'method':7s} {'acc':>5s} {'mF1':>5s}  test-pred-dist")
    rows = []

    def run(label, X):
        for m in METHODS:
            r = loo_eval(X, y, lab, method=m)
            s = METHODS[m](X[lab], y, X[test])
            dist = pred_distribution(s.argmax(1)).to_numpy()
            rows.append((label, m, r["acc"], r["macro_f1"]))
            print(f"{label:45s} {m:7s} {r['acc']:.3f} {r['macro_f1']:.3f}  {dist}")

    for n in names:
        run(n, fuse({n: blocks[n]}, {n: 1}))
    deep = [n for n in names if n != "color"]
    if "color" in blocks:
        for d, w in itertools.product(deep, (0.3, 0.5)):
            run(f"{d}+color(w={w})", fuse({d: blocks[d], "color": blocks["color"]},
                                         {d: 1 - w, "color": w}))
    return rows


if __name__ == "__main__":
    main()
