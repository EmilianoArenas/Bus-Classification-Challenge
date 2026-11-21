"""LOO + test diagnostics for self-training variants on ENS-B.
Usage: python src/exp_pseudo.py"""
from functools import partial

import numpy as np
import pandas as pd

from common import CLASSES, SUB_DIR
from fewshot import fuse, load_blocks, load_index, loo_eval, pred_distribution
from pseudo import pseudo_label
from transductive import label_spreading

ENS_B = ["dinov2_b_wide_cls", "dinov2_l_wide_cls", "dinov2_l_letterbox_cls", "dinov2_g_wide_cls",
         "dinov2_b_reg_wide_patch", "color"]


def main():
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    test = np.where(idx["split"] == "test")[0]
    X = fuse(load_blocks(ENS_B), {n: 1 for n in ENS_B})

    base = label_spreading(X, lab, y, k=30)[test].argmax(1)  # == sub02
    sub02 = pd.read_csv(SUB_DIR / "sub02_ensB_lspread30.csv")
    assert (np.array(CLASSES)[base] == sub02.set_index("id").loc[idx.loc[test, "id"], "name_class"].to_numpy()).all()

    variants = {}
    for frac in (0.3, 0.6, 0.9):
        for Cr in (0.3, 3.0):
            variants[f"pl_f{frac}_C{Cr}"] = partial(pseudo_label, frac=frac, Creg=Cr)
    variants["pl_f0.6_C3.0_blend0.5"] = partial(pseudo_label, frac=0.6, Creg=3.0, blend=0.5)
    variants["pl_f0.6_C3.0_r2"] = partial(pseudo_label, frac=0.6, Creg=3.0, rounds=2)

    print(f"{'method':24s} {'acc':>5s} {'mF1':>5s} {'agree02':>7s}  test-pred-dist {CLASSES}")
    for name, fn in variants.items():
        r = loo_eval(X, y, lab, transductive_fn=fn)
        p = fn(X, lab, y)[test].argmax(1)
        dist = pred_distribution(p).to_numpy()
        print(f"{name:24s} {r['acc']:.3f} {r['macro_f1']:.3f} {(p == base).mean():7.3f}  {dist}", flush=True)


if __name__ == "__main__":
    main()
