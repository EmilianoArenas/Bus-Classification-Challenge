"""Export sub04 pseudo-labels (+confidence) for all images, for GPU fine-tuning on Kaggle.
Seeds keep their true label with conf=1. Output: kaggle/pseudo_sub04.csv"""
import numpy as np
import pandas as pd

from common import CLASSES, ROOT, SUB_DIR
from exp_pseudo import ENS_B
from fewshot import fuse, load_blocks, load_index
from pseudo import pseudo_label


def main():
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    X = fuse(load_blocks(ENS_B), {n: 1 for n in ENS_B})
    P = pseudo_label(X, lab, y, frac=0.6, Creg=0.3)
    pred, conf = P.argmax(1), P.max(1)
    pred[lab], conf[lab] = y, 1.0
    out = pd.DataFrame({"id": idx["id"], "split": idx["split"],
                        "label": np.array(CLASSES)[pred], "conf": conf.round(4)})
    test = out[out.split == "test"].set_index("id")
    sub04 = pd.read_csv(SUB_DIR / "sub04_ensB_pseudo_f06_C03.csv").set_index("id")
    assert (test.loc[sub04.index, "label"] == sub04["name_class"]).all(), "does not reproduce sub04"
    out.to_csv(ROOT / "kaggle" / "pseudo_sub04.csv", index=False)
    print(out.groupby("label")["conf"].describe().round(3))


if __name__ == "__main__":
    main()
