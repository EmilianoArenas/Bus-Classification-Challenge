"""Write a validated submission from a transductive method.
Usage: python src/make_submission.py <out_name> <method> feat[:w] [feat[:w] ...]
  method: proto | lspread_k<k> | skm_t<tau>_<None|uniform|em>
Writes submissions/<out_name>.csv and prints the predicted class distribution."""
import sys
from functools import partial

import numpy as np
import pandas as pd

from common import CLASSES, ROOT, SUB_DIR, seed_everything
from exp_transductive import parse
from fewshot import fuse, load_blocks, load_index, proto_scores
from transductive import label_spreading, soft_kmeans
from validate_submission import validate


def get_method(name):
    if name == "proto":
        return lambda X, s, sy: proto_scores(X[s], sy, X)
    if name.startswith("lspread_k"):
        return partial(label_spreading, k=int(name[len("lspread_k"):]))
    if name.startswith("pl_f"):  # e.g. pl_f0.6_C0.3 -> label spreading + self-training
        from pseudo import pseudo_label
        frac, creg = name[len("pl_f"):].split("_C")
        return partial(pseudo_label, frac=float(frac), Creg=float(creg))
    if name.startswith("skm_t"):
        tau, bal = name[len("skm_t"):].split("_", 1)
        return partial(soft_kmeans, tau=float(tau), balance=None if bal == "None" else bal)
    raise ValueError(name)


def main(out_name, method, feats):
    seed_everything()
    names, weights = parse(feats)
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    X = fuse(load_blocks(names), weights)
    scores = get_method(method)(X, lab, y)
    test_rows = idx["split"] == "test"
    pred = pd.DataFrame({"id": idx.loc[test_rows, "id"].to_numpy(),
                         "name_class": np.array(CLASSES)[scores[test_rows.to_numpy()].argmax(1)]})
    order = pd.read_csv(ROOT / "test.csv")["id"]
    pred = pred.set_index("id").loc[order].reset_index()
    SUB_DIR.mkdir(exist_ok=True)
    out = SUB_DIR / f"{out_name}.csv"
    pred.to_csv(out, index=False)
    np.save(SUB_DIR / f"{out_name}_scores.npy", scores[test_rows.to_numpy()])
    dist = validate(out)
    print(f"wrote {out}  ({method}, {weights})")
    print(pd.DataFrame({"n": dist, "frac": (dist / dist.sum()).round(3)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
