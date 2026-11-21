"""Export Round-2 teacher pseudo-labels (+confidence and class probs) from sub05 + sub04.

Teacher probability:
  P_teacher = 0.50 * ft_dinov2_l + 0.35 * ft_dinov2_b + 0.15 * sub04_ENS_B
Why:
  - Preserves 99.7% of sub05 (0.984 LB) where ViT-L and ViT-B agree.
  - On the ~1% of images where ViT-L and ViT-B disagree, ViT-L + ENS-B (ViT-Giant + Color + Graph)
    breaks the tie instead of letting ViT-B overrule both ViT-L and ENS-B.
  - Seeds keep their true label with conf=1.0 and one-hot probabilities.

Output: kaggle/pseudo_sub05.csv
"""
import numpy as np
import pandas as pd

from common import CLASSES, FEAT_DIR, ROOT
from exp_pseudo import ENS_B
from fewshot import fuse, load_blocks, load_index
from pseudo import pseudo_label


def main():
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    test = np.where(idx["split"] == "test")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    X = fuse(load_blocks(ENS_B), {n: 1 for n in ENS_B})
    p04 = pseudo_label(X, lab, y, frac=0.6, Creg=0.3)

    pl = np.load(FEAT_DIR / "ft_dinov2_l_probs.npy")
    pb = np.load(FEAT_DIR / "ft_dinov2_b_probs.npy")
    p05 = 0.50 * pl + 0.50 * pb

    p_teacher = 0.50 * pl + 0.35 * pb + 0.15 * p04
    p_teacher = p_teacher / p_teacher.sum(1, keepdims=True)
    p_teacher[lab] = 0.0
    p_teacher[lab, y] = 1.0

    pred = p_teacher.argmax(1)
    conf = p_teacher.max(1)
    pred[lab], conf[lab] = y, 1.0

    out = pd.DataFrame({
        "id": idx["id"],
        "split": idx["split"],
        "label": np.array(CLASSES)[pred],
        "conf": conf.round(4),
    })
    for c_i, c_name in enumerate(CLASSES):
        out[f"p_{c_name}"] = p_teacher[:, c_i].round(4)

    out_path = ROOT / "kaggle" / "pseudo_sub05.csv"
    out.to_csv(out_path, index=False)

    diff_test = (pred[test] != p05[test].argmax(1)).sum()
    print(f"Wrote {out_path} ({len(out)} rows)")
    print(f"Teacher vs sub05 on test: {diff_test} tie-break diffs ({1 - diff_test / len(test):.4f} agreement)")
    print("Test distribution:", pd.Series(np.array(CLASSES)[pred[test]]).value_counts().reindex(CLASSES).to_dict())
    print(out.groupby("label")["conf"].describe().round(3))

    # Build kaggle/finetune_r2.ipynb with PSEUDO_B64 embedded
    import base64, gzip, io, json
    raw_csv = out_path.read_bytes()
    b64 = base64.b64encode(gzip.compress(raw_csv, compresslevel=9)).decode("ascii")
    src_code = (ROOT / "kaggle" / "finetune_r2.py").read_text(encoding="utf-8")
    target = "PSEUDO_B64 = None  # filled in by the notebook builder (gzip+base64 of pseudo_sub05.csv)"
    assert target in src_code, "Target line not found in finetune_r2.py"
    nb_code = src_code.replace(target, f'PSEUDO_B64 = "{b64}"')

    df_check = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(b64))))
    assert len(df_check) == 7972 and "p_not_bus" in df_check.columns

    lines = [line + "\n" for line in nb_code.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Round-2 Fine-tuning DINOv2 (with Register Tokens) on sub05 teacher pseudo-labels\n",
                    "Settings: **Accelerator = GPU**, **Internet = On**, competition data attached.\n",
                    "Trains 2-fold cross-fitted `dinov2_l_reg4`, `dinov2_l`, and `dinov2_b_reg4` on `KEEP_FRAC=0.85` confidence-weighted pseudo-labels.\n",
                    "Outputs in `/kaggle/working`: `sub06_ft_r2_ensemble.csv`, `sub07_ft_r1_r2_blend.csv`, and `finetune_r2_outputs.zip`.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": lines,
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = ROOT / "kaggle" / "finetune_r2.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {nb_path} ({nb_path.stat().st_size} bytes, b64 len={len(b64)})")


if __name__ == "__main__":
    main()
