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

    # Also build Google Colab notebook: kaggle/finetune_r2_colab.ipynb
    colab_setup_code = [
        "# Celda 1: Verificar GPU y descargar el dataset de Kaggle en Google Colab\n",
        "import os, shutil, zipfile\n",
        "from pathlib import Path\n",
        "import torch\n",
        "\n",
        "assert torch.cuda.is_available(), 'Activa la GPU en Colab: Entorno de ejecucion -> Cambiar tipo de entorno de ejecucion -> T4 GPU'\n",
        "print('GPU detectada:', torch.cuda.get_device_name(0))\n",
        "\n",
        "DATA_DIR = Path('/content/data')\n",
        "OUT_DIR = Path('/content/output')\n",
        "DATA_DIR.mkdir(parents=True, exist_ok=True)\n",
        "OUT_DIR.mkdir(parents=True, exist_ok=True)\n",
        "os.environ['DATA_DIR'] = str(DATA_DIR)\n",
        "os.environ['OUT_DIR'] = str(OUT_DIR)\n",
        "\n",
        "if not (DATA_DIR / 'train.csv').exists():\n",
        "    kaggle_json = Path('/root/.kaggle/kaggle.json')\n",
        "    if not kaggle_json.exists():\n",
        "        print('Sube tu archivo kaggle.json (Kaggle -> Settings -> API -> Create New Token):')\n",
        "        from google.colab import files\n",
        "        uploaded = files.upload()\n",
        "        assert 'kaggle.json' in uploaded, 'Debes subir el archivo llamado kaggle.json'\n",
        "        kaggle_json.parent.mkdir(parents=True, exist_ok=True)\n",
        "        shutil.move('kaggle.json', str(kaggle_json))\n",
        "        os.chmod(kaggle_json, 0o600)\n",
        "    !pip install -q kaggle timm>=1.0\n",
        "    !kaggle competitions download -c few-shot-learning-for-bus-classification-challenge -p /content\n",
        "    zip_path = Path('/content/few-shot-learning-for-bus-classification-challenge.zip')\n",
        "    print('Descomprimiendo dataset...')\n",
        "    with zipfile.ZipFile(zip_path, 'r') as z:\n",
        "        z.extractall(DATA_DIR)\n",
        "    for root, dirs, files_list in os.walk(DATA_DIR):\n",
        "        if {'train.csv', 'test.csv', 'extra.csv'} <= set(files_list):\n",
        "            os.environ['DATA_DIR'] = root\n",
        "            print('Dataset listo en:', root)\n",
        "            break\n",
        "else:\n",
        "    for root, dirs, files_list in os.walk(DATA_DIR):\n",
        "        if {'train.csv', 'test.csv', 'extra.csv'} <= set(files_list):\n",
        "            os.environ['DATA_DIR'] = root\n",
        "            print('Dataset ya existente en:', root)\n",
        "            break"
    ]

    colab_train_code = nb_code.replace(
        'def find_data():\n    if LOCAL_SMOKE:\n        return Path(os.environ["DATA_DIR"])',
        'def find_data():\n    if "DATA_DIR" in os.environ and Path(os.environ["DATA_DIR"]).exists():\n        for root, dirs, files in os.walk(os.environ["DATA_DIR"], followlinks=True):\n            if {"train.csv", "test.csv", "extra.csv"} <= set(files):\n                return Path(root)'
    )
    colab_train_lines = [line + "\n" for line in colab_train_code.splitlines()]
    if colab_train_lines:
        colab_train_lines[-1] = colab_train_lines[-1].rstrip("\n")

    colab_dl_code = [
        "# Celda 3: Descargar resultados automaticamente a tu PC\n",
        "from google.colab import files\n",
        "from pathlib import Path\n",
        "\n",
        "OUT_DIR = Path('/content/output')\n",
        "for fname in ['sub06_ft_r2_ensemble.csv', 'sub07_ft_r1_r2_blend.csv', 'finetune_r2_outputs.zip']:\n",
        "    fpath = OUT_DIR / fname\n",
        "    if fpath.exists():\n",
        "        print('Descargando:', fpath)\n",
        "        files.download(str(fpath))"
    ]

    nb_colab = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Google Colab — Round-2 Fine-tuning DINOv2 (Register Tokens) on sub05 pseudo-labels\n",
                    "1. En Google Colab ve a **Entorno de ejecución $\\to$ Cambiar tipo de entorno de ejecución $\\to$ T4 GPU**.\n",
                    "2. Ejecuta la **Celda 1** (te pedirá subir tu `kaggle.json` para descargar las imágenes de la competencia en ~20 segundos).\n",
                    "3. Ejecuta la **Celda 2** (entrena `dinov2_l_reg4`, `dinov2_l` y `dinov2_b_reg4` en 2 folds con las pseudo-etiquetas embebidas).\n",
                    "4. Ejecuta la **Celda 3** para descargar `finetune_r2_outputs.zip`, `sub06_ft_r2_ensemble.csv` y `sub07_ft_r1_r2_blend.csv`.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": colab_setup_code,
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": colab_train_lines,
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": colab_dl_code,
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    colab_path = ROOT / "kaggle" / "finetune_r2_colab.ipynb"
    colab_path.write_text(json.dumps(nb_colab, indent=1), encoding="utf-8")
    print(f"Wrote {colab_path} ({colab_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
