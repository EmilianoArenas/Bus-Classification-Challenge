"""Export Round-3 teacher pseudo-labels (+confidence and class probs) from sub10 (0.988 LB).

Teacher probability (for all 7,972 images: train + test + extra):
  P_sub10 = 0.30 * r2_L + 0.20 * r2_B_reg + 0.20 * r2_L_reg + 0.20 * r1_L + 0.10 * r1_B
Seeds keep their true label with conf=1.0 and one-hot probabilities.

Also builds:
  - kaggle/pseudo_sub10.csv
  - kaggle/finetune_r3.ipynb
  - kaggle/finetune_r3_colab.ipynb
"""
import base64
import gzip
import io
import json
import numpy as np
import pandas as pd

from common import CLASSES, FEAT_DIR, ROOT, SUB_DIR
from fewshot import load_index


def main():
    idx = load_index()
    lab = np.where(idx["split"] == "train")[0]
    test = np.where(idx["split"] == "test")[0]
    y = idx.loc[lab, "name_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    r1_l = np.load(FEAT_DIR / "ft_dinov2_l_probs.npy")
    r1_b = np.load(FEAT_DIR / "ft_dinov2_b_probs.npy")
    r2_lreg = np.load(FEAT_DIR / "ft_r2_dinov2_l_reg_probs.npy")
    r2_l = np.load(FEAT_DIR / "ft_r2_dinov2_l_probs.npy")
    r2_breg = np.load(FEAT_DIR / "ft_r2_dinov2_b_reg_probs.npy")

    p_teacher = 0.30 * r2_l + 0.20 * r2_breg + 0.20 * r2_lreg + 0.20 * r1_l + 0.10 * r1_b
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

    # Verify exact reproduction of sub10_5model_ft_consensus.csv on test
    sub10 = pd.read_csv(SUB_DIR / "sub10_5model_ft_consensus.csv").set_index("id")
    test_out = out[out.split == "test"].set_index("id")
    assert (test_out.loc[sub10.index, "label"] == sub10["name_class"]).all(), "Does not match sub10!"

    out_path = ROOT / "kaggle" / "pseudo_sub10.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} rows, matches sub10 100%)")
    print("Test distribution:", pd.Series(np.array(CLASSES)[pred[test]]).value_counts().reindex(CLASSES).to_dict())
    print(out.groupby("label")["conf"].describe().round(3))

    # Build kaggle/finetune_r3.ipynb and kaggle/finetune_r3_colab.ipynb
    raw_csv = out_path.read_bytes()
    b64 = base64.b64encode(gzip.compress(raw_csv, compresslevel=9)).decode("ascii")
    src_code = (ROOT / "kaggle" / "finetune_r3.py").read_text(encoding="utf-8")
    target = "PSEUDO_B64 = None  # filled in by the notebook builder (gzip+base64 of pseudo_sub10.csv)"
    assert target in src_code, "Target line not found in finetune_r3.py"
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
                    "# Round-3 Fine-tuning DINOv2 (4-Fold Cross-Fitting @ 518x224) on sub10 (0.988 LB) teacher\n",
                    "Settings: **Accelerator = GPU**, **Internet = On**, competition data attached.\n",
                    "Trains 4-fold cross-fitted `dinov2_l_518`, `dinov2_b_reg_518`, and `dinov2_l_reg_518` at native 518x224 resolution on `KEEP_FRAC=0.92` pseudo-labels.\n",
                    "Outputs in `/kaggle/working`: `sub11_ft_r3_518_ensemble.csv`, `sub12_ft_8model_grand_ensemble.csv`, and `finetune_r3_outputs.zip`.\n",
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
    nb_path = ROOT / "kaggle" / "finetune_r3.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {nb_path} ({nb_path.stat().st_size} bytes)")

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
        "            break",
    ]

    colab_dl_code = [
        "# Celda 3: Descargar resultados automaticamente a tu PC\n",
        "from google.colab import files\n",
        "from pathlib import Path\n",
        "\n",
        "OUT_DIR = Path('/content/output')\n",
        "for fname in ['sub11_ft_r3_518_ensemble.csv', 'sub12_ft_8model_grand_ensemble.csv', 'finetune_r3_outputs.zip']:\n",
        "    fpath = OUT_DIR / fname\n",
        "    if fpath.exists():\n",
        "        print('Descargando:', fpath)\n",
        "        files.download(str(fpath))",
    ]

    nb_colab = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Google Colab — Round-3 Fine-tuning DINOv2 (4-Fold @ 518x224) on sub10 (0.988 LB) teacher\n",
                    "1. En Google Colab verifica que tengas **T4 GPU** activa.\n",
                    "2. Ejecuta la **Celda 1** (descarga las imágenes con tu `kaggle.json` si es una sesión nueva).\n",
                    "3. Ejecuta la **Celda 2** (entrena en **4-Fold Cross-Fitting** a resolución nativa **518x224** con el 92% más confiable de `sub10`).\n",
                    "4. Ejecuta la **Celda 3** para descargar `finetune_r3_outputs.zip`, `sub11_ft_r3_518_ensemble.csv` y `sub12_ft_8model_grand_ensemble.csv`.\n",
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
                "source": lines,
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
    colab_path = ROOT / "kaggle" / "finetune_r3_colab.ipynb"
    colab_path.write_text(json.dumps(nb_colab, indent=1), encoding="utf-8")
    print(f"Wrote {colab_path} ({colab_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
