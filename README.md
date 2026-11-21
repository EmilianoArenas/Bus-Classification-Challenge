# Bus-Classification-Challenge

Kaggle: [Few-shot learning for bus classification challenge](https://www.kaggle.com/competitions/few-shot-learning-for-bus-classification-challenge)
— 5 classes, only 15 labelled images (3 per class), 3,986 test + 3,971 unlabelled extra images. Metric: macro-F1.

**Best so far:** `submissions/sub05_ft_ensemble.csv` → public LB **0.984** (2-fold cross-fitted DINOv2-L + DINOv2-B fine-tuned on `sub04` pseudo-labels; organizer baseline ≈ 0.51).
Full experiment log: [notes/RESULTS.md](notes/RESULTS.md).

## Method (current)
1. Features for all 7,972 images (train + test + extra):
   - DINOv2 ViT-B/L/g embeddings (timm, hflip TTA), extracted on a Kaggle GPU with `kaggle/extract_features.ipynb`.
   - Hand-made colour histograms (HSV / Lab, 4 regions, black privacy boxes excluded): `src/feat_color.py`.
2. Each feature block is L2-normalised, centred on the mean of all images, and concatenated.
3. Transductive label spreading on a k=30 nearest-neighbour graph of all images, seeded with the 15 labels.
4. Self-training: the 60% most confident spreading predictions of each class become pseudo-labels; a logistic
   regression (C=0.3, PCA-256 features, seeds weighted x5) is trained on seeds + pseudo-labels and re-predicts all.

## Setup
```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
```
Download the competition data into the project root (`train/`, `test/`, `extra/` + CSVs):
```bash
kaggle competitions download -c few-shot-learning-for-bus-classification-challenge
```
`features/` is included in the shared zip, so the GPU step is not needed to reproduce results.
To regenerate it: run `kaggle/extract_features.ipynb` on Kaggle (GPU + Internet on, competition data attached),
unzip `features.zip` into `features/`, then run `python src/feat_color.py` locally.

## Reproduce the best submission
```bash
cd src
python make_submission.py sub04_ensB_pseudo_f06_C03 pl_f0.6_C0.3 dinov2_b_wide_cls dinov2_l_wide_cls dinov2_l_letterbox_cls dinov2_g_wide_cls dinov2_b_reg_wide_patch color
python validate_submission.py ../submissions/sub04_ensB_pseudo_f06_C03.csv
```

## Layout
| Path | Contents |
|---|---|
| `src/common.py` | paths, class list, seeds, image index |
| `src/feat_color.py`, `src/feat_deep.py` | feature extraction (colour; deep models on CPU) |
| `kaggle/extract_features.*` | GPU feature extraction for Kaggle Notebooks |
| `src/fewshot.py`, `src/transductive.py` | fusion, prototypes, label spreading, soft k-means, cluster-then-label |
| `src/exp_*.py` | leave-one-out experiments |
| `src/make_submission.py`, `src/validate_submission.py` | build and check submission CSVs |
| `submissions/` | submitted / candidate CSVs |
| `notes/RESULTS.md` | experiment and submission log |

## Competition rules to keep in mind
Only the 15 labels in `train.csv` may be used. Never label or visually judge test/extra images, and never use
file names or metadata as features. Unlabelled test/extra may be used freely (transductive / semi-supervised).
