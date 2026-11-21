# Kaggle GPU feature extraction for "few-shot-learning-for-bus-classification-challenge".
# Run in a Kaggle Notebook with: Accelerator = GPU (T4 or P100), Internet = ON,
# competition data attached (Add Input -> Competitions -> this competition).
# Output: /kaggle/working/features.zip  (download it and unzip into the local features/ dir).
#
# Row order of every array = train.csv rows, then test.csv rows, then extra.csv rows
# (same as src/common.all_images()). index.csv is saved alongside for verification.
import subprocess, sys, time, zipfile
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "timm>=1.0"], check=True)

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True

import os


def find_data():
    """Locate the competition folder (follows symlinks; Kaggle mounts inputs as links)."""
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if {"train.csv", "test.csv", "extra.csv"} <= set(files):
            return Path(root)
    print("Contents of /kaggle/input:")
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        depth = root.count(os.sep) - 2
        if depth <= 3:
            print("  " * depth + root, files[:5])
    raise SystemExit(
        "Competition data not found. In the right panel: Input -> + Add Input -> Competitions -> "
        "'Few-shot learning for bus classification challenge' -> Add. Then re-run.")


DATA = find_data()
OUT = Path("/kaggle/working/features"); OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("DATA", DATA, "device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")

parts = []
for name in ("train", "test", "extra"):
    d = pd.read_csv(DATA / f"{name}.csv")
    d["split"] = name
    d["path"] = [str(DATA / name / i) for i in d["id"]]
    if "name_class" not in d:
        d["name_class"] = np.nan
    parts.append(d)
DF = pd.concat(parts, ignore_index=True)
DF[["id", "split", "name_class"]].to_csv(OUT / "index.csv", index=False)
print(DF.split.value_counts().to_dict())

WIDE = (448, 196)
FILL = (124, 116, 104)


def resize_img(img, size, mode):
    if mode == "squash":
        return img.resize((size, size), Image.BICUBIC)
    W, H = WIDE if mode == "wide" else (size, size)
    w, h = img.size
    s = min(W / w, H / h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new("RGB", (W, H), FILL)
    c.paste(img, ((W - img.size[0]) // 2, (H - img.size[1]) // 2))
    return c


class DS(Dataset):
    def __init__(self, paths, size, mode, mean, std):
        self.p, self.size, self.mode = list(paths), size, mode
        self.mean = torch.tensor(mean).view(3, 1, 1); self.std = torch.tensor(std).view(3, 1, 1)
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        img = resize_img(Image.open(self.p[i]).convert("RGB"), self.size, self.mode)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (x - self.mean) / self.std


def build(lib, ident, tag, size):
    if lib == "timm":
        import timm
        m = timm.create_model(ident, pretrained=True, num_classes=0, img_size=size, dynamic_img_size=True)
        mean, std = m.pretrained_cfg["mean"], m.pretrained_cfg["std"]
        npre = getattr(m, "num_prefix_tokens", 1)
        def fwd(x):
            t = m.forward_features(x)
            return t[:, 0], t[:, npre:].mean(1)
    else:
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms(ident, pretrained=tag)
        norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
        mean, std = norm.mean, norm.std
        def fwd(x):
            return m.encode_image(x), None
    return m.eval().to(DEV), fwd, mean, std


@torch.inference_mode()
def extract(tag, lib, ident, pre, size, mode, bs=64):
    if (OUT / f"{tag}_cls.npy").exists():
        print("skip", tag); return
    t0 = time.time()
    m, fwd, mean, std = build(lib, ident, pre, size)
    dl = DataLoader(DS(DF.path, size, mode, mean, std), batch_size=bs, num_workers=4, shuffle=False)
    C, P = [], []
    for x in dl:
        x = x.to(DEV, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            c1, p1 = fwd(x)
            c2, p2 = fwd(torch.flip(x, dims=[3]))  # hflip TTA
        C.append(((c1 + c2) / 2).float().cpu().numpy())
        if p1 is not None:
            P.append(((p1 + p2) / 2).float().cpu().numpy())
    np.save(OUT / f"{tag}_cls.npy", np.concatenate(C))
    if P:
        np.save(OUT / f"{tag}_patch.npy", np.concatenate(P))
    print(f"{tag}: {np.concatenate(C).shape} in {time.time() - t0:.0f}s", flush=True)
    del m; torch.cuda.empty_cache()


# (tag, library, model id, pretrained tag, input size, resize mode)
JOBS = [
    ("dinov2_b_wide",        "timm", "vit_base_patch14_dinov2.lvd142m",       None, 224, "wide"),
    ("dinov2_b_letterbox",   "timm", "vit_base_patch14_dinov2.lvd142m",       None, 224, "letterbox"),
    ("dinov2_b_squash",      "timm", "vit_base_patch14_dinov2.lvd142m",       None, 224, "squash"),
    ("dinov2_b_reg_wide",    "timm", "vit_base_patch14_reg4_dinov2.lvd142m",  None, 224, "wide"),
    ("dinov2_l_wide",        "timm", "vit_large_patch14_dinov2.lvd142m",      None, 224, "wide"),
    ("dinov2_l_reg_wide",    "timm", "vit_large_patch14_reg4_dinov2.lvd142m", None, 224, "wide"),
    ("dinov2_l_letterbox",   "timm", "vit_large_patch14_dinov2.lvd142m",      None, 224, "letterbox"),
    ("clip_l14_openai",      "open_clip", "ViT-L-14", "openai",               224, "letterbox"),
    ("clip_l14_datacomp",    "open_clip", "ViT-L-14", "datacomp_xl_s13b_b90k", 224, "letterbox"),
    ("siglip_so400m_384",    "open_clip", "ViT-SO400M-14-SigLIP-384", "webli", 384, "letterbox"),
    ("dinov2_g_wide",        "timm", "vit_giant_patch14_dinov2.lvd142m",      None, 224, "wide"),
]

for job in JOBS:
    try:
        extract(*job)
    except Exception as e:  # keep going; report at the end
        print("FAILED", job[0], repr(e), flush=True)

with zipfile.ZipFile("/kaggle/working/features.zip", "w", zipfile.ZIP_STORED) as z:
    for f in sorted(OUT.iterdir()):
        z.write(f, f.name)
print("done ->", sorted(f.name for f in OUT.iterdir()))
