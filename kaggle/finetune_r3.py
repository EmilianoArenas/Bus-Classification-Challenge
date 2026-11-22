# Round-3 Fine-tune DINOv2 (4-Fold Cross-Fitting @ Native 518x224) on the 15 seeds + sub10 (0.988 LB) teacher.
# Improvements over Round 2 (sub07 = 0.985 LB, sub10 = 0.988 LB):
#   1. Teacher = sub10 (5-model consensus, 0.988 LB) with KEEP_FRAC = 0.92 per class.
#   2. 4-Fold Cross-Fitting (N_FOLDS = 4, FOLD_SEED = 789): each fold model trains on 75% of the dataset
#      (vs 50% in Rounds 1 & 2), reducing out-of-fold variance on rare bus subtypes while remaining 100% OOF.
#   3. Higher native DINOv2 resolution: 518 x 224 (37 x 16 = 592 patches, +32% spatial detail vs 448x196).
#   4. Unfreeze last 4 blocks (n_train = 4) for fast training (~55 min total on T4) + strong regularization.
#   5. Balanced ensemble weights learned from sub10: 0.45 dinov2_l_518 + 0.30 dinov2_b_reg_518 + 0.25 dinov2_l_reg_518.
#
# Outputs in OUT_DIR (/content/output or /kaggle/working):
#   ft_r3_<tag>_probs.npy              [7972, 5] 4-fold OOF softmax (hflip TTA)
#   ft_r3_<tag>_emb.npy                [7972, D] 4-fold OOF fine-tuned embedding (CLS ++ mean patch)
#   ft_r3_fold.npy                     4-fold id of each unlabelled row (-1 = seed)
#   sub11_ft_r3_518_ensemble.csv       Round-3 4-fold 518x224 weighted ensemble
#   sub12_ft_8model_grand_ensemble.csv 0.55 * Round-3 (518x224 4-fold) + 0.45 * sub10 (448x196 5-model)
#   finetune_r3_outputs.zip            all outputs bundled (updated incrementally after each model)
import base64, gzip, io, math, os, subprocess, sys, time, zipfile
from pathlib import Path

LOCAL_SMOKE = os.environ.get("SMOKE") == "1"
if not LOCAL_SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0"], check=True)

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

CLASSES = ["not_bus", "bus_generic", "RTP", "CONGEsa", "corredor"]
PSEUDO_B64 = None  # filled in by the notebook builder (gzip+base64 of pseudo_sub10.csv)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cpu" and not LOCAL_SMOKE:
    raise SystemExit("NO GPU: Enable T4 GPU in Colab/Kaggle and re-run.")
W, H = 518, 224  # native DINOv2 518px wide letterbox (37x14 by 16x14 = 592 patches)
FILL = (124, 116, 104)

CONFIGS = [
    # tag, timm id, trainable last blocks, epochs, batch, lr_backbone, lr_head, seed, ensemble_weight
    dict(tag="dinov2_l_518",     model="vit_large_patch14_dinov2.lvd142m",      n_train=4, epochs=4, bs=32,
         lr_bb=2e-5, lr_head=1e-3, seed=101, weight=0.45),
    dict(tag="dinov2_b_reg_518", model="vit_base_patch14_reg4_dinov2.lvd142m",  n_train=4, epochs=4, bs=48,
         lr_bb=3e-5, lr_head=1e-3, seed=202, weight=0.30),
    dict(tag="dinov2_l_reg_518", model="vit_large_patch14_reg4_dinov2.lvd142m", n_train=4, epochs=4, bs=32,
         lr_bb=2e-5, lr_head=1e-3, seed=303, weight=0.25),
]
N_FOLDS = 4         # 4-fold cross-fitting: each fold trains on 75% of the unlabelled dataset
KEEP_FRAC = 0.92    # per class, keep top 92% most confident sub10 pseudo-labels
SEED_REPEAT = 32    # each of the 15 seeds appears 32 times per epoch (balances the larger 75% fold pool)
LABEL_SMOOTH = 0.06
FOLD_SEED = 789     # orthogonal split relative to Round 1 (123) and Round 2 (456)

NW = 0 if LOCAL_SMOKE else 2
if LOCAL_SMOKE:
    SEED_REPEAT = 2
    N_FOLDS = 2
    CONFIGS = [dict(tag="smoke_518", model="vit_small_patch14_reg4_dinov2.lvd142m", n_train=2, epochs=1, bs=8,
                    lr_bb=2e-5, lr_head=1e-3, seed=0, weight=1.0)]


def find_data():
    if "DATA_DIR" in os.environ and Path(os.environ["DATA_DIR"]).exists():
        for root, dirs, files in os.walk(os.environ["DATA_DIR"], followlinks=True):
            if {"train.csv", "test.csv", "extra.csv"} <= set(files):
                return Path(root)
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if {"train.csv", "test.csv", "extra.csv"} <= set(files):
            return Path(root)
    raise SystemExit("Competition data not found. Run Cell 1 in Colab or attach competition data in Kaggle.")


DATA = find_data()
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ index + pseudo-labels
parts = []
for name in ("train", "test", "extra"):
    d = pd.read_csv(DATA / f"{name}.csv")
    d["split"] = name
    d["path"] = [str(DATA / name / i) for i in d["id"]]
    parts.append(d)
DF = pd.concat(parts, ignore_index=True)
if PSEUDO_B64 is not None:
    ps = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(PSEUDO_B64))))
else:
    ps = pd.read_csv(os.environ.get("PSEUDO_CSV", "pseudo_sub10.csv"))
assert (ps["id"].values == DF["id"].values).all(), "pseudo-label order mismatch"
DF["label"] = ps["label"].map({c: i for i, c in enumerate(CLASSES)}).values
DF["conf"] = ps["conf"].values
p_cols = [f"p_{c}" for c in CLASSES]
TEACHER_PROBS = ps[p_cols].values.astype(np.float32) if set(p_cols) <= set(ps.columns) else None

tr = DF[DF.split == "train"]
assert (tr["label"].values == tr["name_class"].map({c: i for i, c in enumerate(CLASSES)}).values).all()
if LOCAL_SMOKE:
    keep_idx = np.r_[np.where(DF.split == "train")[0], np.where(DF.split != "train")[0][:: max(1, len(DF) // 40)]]
    DF = DF.iloc[keep_idx].reset_index(drop=True)
    if TEACHER_PROBS is not None:
        TEACHER_PROBS = TEACHER_PROBS[keep_idx]
DF[["id", "split"]].to_csv(OUT / "ft_r3_index.csv", index=False)
print("images:", len(DF), "res:", f"{W}x{H}", "folds:", N_FOLDS, "device:", DEV,
      torch.cuda.get_device_name(0) if DEV == "cuda" else "")


# ------------------------------------------------------------------ image cache (uint8, 518x224 letterboxed)
def letterbox(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(W / w, H / h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new("RGB", (W, H), FILL)
    c.paste(img, ((W - img.size[0]) // 2, (H - img.size[1]) // 2))
    return np.array(c, dtype=np.uint8)


class _Load(Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return torch.from_numpy(letterbox(self.p[i]))


t0 = time.time()
CACHE = torch.cat([b for b in DataLoader(_Load(DF.path), batch_size=64, num_workers=NW)])  # [N,H,W,3]
CACHE = CACHE.permute(0, 3, 1, 2).contiguous()  # [N,3,H,W] uint8 (~2.77 GB)
print(f"cached {tuple(CACHE.shape)} ({CACHE.nbytes / 1e9:.2f} GB) in {time.time() - t0:.0f}s")

AUG = T.Compose([
    T.RandomResizedCrop((H, W), scale=(0.65, 1.0), ratio=(W / H * 0.82, W / H * 1.22), antialias=True),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),  # hue untouched: colour = class
])


class TrainDS(Dataset):
    def __init__(self, rows, labels, weights):
        self.r, self.y, self.w = rows, labels, weights.astype(np.float32)
    def __len__(self): return len(self.r)
    def __getitem__(self, i): return AUG(CACHE[self.r[i]]), self.y[i], self.w[i]


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, ident, n_train):
        super().__init__()
        self.bb = timm.create_model(ident, pretrained=True, num_classes=0, img_size=(H, W),
                                    dynamic_img_size=True)
        cfg = self.bb.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.n_train = n_train
        self.npre = getattr(self.bb, "num_prefix_tokens", 1)
        for p in self.bb.parameters():
            p.requires_grad = False
        for blk in self.bb.blocks[-n_train:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.bb.norm.parameters():
            p.requires_grad = True
        D = self.bb.num_features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * D, len(CLASSES)))

    def embed(self, x_uint8):
        x = (x_uint8.float() / 255.0 - self.mean) / self.std
        bb = self.bb
        with torch.no_grad():
            x = bb.patch_embed(x)
            x = bb._pos_embed(x)
            x = bb.patch_drop(x)
            x = bb.norm_pre(x)
            for blk in bb.blocks[: -self.n_train]:
                x = blk(x)
        for blk in bb.blocks[-self.n_train:]:
            x = blk(x)
        x = bb.norm(x)
        return torch.cat([x[:, 0], x[:, self.npre:].mean(1)], 1)

    def forward(self, x):
        return self.head(self.embed(x))


def make_folds(seed=FOLD_SEED):
    rng = np.random.default_rng(seed)
    fold = np.full(len(DF), -1)
    unl = np.where(DF.split.values != "train")[0]
    for c in range(len(CLASSES)):
        r = unl[DF.label.values[unl] == c]
        r = r[rng.permutation(len(r))]
        fold[r] = np.arange(len(r)) % N_FOLDS
    return fold


def training_rows(fold, held):
    rows, ys, ws = [], [], []
    seeds = np.where(DF.split.values == "train")[0]
    rows += list(np.repeat(seeds, SEED_REPEAT))
    ys += list(np.repeat(DF.label.values[seeds], SEED_REPEAT))
    ws += [1.0] * (len(seeds) * SEED_REPEAT)
    pool = (DF.split.values != "train") & (fold != held)
    for c in range(len(CLASSES)):
        cand = np.where(pool & (DF.label.values == c))[0]
        keep = cand[np.argsort(-DF.conf.values[cand])][: max(1, int(KEEP_FRAC * len(cand)))]
        rows += list(keep)
        ys += [c] * len(keep)
        ws += list(np.clip(DF.conf.values[keep], 0.5, 1.0))
    rows, ys, ws = np.array(rows), np.array(ys), np.array(ws, dtype=np.float32)
    print(f"  fold-out {held}: train rows per class {np.bincount(ys, minlength=len(CLASSES))} (total {len(rows)})")
    return rows, ys, ws


@torch.inference_mode()
def predict(net, rows, bs=64):
    net.eval(); P, E = [], []
    for s in range(0, len(rows), bs):
        x = CACHE[rows[s:s + bs]].to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            e1, e2 = net.embed(x), net.embed(torch.flip(x, dims=[3]))
            p = (F.softmax(net.head(e1).float(), 1) + F.softmax(net.head(e2).float(), 1)) / 2
        P.append(p.cpu().numpy()); E.append(((e1 + e2) / 2).float().cpu().numpy())
    return np.concatenate(P), np.concatenate(E)


def train_one(cfg, rows, ys, ws, tag):
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    net = Net(cfg["model"], cfg["n_train"]).to(DEV)
    dl = DataLoader(TrainDS(rows, ys, ws), batch_size=cfg["bs"], shuffle=True, num_workers=NW,
                    drop_last=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    bb_params = [p for p in net.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb_params, "lr": cfg["lr_bb"]},
                             {"params": net.head.parameters(), "lr": cfg["lr_head"]}], weight_decay=0.05)
    total = cfg["epochs"] * len(dl)
    warm = max(1, len(dl) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    for ep in range(cfg["epochs"]):
        net.train(); t0 = time.time(); tot, correct, n = 0.0, 0, 0
        for x, y, w in dl:
            x = x.to(DEV, non_blocking=True)
            y = y.to(DEV, non_blocking=True)
            w = w.to(DEV, non_blocking=True)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                logits = net(x)
                per_sample = F.cross_entropy(logits.float(), y, reduction="none", label_smoothing=LABEL_SMOOTH)
                loss = (per_sample * w).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        print(f"[{tag}] epoch {ep + 1}/{cfg['epochs']} loss {tot / n:.4f} train-acc {correct / n:.3f} ({time.time() - t0:.0f}s)",
              flush=True)
    return net


FOLD = make_folds()
np.save(OUT / "ft_r3_fold.npy", FOLD)
SEEDS = np.where(DF.split.values == "train")[0]
TEST = DF.split.values == "test"
UNL = DF.split.values != "train"
all_probs, all_weights = [], []

for cfg in CONFIGS:
    t0 = time.time()
    oof = np.zeros((len(DF), len(CLASSES)), np.float32)
    emb = None
    seed_probs, seed_embs = [], []
    try:
        for held in range(N_FOLDS):
            rows, ys, ws = training_rows(FOLD, held)
            held_rows = np.where(FOLD == held)[0]
            net = train_one(cfg, rows, ys, ws, f"{cfg['tag']}/f{held}")
            p, e = predict(net, held_rows)
            oof[held_rows] = p
            if emb is None:
                emb = np.zeros((len(DF), e.shape[1]), np.float16)
            emb[held_rows] = e
            ps, es = predict(net, SEEDS)
            seed_probs.append(ps); seed_embs.append(es)
            fold_agree = (p.argmax(1) == DF.label.values[held_rows]).mean()
            print(f"  -> [{cfg['tag']}/f{held}] OOF held-out agree with sub10: {fold_agree:.4f}", flush=True)
            del net
            if DEV == "cuda":
                torch.cuda.empty_cache()
    except Exception as ex:
        print("FAILED", cfg["tag"], repr(ex), flush=True)
        continue
    oof[SEEDS] = np.mean(seed_probs, 0)
    emb[SEEDS] = np.mean(seed_embs, 0).astype(np.float16)
    np.save(OUT / f"ft_r3_{cfg['tag']}_probs.npy", oof)
    np.save(OUT / f"ft_r3_{cfg['tag']}_emb.npy", emb)
    pred = oof.argmax(1)
    hi = DF.conf.values[TEST] >= np.median(DF.conf.values[TEST])
    print(f"[{cfg['tag']}] DONE in {time.time() - t0:.0f}s | seed acc {(pred[SEEDS] == DF.label.values[SEEDS]).mean():.3f} | "
          f"OOF test agree with sub10: {(pred[TEST] == DF.label.values[TEST]).mean():.4f} "
          f"(hi:{(pred[TEST][hi] == DF.label.values[TEST][hi]).mean():.4f} lo:{(pred[TEST][~hi] == DF.label.values[TEST][~hi]).mean():.4f}) | "
          f"test dist {np.bincount(pred[TEST], minlength=5)}", flush=True)
    all_probs.append(oof)
    all_weights.append(cfg["weight"])

    # Update outputs incrementally after every completed model
    w_arr = np.array(all_weights, dtype=np.float32)
    w_arr /= w_arr.sum()
    avg_r3 = sum(w * p for w, p in zip(w_arr, all_probs))
    np.save(OUT / "ft_r3_ens_probs.npy", avg_r3)
    sub11 = pd.DataFrame({"id": DF.id.values[TEST], "name_class": np.array(CLASSES)[avg_r3[TEST].argmax(1)]})
    sub11.to_csv(OUT / "sub11_ft_r3_518_ensemble.csv", index=False)
    extra_csvs = [OUT / "sub11_ft_r3_518_ensemble.csv"]
    if TEACHER_PROBS is not None:
        grand = 0.55 * avg_r3 + 0.45 * TEACHER_PROBS
        sub12 = pd.DataFrame({"id": DF.id.values[TEST], "name_class": np.array(CLASSES)[grand[TEST].argmax(1)]})
        sub12.to_csv(OUT / "sub12_ft_8model_grand_ensemble.csv", index=False)
        extra_csvs.append(OUT / "sub12_ft_8model_grand_ensemble.csv")
    with zipfile.ZipFile(OUT / "finetune_r3_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob("ft_r3_*")) + extra_csvs:
            z.write(f, f.name)

if all_probs:
    print("sub11 (pure R3 4-fold 518x224) dist:", sub11.name_class.value_counts().reindex(CLASSES).to_dict())
    if TEACHER_PROBS is not None:
        print("sub12 (8-model grand ensemble) dist:", sub12.name_class.value_counts().reindex(CLASSES).to_dict())
        print("diffs vs sub10: sub11 =", (avg_r3[TEST].argmax(1) != TEACHER_PROBS[TEST].argmax(1)).sum(),
              "| sub12 =", (grand[TEST].argmax(1) != TEACHER_PROBS[TEST].argmax(1)).sum())
    print("ALL DONE ->", sorted(f.name for f in OUT.iterdir()))
