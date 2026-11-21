# Fine-tune DINOv2 on the 15 seeds + confident sub04 pseudo-labels (Kaggle GPU).
# Kaggle settings: Accelerator = GPU (T4/P100), Internet = ON, competition data attached.
# Outputs in /kaggle/working:
#   ft_<tag>_probs.npy  [7972, 5] OUT-OF-FOLD softmax (2-fold cross-fitting, hflip TTA), index order
#   ft_<tag>_emb.npy    [7972, D] out-of-fold fine-tuned embedding (CLS ++ mean patch, hflip TTA)
#   ft_fold.npy         fold id of each unlabelled row (-1 = seed)
#   ft_index.csv, sub05_ft_ensemble.csv (avg of all trained models), finetune_outputs.zip
# Allowed by the rules: only the 15 train labels + pseudo-labels derived from unlabelled data.
import base64, gzip, io, math, os, subprocess, sys, time, zipfile
from pathlib import Path

LOCAL_SMOKE = os.environ.get("SMOKE") == "1"  # tiny CPU run to test the code path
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
PSEUDO_B64 = None  # filled in by the notebook builder (gzip+base64 of pseudo_sub04.csv)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cpu" and not LOCAL_SMOKE:  # fail fast: on CPU this would run for days
    raise SystemExit("NO GPU: Settings -> Accelerator -> GPU T4 x2, then Save Version again")
W, H = 448, 196  # wide letterbox, multiples of 14
FILL = (124, 116, 104)

CONFIGS = [
    # tag, timm id, trainable last blocks, epochs, batch, lr_backbone, lr_head, seed
    dict(tag="dinov2_l", model="vit_large_patch14_dinov2.lvd142m", n_train=6, epochs=6, bs=32,
         lr_bb=2e-5, lr_head=1e-3, seed=0),
    dict(tag="dinov2_b", model="vit_base_patch14_dinov2.lvd142m", n_train=6, epochs=6, bs=48,
         lr_bb=3e-5, lr_head=1e-3, seed=1),
]
KEEP_FRAC = 0.7     # per class, keep the most confident 70% of pseudo-labels
SEED_REPEAT = 20    # each of the 15 seeds appears this many times per epoch
LABEL_SMOOTH = 0.1

NW = 0 if LOCAL_SMOKE else 4  # DataLoader workers (Windows spawn would re-run this script)
if LOCAL_SMOKE:
    SEED_REPEAT = 2
    CONFIGS = [dict(tag="smoke", model="vit_small_patch14_dinov2.lvd142m", n_train=2, epochs=1, bs=8,
                    lr_bb=2e-5, lr_head=1e-3, seed=0)]


def find_data():
    if LOCAL_SMOKE:
        return Path(os.environ["DATA_DIR"])
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if {"train.csv", "test.csv", "extra.csv"} <= set(files):
            return Path(root)
    raise SystemExit("Competition data not found: Input -> + Add Input -> Competitions -> this competition.")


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
    ps = pd.read_csv(os.environ.get("PSEUDO_CSV", "pseudo_sub04.csv"))
assert (ps["id"].values == DF["id"].values).all(), "pseudo-label order mismatch"
DF["label"] = ps["label"].map({c: i for i, c in enumerate(CLASSES)}).values
DF["conf"] = ps["conf"].values
tr = DF[DF.split == "train"]
assert (tr["label"].values == tr["name_class"].map({c: i for i, c in enumerate(CLASSES)}).values).all()
if LOCAL_SMOKE:  # keep seeds + a few unlabelled rows
    DF = pd.concat([DF[DF.split == "train"], DF[DF.split != "train"].iloc[:: max(1, len(DF) // 40)]],
                   ignore_index=True)
DF[["id", "split"]].to_csv(OUT / "ft_index.csv", index=False)
print("images:", len(DF), "device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")


# ------------------------------------------------------------------ image cache (uint8, letterboxed)
def letterbox(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(W / w, H / h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new("RGB", (W, H), FILL)
    c.paste(img, ((W - img.size[0]) // 2, (H - img.size[1]) // 2))
    return np.array(c, dtype=np.uint8)  # writable copy


class _Load(Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return torch.from_numpy(letterbox(self.p[i]))


t0 = time.time()
CACHE = torch.cat([b for b in DataLoader(_Load(DF.path), batch_size=64, num_workers=NW)])  # [N,H,W,3]
CACHE = CACHE.permute(0, 3, 1, 2).contiguous()  # [N,3,H,W] uint8
print(f"cached {tuple(CACHE.shape)} in {time.time() - t0:.0f}s")

AUG = T.Compose([
    T.RandomResizedCrop((H, W), scale=(0.6, 1.0), ratio=(W / H * 0.8, W / H * 1.25), antialias=True),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),  # hue untouched: colour = class
])


class TrainDS(Dataset):
    def __init__(self, rows, labels): self.r, self.y = rows, labels
    def __len__(self): return len(self.r)
    def __getitem__(self, i): return AUG(CACHE[self.r[i]]), self.y[i]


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
        with torch.no_grad():  # frozen trunk: no activations kept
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


N_FOLDS = 2  # cross-fitting: a model never predicts images whose pseudo-label it was trained on


def make_folds(seed=123):
    """Stratified (by pseudo-label) random split of the unlabelled rows into N_FOLDS folds."""
    rng = np.random.default_rng(seed)
    fold = np.full(len(DF), -1)
    unl = np.where(DF.split.values != "train")[0]
    for c in range(len(CLASSES)):
        r = unl[DF.label.values[unl] == c]
        r = r[rng.permutation(len(r))]
        fold[r] = np.arange(len(r)) % N_FOLDS
    return fold


def training_rows(fold, held):
    """Seeds (repeated) + top KEEP_FRAC most confident pseudo-labels per class, excluding fold `held`."""
    rows, ys = [], []
    seeds = np.where(DF.split.values == "train")[0]
    rows += list(np.repeat(seeds, SEED_REPEAT)); ys += list(np.repeat(DF.label.values[seeds], SEED_REPEAT))
    pool = (DF.split.values != "train") & (fold != held)
    for c in range(len(CLASSES)):
        cand = np.where(pool & (DF.label.values == c))[0]
        keep = cand[np.argsort(-DF.conf.values[cand])][: max(1, int(KEEP_FRAC * len(cand)))]
        rows += list(keep); ys += [c] * len(keep)
    rows, ys = np.array(rows), np.array(ys)
    print(f"  fold-out {held}: train rows per class {np.bincount(ys, minlength=len(CLASSES))}")
    return rows, ys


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


def heldout_report(net, mon_rows):
    """Agreement with sub04 pseudo-labels on held-out rows, split by sub04 confidence.
    High-conf agreement ~ generalisation; low-conf rows are where the model may (correctly) disagree."""
    p, _ = predict(net, mon_rows)
    agree = p.argmax(1) == DF.label.values[mon_rows]
    hi = DF.conf.values[mon_rows] >= np.median(DF.conf.values[mon_rows])
    return f"held-out agree {agree.mean():.3f} (high-conf {agree[hi].mean():.3f}, low-conf {agree[~hi].mean():.3f})"


def train_one(cfg, rows, ys, mon_rows, tag):
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    net = Net(cfg["model"], cfg["n_train"]).to(DEV)
    dl = DataLoader(TrainDS(rows, ys), batch_size=cfg["bs"], shuffle=True, num_workers=NW,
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
        for x, y in dl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                logits = net(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=LABEL_SMOOTH)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        print(f"[{tag}] epoch {ep + 1}/{cfg['epochs']} loss {tot / n:.4f} train-acc {correct / n:.3f} | "
              f"{heldout_report(net, mon_rows)} ({time.time() - t0:.0f}s)", flush=True)
    return net


FOLD = make_folds()
SEEDS = np.where(DF.split.values == "train")[0]
TEST = DF.split.values == "test"
all_probs = []
for cfg in CONFIGS:
    t0 = time.time()
    oof = np.zeros((len(DF), len(CLASSES)), np.float32)   # out-of-fold probs for unlabelled rows
    emb = None
    seed_probs = []
    try:
        for held in range(N_FOLDS):
            rows, ys = training_rows(FOLD, held)
            held_rows = np.where(FOLD == held)[0]
            rng = np.random.default_rng(held)
            mon = held_rows[rng.permutation(len(held_rows))[:800]]  # per-epoch monitor subsample
            net = train_one(cfg, rows, ys, mon, f"{cfg['tag']}/f{held}")
            p, e = predict(net, held_rows)
            oof[held_rows] = p
            if emb is None:
                emb = np.zeros((len(DF), e.shape[1]), np.float16)
            emb[held_rows] = e
            ps, es = predict(net, SEEDS)  # seeds are in every fold's training set (in-sample)
            seed_probs.append(ps); emb[SEEDS] = es
            del net
            if DEV == "cuda":
                torch.cuda.empty_cache()
    except Exception as ex:
        print("FAILED", cfg["tag"], repr(ex), flush=True)
        continue
    oof[SEEDS] = np.mean(seed_probs, 0)
    np.save(OUT / f"ft_{cfg['tag']}_probs.npy", oof)
    np.save(OUT / f"ft_{cfg['tag']}_emb.npy", emb)
    pred = oof.argmax(1)
    unl = DF.split.values != "train"
    print(f"[{cfg['tag']}] done in {time.time() - t0:.0f}s | seed acc (in-sample) "
          f"{(pred[SEEDS] == DF.label.values[SEEDS]).mean():.3f} | OUT-OF-FOLD agreement with sub04 "
          f"{(pred[unl] == DF.label.values[unl]).mean():.3f} | test dist {np.bincount(pred[TEST], minlength=5)}",
          flush=True)
    all_probs.append(oof)

if all_probs:
    avg = np.mean(all_probs, 0)
    sub = pd.DataFrame({"id": DF.id.values[TEST], "name_class": np.array(CLASSES)[avg[TEST].argmax(1)]})
    sub.to_csv(OUT / "sub05_ft_ensemble.csv", index=False)
    np.save(OUT / "ft_fold.npy", FOLD)
    print("sub05 distribution:", sub.name_class.value_counts().reindex(CLASSES).to_dict())
    with zipfile.ZipFile(OUT / "finetune_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob("ft_*")) + [OUT / "sub05_ft_ensemble.csv"]:
            z.write(f, f.name)
    print("done ->", sorted(f.name for f in OUT.iterdir()))
