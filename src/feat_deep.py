"""Extract deep embeddings for train+test+extra (row order = common.all_images()).

Examples:
  python src/feat_deep.py --model dinov2_s --limit 32        # quick speed benchmark
  python src/feat_deep.py --model dinov2_b --resize letterbox
  python src/feat_deep.py --model clip_b16

Saves (unnormalised, hflip-TTA averaged):
  features/<tag>_cls.npy    global embedding (CLS token / CLIP image embedding)
  features/<tag>_patch.npy  mean of patch tokens (ViT backbones only)
where <tag> = <model>_<resize>_<size>.
"""
import argparse
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common import FEAT_DIR, all_images, seed_everything

# name -> (library, identifier, pretrained tag, default size)
MODELS = {
    "dinov2_s": ("timm", "vit_small_patch14_dinov2.lvd142m", None, 224),
    "dinov2_s_reg": ("timm", "vit_small_patch14_reg4_dinov2.lvd142m", None, 224),
    "dinov2_b": ("timm", "vit_base_patch14_dinov2.lvd142m", None, 224),
    "dinov2_b_reg": ("timm", "vit_base_patch14_reg4_dinov2.lvd142m", None, 224),
    "dinov2_l": ("timm", "vit_large_patch14_dinov2.lvd142m", None, 224),
    "dinov2_l_reg": ("timm", "vit_large_patch14_reg4_dinov2.lvd142m", None, 224),
    "clip_b16": ("open_clip", "ViT-B-16", "laion2b_s34b_b88k", 224),
    "clip_l14": ("open_clip", "ViT-L-14", "openai", 224),
    "siglip_b16": ("open_clip", "ViT-B-16-SigLIP", "webli", 224),
}


WIDE = (448, 196)  # (W, H), both multiples of 14; matches the ~2.3 median aspect ratio


def resize_img(img: Image.Image, size: int, mode: str, fill=(124, 116, 104)) -> Image.Image:
    if mode == "wide":  # letterbox into a wide canvas (timm/DINOv2 only)
        W, H = WIDE
        w, h = img.size
        s = min(W / w, H / h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        canvas = Image.new("RGB", (W, H), fill)
        canvas.paste(img, ((W - img.size[0]) // 2, (H - img.size[1]) // 2))
        return canvas
    if mode == "squash":
        return img.resize((size, size), Image.BICUBIC)
    w, h = img.size
    s = size / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(img, ((size - img.size[0]) // 2, (size - img.size[1]) // 2))
    return canvas


class ImgDS(Dataset):
    def __init__(self, paths, size, mode, mean, std):
        self.paths, self.size, self.mode = list(paths), size, mode
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = resize_img(Image.open(self.paths[i]).convert("RGB"), self.size, self.mode)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (x - self.mean) / self.std


def build(name):
    lib, ident, tag, size = MODELS[name]
    if lib == "timm":
        import timm
        m = timm.create_model(ident, pretrained=True, num_classes=0, img_size=size,
                              dynamic_img_size=True)
        cfg = m.pretrained_cfg
        mean, std = cfg["mean"], cfg["std"]

        def fwd(x):
            tok = m.forward_features(x)  # [B, prefix + patches, D]
            npre = getattr(m, "num_prefix_tokens", 1)
            return tok[:, 0], tok[:, npre:].mean(1)
    else:
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms(ident, pretrained=tag)
        norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
        mean, std = norm.mean, norm.std

        def fwd(x):
            return m.encode_image(x), None
    return m.eval(), fwd, mean, std, size


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--resize", default="letterbox", choices=["letterbox", "squash", "wide"])
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="only first N images (benchmark)")
    a = ap.parse_args()
    seed_everything()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, fwd, mean, std, size = build(a.model)
    assert not (a.resize == "wide" and MODELS[a.model][0] != "timm"), "wide only for timm models"
    size = a.size or size
    m.to(dev)
    if dev == "cuda":
        m.half()
    df = all_images()
    if a.limit:
        df = df.iloc[: a.limit]
    dl = DataLoader(ImgDS(df["path"], size, a.resize, mean, std), batch_size=a.batch,
                    num_workers=a.workers, shuffle=False)
    cls_out, patch_out = [], []
    t0 = time.time()
    for x in tqdm(dl, desc=a.model):
        x = x.to(dev)
        if dev == "cuda":
            x = x.half()
        c1, p1 = fwd(x)
        c2, p2 = fwd(torch.flip(x, dims=[3]))  # hflip TTA
        cls_out.append(((c1 + c2) / 2).float().cpu().numpy())
        if p1 is not None:
            patch_out.append(((p1 + p2) / 2).float().cpu().numpy())
    dt = time.time() - t0
    print(f"{len(df)} imgs in {dt:.1f}s -> {dt / len(df):.3f} s/img on {dev}")
    if a.limit:
        print("benchmark only, nothing saved")
        return
    tag = f"{a.model}_{a.resize}" + ("" if a.resize == "wide" else f"_{size}")
    np.save(FEAT_DIR / f"{tag}_cls.npy", np.concatenate(cls_out))
    if patch_out:
        np.save(FEAT_DIR / f"{tag}_patch.npy", np.concatenate(patch_out))
    print("saved", tag, np.concatenate(cls_out).shape)


if __name__ == "__main__":
    main()
