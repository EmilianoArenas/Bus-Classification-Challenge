"""Hand-crafted colour + geometry descriptors for every image (train+test+extra).

Images are vehicle crops with visible background; the "mask" consists of small pure-black
privacy rectangles, which are excluded from every histogram (max channel <= BLACK_THR).
The vehicle sits roughly in the centre of the (10%-enlarged) bbox, so histograms are also
computed on a central window and on upper/lower bands of it.

Outputs (row order = common.all_images()):
  features/color.npy   float32 [N, D]  Hellinger-normalised concatenated histograms
  features/geom.npy    float32 [N, 3]  log(w), log(h), log(w/h) of the original crop
  features/index.csv   id, split, name_class
"""
import numpy as np
import cv2
from tqdm import tqdm

from common import FEAT_DIR, all_images

BLACK_THR = 12
MAX_SIDE = 256


def _hist_block(hsv, lab, valid):
    """Histograms over the pixels selected by boolean mask `valid`."""
    h = hsv[..., 0][valid].astype(np.float32) * 2.0  # OpenCV H in [0,180) -> degrees
    s = hsv[..., 1][valid].astype(np.float32) / 255.0
    v = hsv[..., 2][valid].astype(np.float32) / 255.0
    a = lab[..., 1][valid].astype(np.float32)
    b = lab[..., 2][valid].astype(np.float32)
    n = max(len(h), 1)
    out = []
    # joint hue x saturation (18 x 4), hue only meaningful when saturated
    hs, _, _ = np.histogram2d(h, s, bins=[18, 4], range=[[0, 360], [0, 1]])
    out.append(hs.ravel() / n)
    # hue of chromatic pixels only (24 bins), weighted by saturation
    chrom = (s > 0.25) & (v > 0.2)
    hc, _ = np.histogram(h[chrom], bins=24, range=(0, 360), weights=s[chrom])
    out.append(hc / max(hc.sum(), 1e-6))
    out.append(np.array([chrom.mean() if n > 1 else 0.0]))  # chromatic fraction
    # value histogram (8)
    hv, _ = np.histogram(v, bins=8, range=(0, 1))
    out.append(hv / n)
    # Lab a*b* joint histogram (8x8)
    ab, _, _ = np.histogram2d(a, b, bins=[8, 8], range=[[64, 192], [64, 192]])
    out.append(ab.ravel() / n)
    return np.concatenate(out)


def describe(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    H0, W0 = bgr.shape[:2]
    scale = MAX_SIDE / max(H0, W0)
    if scale < 1:
        bgr = cv2.resize(bgr, (round(W0 * scale), round(H0 * scale)), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    notblack = bgr.max(axis=2) > BLACK_THR

    yy, xx = np.mgrid[0:H, 0:W]
    # central window: drop ~10% border on each side (bbox was enlarged 10%)
    cy0, cy1, cx0, cx1 = int(0.1 * H), int(0.9 * H), int(0.1 * W), int(0.9 * W)
    center = (yy >= cy0) & (yy < cy1) & (xx >= cx0) & (xx < cx1)
    mid = (cy0 + cy1) // 2
    regions = [
        notblack,                       # whole crop
        notblack & center,              # vehicle core
        notblack & center & (yy < mid),  # upper band (roof / windows / livery)
        notblack & center & (yy >= mid),  # lower band (skirt / livery stripes)
    ]
    feats = [_hist_block(hsv, lab, r) for r in regions]
    feats = [np.sqrt(np.clip(f, 0, None)) for f in feats]  # Hellinger
    feats = [f / (np.linalg.norm(f) + 1e-8) for f in feats]
    geom = np.array([np.log(W0), np.log(H0), np.log(W0 / H0)], dtype=np.float32)
    return np.concatenate(feats).astype(np.float32), geom


def main():
    df = all_images()
    color, geom = [], []
    for p in tqdm(df["path"], desc="color"):
        c, g = describe(p)
        color.append(c)
        geom.append(g)
    FEAT_DIR.mkdir(exist_ok=True)
    np.save(FEAT_DIR / "color.npy", np.stack(color))
    np.save(FEAT_DIR / "geom.npy", np.stack(geom))
    df[["id", "split", "name_class"]].to_csv(FEAT_DIR / "index.csv", index=False)
    print("color", np.stack(color).shape, "geom", np.stack(geom).shape)


if __name__ == "__main__":
    main()
