"""Generate many thumbnail variants: the white part of a silhouette image is filled with
collages of real food photos, with a Vietnam flag in the top-left corner.

Usage:
    python make_thumbnails.py wing_girl.jpg archive/Images
    python make_thumbnails.py wing_girl.jpg archive/Images --count 36 --out thumbs

Writes thumbs/thumb_01_*.jpg ... and thumbs/contact_sheet.jpg (all of them side by side).
Needs: pip install opencv-python-headless numpy
"""
import argparse
import math
import os
import random
import sys
from functools import lru_cache

import cv2
import numpy as np

W, H = 1280, 720                     # YouTube thumbnail size
EXTS = {".jpg", ".jpeg", ".png"}
FLAG_WIDTH = 170                     # Vietnam flag size (top-left corner)
FLAG_MARGIN = 32


@lru_cache(maxsize=512)
def load(path):
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(path)
    return img


def food_tile(pool, rng, w, h, zoom=(1.0, 1.7)):
    """A random zoomed-in piece of a random food photo, cut to w x h."""
    for _ in range(5):
        try:
            img = load(rng.choice(pool))
            break
        except ValueError:
            continue
    ih, iw = img.shape[:2]
    z = rng.uniform(*zoom)
    cw = min(iw, ih * w / h) / z
    ch = cw * h / w
    cx = iw / 2 + rng.uniform(-1, 1) * (iw - cw) / 2 * 0.6      # food is usually near the middle
    cy = ih / 2 + rng.uniform(-1, 1) * (ih - ch) / 2 * 0.6
    x0, y0 = int(max(0, cx - cw / 2)), int(max(0, cy - ch / 2))
    crop = img[y0:y0 + max(2, int(ch)), x0:x0 + max(2, int(cw))]
    interp = cv2.INTER_AREA if crop.shape[1] > w else cv2.INTER_CUBIC
    return cv2.resize(crop, (max(1, w), max(1, h)), interpolation=interp)


# ------------------------------- layouts -------------------------------
def bsp(canvas, pool, rng, x, y, w, h, min_c, max_c, gap, size_fn=None):
    """Cut the area into random rectangles; fill each with a food tile."""
    limit = size_fn(x + w / 2, y + h / 2) if size_fn else max_c
    can_w, can_h = w >= 2 * min_c, h >= 2 * min_c
    if (max(w, h) > limit or rng.random() < 0.45) and (can_w or can_h):
        if can_w and can_h:
            vertical = w > h * 1.2 or (h <= w * 1.2 and rng.random() < 0.5)
        else:
            vertical = can_w
        r = rng.uniform(0.38, 0.62)
        if vertical:
            w1 = min(max(int(w * r), min_c), w - min_c)
            bsp(canvas, pool, rng, x, y, w1, h, min_c, max_c, gap, size_fn)
            bsp(canvas, pool, rng, x + w1, y, w - w1, h, min_c, max_c, gap, size_fn)
        else:
            h1 = min(max(int(h * r), min_c), h - min_c)
            bsp(canvas, pool, rng, x, y, w, h1, min_c, max_c, gap, size_fn)
            bsp(canvas, pool, rng, x, y + h1, w, h - h1, min_c, max_c, gap, size_fn)
        return
    canvas[y:y + h, x:x + w] = food_tile(pool, rng, w, h)
    if gap:
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (0, 0, 0), gap)


def layout_grid(pool, rng, cell, gap):
    canvas = np.zeros((H, W, 3), np.uint8)
    cols, rows = max(1, round(W / cell)), max(1, round(H / cell))
    xs, ys = np.linspace(0, W, cols + 1).astype(int), np.linspace(0, H, rows + 1).astype(int)
    for j in range(rows):
        for i in range(cols):
            x, y, w, h = xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j]
            canvas[y:y + h, x:x + w] = food_tile(pool, rng, w, h)
            if gap:
                cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (0, 0, 0), gap)
    return canvas


def blit(canvas, tile, mask, cx, cy):
    """Paste tile (with a 0-1 mask) centered at cx, cy, clipped to the canvas."""
    th, tw = tile.shape[:2]
    x0, y0 = int(cx - tw / 2), int(cy - th / 2)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(tw, W - x0), min(th, H - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    region = canvas[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1].astype(np.float32)
    m = mask[sy0:sy1, sx0:sx1, None]
    canvas[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = (
        region * (1 - m) + tile[sy0:sy1, sx0:sx1].astype(np.float32) * m).astype(np.uint8)


def layout_plates(pool, rng, n=150, r_range=(38, 105)):
    """Round 'plates': small circular food photos with a white rim, on a dark backdrop."""
    canvas = np.zeros((H, W, 3), np.uint8)
    bsp(canvas, pool, rng, 0, 0, W, H, 120, 260, 0)
    canvas = (canvas * 0.45).astype(np.uint8)
    for _ in range(n):
        r = rng.randint(*r_range)
        tile = food_tile(pool, rng, 2 * r, 2 * r)
        mask = np.zeros((2 * r, 2 * r), np.float32)
        cv2.circle(mask, (r, r), r - 1, 1.0, -1, cv2.LINE_AA)
        cv2.circle(tile, (r, r), r - 2, (240, 240, 240), 3, cv2.LINE_AA)
        blit(canvas, tile, mask, rng.uniform(0, W), rng.uniform(0, H))
    return canvas


def layout_polaroid(pool, rng, n=75):
    """Tilted little photos with white borders, scattered and overlapping."""
    canvas = np.zeros((H, W, 3), np.uint8)
    bsp(canvas, pool, rng, 0, 0, W, H, 140, 300, 0)
    canvas = (canvas * 0.4).astype(np.uint8)
    for _ in range(n):
        w = rng.randint(130, 250)
        h = int(w * 0.75)
        pad = 7
        tile = np.full((h + 2 * pad, w + 2 * pad, 3), 245, np.uint8)
        tile[pad:pad + h, pad:pad + w] = food_tile(pool, rng, w, h)
        mask = np.ones(tile.shape[:2], np.float32)
        angle = rng.uniform(-25, 25)
        th, tw = tile.shape[:2]
        size = int(math.hypot(tw, th)) + 2
        M = cv2.getRotationMatrix2D((tw / 2, th / 2), angle, 1.0)
        M[0, 2] += size / 2 - tw / 2
        M[1, 2] += size / 2 - th / 2
        tile = cv2.warpAffine(tile, M, (size, size))
        mask = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_LINEAR)
        shadow = cv2.GaussianBlur(mask, (0, 0), 4) * 0.5
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        blit(canvas, np.zeros_like(tile), shadow, cx + 4, cy + 5)
        blit(canvas, tile, mask, cx, cy)
    return canvas


# ------------------------------- finishing -------------------------------
def draw_flag(img, x, y, w):
    h = w * 2 // 3
    cv2.rectangle(img, (x + 4, y + 5), (x + w + 4, y + h + 5), (0, 0, 0), -1)         # shadow
    cv2.rectangle(img, (x, y), (x + w, y + h), (29, 37, 218), -1)                      # red
    cx, cy, R = x + w / 2, y + h / 2, h / 3
    pts = []
    for i in range(10):
        ang = math.radians(-90 + i * 36)
        rad = R if i % 2 == 0 else R * 0.382
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    cv2.fillPoly(img, [np.round(np.array(pts) * 16).astype(np.int32)], (0, 255, 255),
                 cv2.LINE_AA, shift=4)                                                 # star
    cv2.rectangle(img, (x, y), (x + w, y + h), (235, 235, 235), 2, cv2.LINE_AA)


def load_mask(path, invert):
    data = np.fromfile(path, np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if gray is None:
        sys.exit(f"Can't read {path}")
    if invert:
        gray = 255 - gray
    s = min(W / gray.shape[1], H / gray.shape[0])
    small = cv2.resize(gray, (int(gray.shape[1] * s), int(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W), np.uint8)                        # black bars if the aspect differs
    y0, x0 = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return np.clip((canvas.astype(np.float32) - 90) / 80, 0, 1)[..., None]   # soft edges


def saturate(img, amount):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * amount, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


STYLES = [
    ("mosaic", lambda pool, rng: bsp_canvas(pool, rng, 80, 220, 2)),
    ("tiny", lambda pool, rng: layout_grid(pool, rng, rng.choice([56, 64, 80]), 1)),
    ("plates", lambda pool, rng: layout_plates(pool, rng)),
    ("polaroid", lambda pool, rng: layout_polaroid(pool, rng)),
    ("big", lambda pool, rng: bsp_canvas(pool, rng, 200, 420, 3)),
    ("zoom", lambda pool, rng: bsp_canvas(pool, rng, 56, 300, 1, radial=True)),
]


def bsp_canvas(pool, rng, min_c, max_c, gap, radial=False):
    canvas = np.zeros((H, W, 3), np.uint8)
    size_fn = None
    if radial:       # small pieces in the middle, bigger toward the edges
        far = math.hypot(W / 2, H / 2)
        size_fn = lambda x, y: 70 + (max_c - 70) * min(1, math.hypot(x - W / 2, y - H / 2) / far * 1.4)
    bsp(canvas, pool, rng, 0, 0, W, H, min_c, max_c, gap, size_fn)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("silhouette", help="image with a white shape on a black background")
    ap.add_argument("foods", help="folder with food photos (searched recursively)")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--out", default="thumbs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--invert", action="store_true", help="use if your shape is black on white")
    args = ap.parse_args()

    dishes = {}
    for root, _, files in os.walk(args.foods):
        for f in files:
            if os.path.splitext(f)[1].lower() in EXTS:
                dishes.setdefault(os.path.basename(root), []).append(os.path.join(root, f))
    if not dishes:
        sys.exit(f"No images found under {args.foods}")
    all_photos = [p for ps in dishes.values() for p in ps]
    dish_names = sorted(dishes)
    alpha = load_mask(args.silhouette, args.invert)
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(all_photos):,} photos in {len(dishes)} folders")

    sheet_tiles = []
    for i in range(args.count):
        rng = random.Random(args.seed * 100003 + i)
        name, make = STYLES[i % len(STYLES)]
        single = (i // len(STYLES)) % 2 == 1                  # every other round: one dish only
        dish = rng.choice(dish_names) if single else None
        pool = dishes[dish] if single else all_photos
        fill = make(pool, rng)
        fill = saturate(fill, rng.uniform(1.0, 1.35))
        out = (fill.astype(np.float32) * alpha).astype(np.uint8)
        draw_flag(out, FLAG_MARGIN, FLAG_MARGIN, FLAG_WIDTH)
        label = f"{name}" + (f"_{dish.replace(' ', '-')}" if dish else "")
        path = os.path.join(args.out, f"thumb_{i + 1:02d}_{label}.jpg")
        cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        small = cv2.resize(out, (400, 225), interpolation=cv2.INTER_AREA)
        cv2.putText(small, f"{i + 1}", (8, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(small, f"{i + 1}", (8, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        sheet_tiles.append(small)
        print(f"  {path}")

    cols = 4
    while len(sheet_tiles) % cols:
        sheet_tiles.append(np.zeros_like(sheet_tiles[0]))
    rows = [np.hstack(sheet_tiles[r:r + cols]) for r in range(0, len(sheet_tiles), cols)]
    cv2.imwrite(os.path.join(args.out, "contact_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved {args.count} thumbnails and contact_sheet.jpg in {args.out}/")


if __name__ == "__main__":
    main()