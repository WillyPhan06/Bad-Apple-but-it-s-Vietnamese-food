"""Step 2 of 2: draw the final video from matches.csv.

Usage:
    python render.py bad_apple.mp4                      (reads matches.csv, writes output_food.mp4)
    python render.py bad_apple.mp4 --matches matches.csv --out output_food.mp4

Needs: pip install opencv-python numpy pillow imageio-ffmpeg
The Vietnam outline is downloaded once to vietnam.geo.json (needs internet the first time).
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import urllib.request
from collections import deque
from functools import lru_cache

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------- settings -------------------------------
HEADER_TITLE = "Bad Apple!!  but every frame is ONE Vietnamese food photo"
DATASET_CREDIT = "Dataset: Vietnamese food images (MIT license)"       # edit to the real name
MUSIC_CREDIT = "Music: Bad Apple!! feat. nomico (Alstroemeria Records) | Animation: Anira"
FADE_FRAMES = 24          # how long a map dot takes to fade (30 fps -> ~0.8 s)
OVERLAY_MODE = "diff"     # "diff" = highlight mismatches, "blend" = plain 50/50 mix
OVERLAY_ALPHA = 0.5       # only used by "blend"
DIFF_THRESHOLD = 0.30     # brightness gap (0-1) before a pixel counts as a mismatch
APPLY_CONTRAST = True     # stretch each crop's contrast toward the frame (computed in match.py)
METER_RMSE_MAX = 0.35     # match error that shows as 0% on the meter
BOLD_FONTS = ["arialbd.ttf", "Arial Bold.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf",
              "LiberationSans-Bold.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf"]
REG_FONTS = ["arial.ttf", "Arial.ttf", "segoeui.ttf", "DejaVuSans.ttf",
             "LiberationSans-Regular.ttf", "/mnt/c/Windows/Fonts/arial.ttf"]
GEO_URL = "https://raw.githubusercontent.com/johan/world.geo.json/master/countries/VNM.geo.json"
# -------------------------------------------------------------------------

# folder name -> (Vietnamese name, associated place, latitude, longitude)
# Associations are best guesses from general knowledge: please check them. Many dishes are
# eaten everywhere, so this shows where each is most famously linked, not a proven origin.
DISHES = {
    "Banh beo": ("Bánh bèo", "Huế", 16.46, 107.59),
    "Banh bot loc": ("Bánh bột lọc", "Huế", 16.46, 107.59),
    "Banh can": ("Bánh căn", "Ninh Thuận", 11.57, 108.99),
    "Banh canh": ("Bánh canh", "Trảng Bàng, Tây Ninh", 11.03, 106.36),
    "Banh chung": ("Bánh chưng", "Northern Vietnam", 21.03, 105.85),
    "Banh cuon": ("Bánh cuốn", "Hà Nội", 20.94, 105.85),
    "Banh duc": ("Bánh đúc", "Northern Vietnam", 21.03, 105.85),
    "Banh gio": ("Bánh giò", "Hà Nội", 21.03, 105.85),
    "Banh khot": ("Bánh khọt", "Vũng Tàu", 10.35, 107.08),
    "Banh mi": ("Bánh mì", "Sài Gòn", 10.78, 106.70),
    "Banh pia": ("Bánh pía", "Sóc Trăng", 9.60, 105.97),
    "Banh tet": ("Bánh tét", "Southern Vietnam", 10.24, 106.38),
    "Banh trang nuong": ("Bánh tráng nướng", "Đà Lạt", 11.94, 108.44),
    "Banh xeo": ("Bánh xèo", "Mekong Delta", 10.03, 105.78),
    "Bun bo Hue": ("Bún bò Huế", "Huế", 16.46, 107.59),
    "Bun dau mam tom": ("Bún đậu mắm tôm", "Hà Nội", 21.03, 105.85),
    "Bun mam": ("Bún mắm", "Sóc Trăng", 9.60, 105.97),
    "Bun rieu": ("Bún riêu", "Northern Vietnam", 20.94, 106.33),
    "Bun thit nuong": ("Bún thịt nướng", "Southern Vietnam", 10.78, 106.70),
    "Ca kho to": ("Cá kho tộ", "Southern Vietnam", 10.03, 105.78),
    "Canh chua": ("Canh chua", "Mekong Delta", 10.03, 105.78),
    "Cao lau": ("Cao lầu", "Hội An", 15.88, 108.34),
    "Chao long": ("Cháo lòng", "Northern Vietnam", 21.03, 105.85),
    "Com tam": ("Cơm tấm", "Sài Gòn", 10.78, 106.70),
    "Goi cuon": ("Gỏi cuốn", "Southern Vietnam", 10.78, 106.70),
    "Hu tieu": ("Hủ tiếu", "Mỹ Tho", 10.36, 106.36),
    "Mi quang": ("Mì Quảng", "Quảng Nam", 15.57, 108.47),
    "Nem chua": ("Nem chua", "Thanh Hóa", 19.81, 105.78),
    "Pho": ("Phở", "Hà Nội", 21.03, 105.85),
    "Xoi xeo": ("Xôi xéo", "Hà Nội", 21.03, 105.85),
}

# ------------------------------- layout (1920x1080) ----------------------
W, H = 1920, 1080
HEAD, FOOT = 56, 34
CH = H - HEAD - FOOT                       # content height
RES_W = CH * 4 // 3                        # result panel is 4:3
RX, RW = RES_W, W - RES_W                  # right column
P_RESULT = (0, HEAD, RES_W, CH)
P_ORIG = (RX, HEAD, RW // 2, 225)
P_OVER = (RX + RW // 2, HEAD, RW // 2, 225)
P_PHOTO = (RX, HEAD + 225, RW, 300)
P_MAP = (RX, HEAD + 525, 230, CH - 525)
P_STATS = (RX + 230, HEAD + 525, RW - 230, CH - 525)
BG, BAR, LINE = (18, 18, 22), (30, 30, 38), (70, 70, 80)    # BGR


@lru_cache(maxsize=None)
def font(size, bold=True):
    for name in (BOLD_FONTS if bold else REG_FONTS):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def fit_font(text, max_w, size, bold=True):
    while size > 12 and font(size, bold).getlength(text) > max_w:
        size -= 2
    return font(size, bold)


def dish_color(i, n):                       # BGR
    hsv = np.uint8([[[int(i * 180 / max(n, 1)) % 180, 200, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def rgb(bgr):
    return (bgr[2], bgr[1], bgr[0])


def read_color(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


# ------------------------------- map -------------------------------------
LON0, LON1, LAT0, LAT1 = 102.0, 109.7, 8.3, 23.6


def make_projector(w, h, pad_top=36, pad=10):
    k = math.cos(math.radians(16))
    dx, dy = (LON1 - LON0) * k, LAT1 - LAT0
    s = min((w - 2 * pad) / dx, (h - pad_top - pad) / dy)
    ox = (w - dx * s) / 2
    return lambda lon, lat: (int(ox + (lon - LON0) * k * s), int(pad_top + (LAT1 - lat) * s))


def load_outline(path="vietnam.geo.json"):
    if not os.path.exists(path):
        try:
            urllib.request.urlretrieve(GEO_URL, path)
        except Exception as e:
            print(f"Warning: couldn't download the Vietnam outline ({e}). Map will show dots only.")
            return []
    with open(path, encoding="utf-8") as f:
        geom = json.load(f)["features"][0]["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [poly[0] for poly in polys]


def make_base_map(w, h, project, outline):
    img = np.full((h, w, 3), (26, 26, 30), np.uint8)
    for ring in outline:
        pts = np.array([project(lon, lat) for lon, lat in ring], np.int32)
        cv2.fillPoly(img, [pts], (58, 64, 52))
        cv2.polylines(img, [pts], True, (130, 150, 120), 1, cv2.LINE_AA)
    return img


# ------------------------------- drawing helpers -------------------------
def put(img, panel, rect):
    x, y, w, h = rect
    img[y:y + h, x:x + w] = cv2.resize(panel, (w, h), interpolation=cv2.INTER_AREA) \
        if panel.shape[:2] != (h, w) else panel


def border(img, rect):
    x, y, w, h = rect
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), LINE, 1)


def diff_overlay(result_small, orig_small):
    """Dimmed result, with mismatches painted red (too bright) or blue (too dark)."""
    gr = cv2.cvtColor(result_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    go = cv2.cvtColor(orig_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = cv2.GaussianBlur(gr - go, (0, 0), 1.2) / 255        # signed: + means result is brighter
    base = np.repeat((gr * 0.45)[..., None], 3, axis=2)
    s = np.clip((np.abs(d) - DIFF_THRESHOLD) / 0.2, 0, 1)[..., None]
    color = np.where((d > 0)[..., None], np.float32((40, 40, 255)), np.float32((255, 150, 40)))
    out = base * (1 - s) + color * s
    return out.astype(np.uint8), 100 * float((np.abs(d) > DIFF_THRESHOLD).mean())


def make_static(meta):
    base = np.full((H, W, 3), BG, np.uint8)
    base[:HEAD] = BAR
    base[H - FOOT:] = BAR
    pil = Image.fromarray(base[..., ::-1])
    d = ImageDraw.Draw(pil)
    d.text((16, HEAD // 2), HEADER_TITLE, font=font(30), fill=(255, 255, 255), anchor="lm")
    info = (f"{meta['n_images']:,} photos  |  {meta['samples']} random crops each  |  "
            f"{meta['n_candidates']:,} candidates searched per frame")
    d.text((16, H - FOOT // 2), info, font=font(16, False), fill=(190, 190, 200), anchor="lm")
    d.text((W - 16, H - FOOT // 2), f"{MUSIC_CREDIT}  |  {DATASET_CREDIT}",
           font=font(16, False), fill=(190, 190, 200), anchor="rm")
    return np.asarray(pil)[..., ::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--matches", default="matches.csv")
    ap.add_argument("--out", default="output_food.mp4")
    args = ap.parse_args()

    with open(args.matches, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.splitext(args.matches)[0] + ".meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    seen = {r["dish"] for r in rows}
    names = sorted(DISHES) + sorted(seen - set(DISHES))
    colors = {n: dish_color(i, len(names)) for i, n in enumerate(names)}

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        sys.exit(f"Can't open {args.video}")
    total = len(rows)

    static = make_static(meta)
    project = make_projector(P_MAP[2], P_MAP[3])
    base_map = make_base_map(P_MAP[2], P_MAP[3], project, load_outline())
    hits = deque(maxlen=FADE_FRAMES)
    counts = {}

    ff = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-i", args.video, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", args.out], stdin=subprocess.PIPE)

    cur_path, photo = None, None
    for i, r in enumerate(rows):
        ok, frame = cap.read()
        if not ok:
            break
        dish = r["dish"]
        vi, place, lat, lon = DISHES.get(dish, (dish, "", None, None))
        col = colors[dish]
        counts[dish] = counts.get(dish, 0) + 1
        if r["path"] != cur_path:
            cur_path, photo = r["path"], read_color(r["path"])
        ph, pw = photo.shape[:2]

        # --- the crop that stands in for this frame ---
        fx, fy, fw, fh = (float(r[k]) for k in ("fx", "fy", "fw", "fh"))
        x0 = min(int(round(fx * pw)), pw - 8)
        y0 = min(int(round(fy * ph)), ph - 8)
        cw = max(8, min(int(round(fw * pw)), pw - x0))
        chh = max(8, min(int(round(fh * ph)), ph - y0))
        piece = np.rot90(photo[y0:y0 + chh, x0:x0 + cw], int(r["turns"]))
        if int(r["flip"]):
            piece = piece[:, ::-1]
        result = cv2.resize(np.ascontiguousarray(piece), (P_RESULT[2], P_RESULT[3]),
                            interpolation=cv2.INTER_LINEAR)
        gain, bias = float(r["gain"]), float(r["bias"])
        if APPLY_CONTRAST:
            result = np.clip(result.astype(np.float32) * gain + bias * 255, 0, 255).astype(np.uint8)

        img = static.copy()
        chips, texts = [], []                      # drawn with PIL at the end

        put(img, result, P_RESULT)
        small_orig = cv2.resize(frame, (P_ORIG[2], P_ORIG[3]), interpolation=cv2.INTER_AREA)
        small_res = cv2.resize(result, (P_ORIG[2], P_ORIG[3]), interpolation=cv2.INTER_AREA)
        put(img, small_orig, P_ORIG)
        if OVERLAY_MODE == "diff":
            overlay, off_pct = diff_overlay(small_res, small_orig)
        else:
            overlay = cv2.addWeighted(small_res, OVERLAY_ALPHA, small_orig, 1 - OVERLAY_ALPHA, 0)
            off_pct = 0.0
        put(img, overlay, P_OVER)

        # --- source photo with the box around the used region ---
        px, py, pwid, phgt = P_PHOTO
        pan = np.full((phgt, pwid, 3), (14, 14, 16), np.uint8)
        sc = min((pwid - 8) / pw, (phgt - 8) / ph)
        dw, dh = int(pw * sc), int(ph * sc)
        ox, oy = (pwid - dw) // 2, (phgt - dh) // 2
        pan[oy:oy + dh, ox:ox + dw] = cv2.resize(photo, (dw, dh), interpolation=cv2.INTER_AREA)
        cv2.rectangle(pan, (ox + int(fx * dw), oy + int(fy * dh)),
                      (ox + int((fx + fw) * dw), oy + int((fy + fh) * dh)), col, 3)
        put(img, pan, P_PHOTO)

        # --- map: glowing dots that fade ---
        mp = base_map.copy()
        if lat is not None:
            hits.append((i, *project(lon, lat), col))
        for age_i, mx, my, mcol in hits:
            t = (i - age_i) / FADE_FRAMES
            if t >= 1:
                continue
            fade = tuple(int(c * (1 - t)) for c in mcol)
            cv2.circle(mp, (mx, my), int(5 + 14 * t), fade, 2, cv2.LINE_AA)
            if t < 0.15:
                cv2.circle(mp, (mx, my), 5, mcol, -1, cv2.LINE_AA)
        put(img, mp, P_MAP)

        # --- stats panel ---
        sx, sy, sw, sh = P_STATS
        cv2.rectangle(img, (sx, sy), (sx + sw, sy + sh), (24, 24, 28), -1)
        tx, y = sx + 16, sy + 12
        texts.append((tx, y, "NOW SHOWING", font(15), (150, 150, 160), "la"))
        y += 22
        texts.append((tx, y, vi, fit_font(vi, sw - 32, 40), rgb(col), "la"))
        y += 50
        texts.append((tx, y, f"Associated with: {place}" if place else "", fit_font(
            f"Associated with: {place}", sw - 32, 19, False), (220, 220, 225), "la"))
        y += 34

        rmse = math.sqrt(float(r["error"]))
        pct = int(round(100 * float(np.clip(1 - rmse / METER_RMSE_MAX, 0, 1))))
        texts.append((tx, y, "MATCH", font(15), (150, 150, 160), "la"))
        texts.append((sx + sw - 16, y, f"{pct}%", font(15), (230, 230, 235), "ra"))
        y += 22
        bw = sw - 32
        cv2.rectangle(img, (tx, y), (tx + bw, y + 14), (50, 50, 58), -1)
        hsv = np.uint8([[[int(pct * 0.6), 220, 255]]])
        mcolor = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        cv2.rectangle(img, (tx, y), (tx + int(bw * pct / 100), y + 14), mcolor, -1)
        y += 30

        turns, flipped = int(r["turns"]), int(r["flip"])
        transform = ", ".join(s for s in (f"rotated {turns * 90}°" if turns else "",
                                          "flipped" if flipped else "") if s) or "none"
        secs = i / fps
        for label, value in (("FRAME", f"{i + 1:05d} / {total:05d}"),
                             ("TIME", f"{int(secs // 60):02d}:{secs % 60:04.1f}"),
                             ("CROP ZOOM", f"{float(r['zoom']) * 100:.0f}%"),
                             ("TRANSFORM", transform),
                             ("CONTRAST", f"x{gain:.1f}"),
                             ("MISMATCH", f"{off_pct:.0f}% of pixels")):
            texts.append((tx, y, label, font(15), (150, 150, 160), "la"))
            texts.append((sx + sw - 16, y, value, font(15), (230, 230, 235), "ra"))
            y += 22
        y += 8

        texts.append((tx, y, "MOST USED SO FAR", font(15), (150, 150, 160), "la"))
        y += 24
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
        biggest = top[0][1]
        name_w, count_w = 140, 44
        bar_x, bar_w = tx + name_w, sw - 32 - name_w - count_w
        for name, cnt in top:
            label = DISHES.get(name, (name,))[0]
            texts.append((tx, y + 1, label, fit_font(label, name_w - 8, 15, False),
                          (230, 230, 235), "la"))
            cv2.rectangle(img, (bar_x, y + 3), (bar_x + max(3, int(bar_w * cnt / biggest)), y + 19),
                          colors[name], -1)
            texts.append((sx + sw - 16, y + 1, str(cnt), font(15), (230, 230, 235), "ra"))
            y += 25

        for rect in (P_RESULT, P_ORIG, P_OVER, P_PHOTO, P_MAP, P_STATS):
            border(img, rect)
        for label, rect in (("RESULT", P_RESULT), ("ORIGINAL", P_ORIG), ("OVERLAY: DIFFERENCE" if OVERLAY_MODE == "diff" else "OVERLAY", P_OVER),
                            ("SOURCE PHOTO", P_PHOTO), ("ORIGIN MAP", P_MAP)):
            chips.append((rect[0] + 8, rect[1] + 8, label))
        if OVERLAY_MODE == "diff":
            chips.append((P_OVER[0] + 8, P_OVER[1] + P_OVER[3] - 30, "RED too bright | BLUE too dark"))

        # --- text pass (PIL, so Vietnamese letters work) ---
        pil = Image.fromarray(img[..., ::-1])
        d = ImageDraw.Draw(pil)
        d.text((W - 16, HEAD // 2),
               f"FRAME {i + 1}/{total}   |   {int(secs // 60):02d}:{secs % 60:04.1f}   |   {fps:.0f} FPS",
               font=font(20), fill=(255, 214, 0), anchor="rm")
        for cx, cy, label in chips:
            tw = font(15).getlength(label)
            d.rectangle((cx, cy, cx + tw + 14, cy + 22), fill=(0, 0, 0))
            d.text((cx + 7, cy + 11), label, font=font(15), fill=(255, 255, 255), anchor="lm")
        for x, yy, s, fnt, fill, anchor in texts:
            d.text((x, yy), s, font=fnt, fill=fill, anchor=anchor)
        ff.stdin.write(np.asarray(pil)[..., ::-1].tobytes())

        if i % 300 == 0:
            print(f"frame {i}/{total}")

    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
