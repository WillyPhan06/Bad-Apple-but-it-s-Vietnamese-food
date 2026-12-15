"""Step 1 of 2: decide which food photo + crop stands in for each Bad Apple frame.

Usage:
    python match.py bad_apple.mp4 archive/Images --test     (quick check: 1500 photos, 5 seconds)
    python match.py bad_apple.mp4 archive/Images            (full run)

Writes matches.csv and matches.meta.json, which render.py reads.
Needs: pip install opencv-python numpy torch
(for the GPU, install the CUDA build of torch from pytorch.org; without a GPU it runs on the CPU)
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

try:
    import torch
except ImportError:
    sys.exit("This script needs PyTorch: install it from https://pytorch.org (pick your CUDA version).")

# ------------------------------- settings -------------------------------
SAMPLES_PER_IMAGE = 200   # random crops cut from every photo (also: --samples N)
MIN_ZOOM = 0.5            # smallest crop = 50% of the biggest 4:3 crop that fits
FLIP = True               # allow mirrored crops
ROTATE = True             # allow 90-degree turns (more variety, dishes may lie sideways)
CONTRAST_FIT = 0.5        # 0 = match brightness exactly, 1 = match shape only (then stretch)
GAIN_MAX = 5.0            # strongest contrast boost applied when rendering
CHUNK = 8192              # candidates compared at once. Lower it if you run out of memory
NO_REPEAT_FRAMES = 30     # a photo can't be reused within this many frames. 0 = allow anything
TOP_PHOTOS = 64           # best distinct photos kept per frame to choose from
WORKERS = None            # None = use all CPU cores
TW, TH = 16, 12           # thumbnail size used for matching
EXTS = {".jpg", ".jpeg", ".png"}
# -------------------------------------------------------------------------


def read_image(path, flag):
    data = np.fromfile(path, np.uint8)   # works with any path, even non-ASCII on Windows
    return cv2.imdecode(data, flag) if data.size else None


def make_candidates(task):
    """Cut random crops from one photo and shrink each to a tiny thumbnail."""
    idx, path, seed, n, min_zoom, flip, rotate = task
    try:
        img = read_image(path, cv2.IMREAD_REDUCED_GRAYSCALE_2)   # half size = faster decode
    except Exception:
        img = None
    if img is None or min(img.shape) < 48:
        return idx, None, None
    ph, pw = img.shape
    rng = np.random.default_rng(seed)
    thumbs = np.empty((n, TW * TH), np.uint8)
    meta = np.empty((n, 7), np.float32)   # x, y, w, h (fractions), turns, flip, zoom
    for i in range(n):
        turns = int(rng.integers(4)) if rotate else 0
        flipped = int(rng.integers(2)) if flip else 0
        aspect = 3 / 4 if turns % 2 else 4 / 3          # crop shape before turning
        zoom = float(rng.uniform(min_zoom, 1.0))
        w = max(8, int(min(pw, ph * aspect) * zoom))
        h = max(8, int(w / aspect))
        x = int(rng.integers(0, pw - w + 1))
        y = int(rng.integers(0, ph - h + 1))
        piece = np.rot90(img[y:y + h, x:x + w], turns)
        if flipped:
            piece = piece[:, ::-1]
        small = cv2.resize(np.ascontiguousarray(piece), (TW, TH), interpolation=cv2.INTER_AREA)
        thumbs[i] = small.ravel()
        meta[i] = (x / pw, y / ph, w / pw, h / ph, turns, flipped, zoom)
    return idx, thumbs, meta


def build_pool(paths, samples):
    key = repr((len(paths), paths[0], paths[-1], samples, MIN_ZOOM, FLIP, ROTATE, TW, TH))
    cache = f"candidates_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz"
    if os.path.exists(cache):
        print(f"Loading cached candidates from {cache}")
        z = np.load(cache)
        return z["thumbs"], z["meta"], z["owner"]

    tasks = [(i, p, 12345 + i, samples, MIN_ZOOM, FLIP, ROTATE) for i, p in enumerate(paths)]
    total = len(tasks) * samples
    thumbs = np.empty((total, TW * TH), np.uint8)
    meta = np.empty((total, 7), np.float32)
    owner = np.empty(total, np.int32)
    pos, t0 = 0, time.time()
    with Pool(WORKERS) as pool:
        for k, (idx, t, m) in enumerate(pool.imap(make_candidates, tasks, chunksize=8), 1):
            if t is not None:
                thumbs[pos:pos + samples], meta[pos:pos + samples] = t, m
                owner[pos:pos + samples] = idx
                pos += samples
            if k % 500 == 0 or k == len(tasks):
                print(f"  cut crops: {k}/{len(tasks)} photos ({time.time() - t0:.0f}s)")
    if pos == 0:
        sys.exit("No readable images found.")
    thumbs, meta, owner = thumbs[:pos], meta[:pos], owner[:pos]
    np.savez(cache, thumbs=thumbs, meta=meta, owner=owner)
    return thumbs, meta, owner


def read_targets(video, seconds):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        sys.exit(f"Can't open {video}")
    limit = int(seconds * fps) if seconds else None
    thumbs = []
    while limit is None or len(thumbs) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumbs.append(cv2.resize(gray, (TW, TH), interpolation=cv2.INTER_AREA).ravel())
    return np.asarray(thumbs, np.float32) / 255, fps


def find_top(T_np, cand, samples, chunk_rows, w, top_k):
    """For every frame, find its best crop in each photo, and keep the top_k best photos.

    score = (1-w) * plain brightness error + w * error after the best brightness/contrast fit.
    Runs on the GPU if one is available. Photos are stored as blocks of `samples` crops,
    so the best crop per photo is a simple min over each block.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Matching on:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (no CUDA GPU found)")
    torch.backends.cuda.matmul.allow_tf32 = False     # keep full float32 precision
    T = torch.from_numpy(T_np).to(dev)
    F, D = T.shape
    tt = (T * T).sum(1)
    mt = T.mean(1)
    vt = (tt - D * mt * mt).clamp_min(0)
    top_s = torch.empty(F, 0, device=dev)
    top_i = torch.empty(F, 0, dtype=torch.long, device=dev)
    n_photos = len(cand) // samples
    step = max(1, chunk_rows // samples)
    t0 = time.time()
    for p0 in range(0, n_photos, step):
        p1 = min(p0 + step, n_photos)
        C = torch.from_numpy(cand[p0 * samples:p1 * samples]).to(dev).float() / 255
        cc = (C * C).sum(1)
        mc = C.mean(1)
        S = T @ C.T                                    # (frames, candidates)
        score = (tt[:, None] + cc[None, :] - 2 * S) / D            # plain mean squared error
        if w > 0:
            vc = (cc - D * mc * mc).clamp_min(0)
            rho = (S - (D * mt)[:, None] * mc[None, :]) / ((vt[:, None] * vc[None, :]).sqrt() + 1e-6)
            rho = rho.clamp_min(0)                     # never pick an inverted photo
            score = (1 - w) * score + w * (vt / D)[:, None] * (1 - rho * rho)
        best_s, best_j = score.view(F, p1 - p0, samples).min(dim=2)    # best crop of each photo
        cand_idx = torch.arange(p0, p1, device=dev)[None, :] * samples + best_j
        vals = torch.cat([top_s, best_s], 1)
        idxs = torch.cat([top_i, cand_idx], 1)
        top_s, sel = torch.topk(vals, min(top_k, vals.shape[1]), dim=1, largest=False)
        top_i = idxs.gather(1, sel)
        if (p0 // step) % 50 == 0 or p1 == n_photos:
            print(f"  searched {p1:,}/{n_photos:,} photos ({time.time() - t0:.0f}s)")
    return top_i.cpu().numpy(), top_s.cpu().numpy()


def pick_no_repeat(top_i, top_s, samples, hold):
    """Walk through the frames in order, taking each frame's best photo that wasn't used
    in the last `hold` frames. If all its candidates were used recently, take the one used
    longest ago."""
    order = np.argsort(top_s, axis=1)
    last_used = {}
    chosen = np.empty(len(top_i), np.int64)
    forced = 0
    for f in range(len(top_i)):
        cands = top_i[f, order[f]]
        pick = None
        for c in cands:
            if f - last_used.get(int(c) // samples, -10**9) > hold:
                pick = int(c)
                break
        if pick is None:
            pick = int(min(cands, key=lambda c: last_used.get(int(c) // samples, -10**9)))
            forced += 1
        chosen[f] = pick
        last_used[pick // samples] = f
    if forced:
        print(f"  {forced} frames had every top photo used recently (took the least recent)")
    return chosen


def fit_winners(T, cand, best_idx):
    """Brightness gain/bias that pulls each winning crop toward its frame, plus leftover error."""
    c = cand[best_idx].astype(np.float32) / 255
    mc, mt = c.mean(1), T.mean(1)
    cov = ((c - mc[:, None]) * (T - mt[:, None])).sum(1)
    vc = ((c - mc[:, None]) ** 2).sum(1)
    gain = np.where((cov > 0) & (vc > 1e-6), cov / np.maximum(vc, 1e-6), 1.0)
    gain = np.clip(gain, 0.5, GAIN_MAX)
    bias = mt - gain * mc
    fitted = np.clip(gain[:, None] * c + bias[:, None], 0, 1)
    return gain, bias, ((fitted - T) ** 2).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("images", help="folder with the food photos (searched recursively)")
    ap.add_argument("--test", action="store_true", help="1500 photos and 5 seconds only")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--samples", type=int, default=SAMPLES_PER_IMAGE)
    ap.add_argument("--no-repeat", type=int, default=NO_REPEAT_FRAMES,
                    help="a photo can't repeat within this many frames (0 = off)")
    ap.add_argument("--out", default="matches.csv")
    args = ap.parse_args()

    paths = sorted(os.path.join(r, f) for r, _, fs in os.walk(args.images)
                   for f in fs if os.path.splitext(f)[1].lower() in EXTS)
    if not paths:
        sys.exit(f"No images found under {args.images}")
    seconds = args.seconds
    if args.test:
        paths = paths[::max(1, len(paths) // 1500)]
        seconds = seconds or 5
    print(f"{len(paths):,} photos, {args.samples} crops each")

    cand_thumbs, cand_meta, owner = build_pool(paths, args.samples)
    print(f"{len(cand_thumbs):,} candidates ({cand_thumbs.nbytes / 1e6:.0f} MB in memory)")
    T, fps = read_targets(args.video, seconds)
    print(f"{len(T)} frames at {fps:.2f} fps")

    top_i, top_s = find_top(T, cand_thumbs, args.samples, CHUNK, CONTRAST_FIT, TOP_PHOTOS)
    best = pick_no_repeat(top_i, top_s, args.samples, args.no_repeat)
    gain, bias, err = fit_winners(T, cand_thumbs, best)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "path", "dish", "fx", "fy", "fw", "fh", "turns", "flip",
                     "zoom", "gain", "bias", "error"])
        for i, b in enumerate(best):
            path = paths[owner[b]]
            fx, fy, fw, fh, turns, flip, zoom = cand_meta[b]
            wr.writerow([i, path, os.path.basename(os.path.dirname(path)),
                         f"{fx:.5f}", f"{fy:.5f}", f"{fw:.5f}", f"{fh:.5f}",
                         int(turns), int(flip), f"{zoom:.3f}",
                         f"{gain[i]:.3f}", f"{bias[i]:.4f}", f"{err[i]:.5f}"])
    meta_path = os.path.splitext(args.out)[0] + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"n_images": int(len(np.unique(owner))), "samples": args.samples,
                   "n_candidates": int(len(cand_thumbs)), "fps": fps,
                   "no_repeat_frames": args.no_repeat}, f)
    print(f"Saved {args.out} and {meta_path}. Average match error (RMSE): "
          f"{np.sqrt(err).mean():.3f}")


if __name__ == "__main__":
    main()
