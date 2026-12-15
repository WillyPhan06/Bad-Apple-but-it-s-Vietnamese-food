"""Step 1 of 2 (streaming version): pick a food photo + crop for every Bad Apple frame.

Instead of storing millions of pre-cut crops, each photo is loaded once, hundreds of random crops
are cut ON THE GPU, scored against every frame, then thrown away. The best crops are then nudged
(small shifts/zooms) to fit their frame even better. Writes the same matches.csv as match.py, so
render.py works unchanged.

Usage:
    python match_stream.py bad_apple.mp4 archive/Images --test
    python match_stream.py bad_apple.mp4 archive/Images
Needs: pip install opencv-python-headless numpy torch   (CUDA build of torch for the GPU)
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as Fn
except (ImportError, OSError) as e:
    sys.exit(f"PyTorch isn't usable ({type(e).__name__}). Use match.py instead.")

# ------------------------------- settings -------------------------------
SAMPLES_PER_PHOTO = 1000  # random crops per photo (cut on the GPU, never stored)
REFINE_ROUNDS = 2         # nudge each promising crop this many times (0 = off)
REFINE_TRIES = 12         # random nudges tried per round
REFINE_STEP = 0.10        # first-round nudge size (fraction of crop size), halves each round
MIN_ZOOM = 0.5            # smallest crop = 50% of the biggest 4:3 crop that fits
FLIP = True
ROTATE = True             # 90-degree turns
CONTRAST_FIT = 0.5        # 0 = match brightness exactly, 1 = match shape only
GAIN_MAX = 5.0            # strongest contrast boost used when rendering
NO_REPEAT_FRAMES = 30     # a photo can't be reused within this many frames (0 = off)
TOP_PHOTOS = 64           # best distinct photos remembered per frame
TW, TH = 16, 12           # thumbnail size used for matching (32, 24 = finer, slower)
MAX_SIDE = 384            # photos are shrunk to this long side before cutting
OVERSAMPLE = 4            # crops are sampled 4x finer, then averaged down (avoids aliasing)
CROP_BATCH = 8192         # crops cut at once while refining. Lower if out of GPU memory
WORKERS = None            # photo-decoding processes. None = all cores
EXTS = {".jpg", ".jpeg", ".png"}
# -------------------------------------------------------------------------
D = TW * TH


def load_reduced(task):
    """Decode one photo to a small grayscale array (runs in worker processes)."""
    idx, path = task
    try:
        data = np.fromfile(path, np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_2) if data.size else None
    except Exception:
        img = None
    if img is None or min(img.shape) < 48:
        return idx, None
    scale = MAX_SIDE / max(img.shape)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return idx, img


# ---------------------------- GPU crop cutting ----------------------------
def cut(P, par):
    """Cut crops from photo P (1,1,H,W) and shrink each to TH x TW. par: (n,7) rows of
    x0, y0, w, h (pixels), turns, flip, zoom. Same result as numpy crop + rot90 + flip + resize."""
    n = par.shape[0]
    H, W = P.shape[2:]
    S, dev = OVERSAMPLE, P.device
    u = ((torch.arange(TW * S, device=dev) + 0.5) / (TW * S))[None, None, :].expand(n, TH * S, TW * S)
    v = ((torch.arange(TH * S, device=dev) + 0.5) / (TH * S))[None, :, None].expand(n, TH * S, TW * S)
    up = torch.where(par[:, 5].view(n, 1, 1) > 0.5, 1 - u, u)      # undo the mirror flip
    k = par[:, 4].long().view(n, 1, 1)                              # undo the 90-degree turns
    cx = torch.where(k == 0, up, torch.where(k == 1, 1 - v, torch.where(k == 2, 1 - up, v)))
    cy = torch.where(k == 0, v, torch.where(k == 1, up, torch.where(k == 2, 1 - v, 1 - up)))
    x = par[:, 0].view(n, 1, 1) + cx * par[:, 2].view(n, 1, 1)
    y = par[:, 1].view(n, 1, 1) + cy * par[:, 3].view(n, 1, 1)
    grid = torch.stack([x / W * 2 - 1, y / H * 2 - 1], dim=-1).reshape(1, n * TH * S, TW * S, 2)
    out = Fn.grid_sample(P, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return Fn.avg_pool2d(out.view(n, 1, TH * S, TW * S), S).view(n, D)


def random_params(n, pw, ph, gen, dev):
    turns = (torch.randint(0, 4, (n,), device=dev, generator=gen).float()
             if ROTATE else torch.zeros(n, device=dev))
    flip = (torch.randint(0, 2, (n,), device=dev, generator=gen).float()
            if FLIP else torch.zeros(n, device=dev))
    aspect = torch.where(turns % 2 == 1, torch.tensor(0.75, device=dev), torch.tensor(4 / 3, device=dev))
    max_w = torch.clamp(ph * aspect, max=float(pw))
    zoom = MIN_ZOOM + (1 - MIN_ZOOM) * torch.rand(n, device=dev, generator=gen)
    w = max_w * zoom
    h = w / aspect
    x0 = torch.rand(n, device=dev, generator=gen) * (pw - w)
    y0 = torch.rand(n, device=dev, generator=gen) * (ph - h)
    return torch.stack([x0, y0, w, h, turns, flip, zoom], dim=1)


def nudge(par, step, pw, ph, gen):
    """Small random shifts and zooms of existing crops."""
    r = (torch.rand(par.shape[0], 3, device=par.device, generator=gen) * 2 - 1) * step
    x0, y0, w, h, turns, flip, zoom = par.unbind(1)
    max_w = w / zoom
    new_zoom = torch.clamp(zoom * (1 + r[:, 2]), MIN_ZOOM, 1.0)
    new_w = max_w * new_zoom
    new_h = new_w * (h / w)
    nx = torch.minimum(torch.clamp(x0 + r[:, 0] * w, min=0), pw - new_w).clamp_min(0)
    ny = torch.minimum(torch.clamp(y0 + r[:, 1] * h, min=0), ph - new_h).clamp_min(0)
    return torch.stack([nx, ny, new_w, new_h, turns, flip, new_zoom], dim=1)


# ------------------------------- scoring ----------------------------------
def pair_score(c, Tf, mtf, vtf, w):
    """Score crops c (b,D) against their own frame's thumbnail Tf (b,D)."""
    plain = (c - Tf).pow(2).mean(1)
    if w <= 0:
        return plain
    cm = c - c.mean(1, keepdim=True)
    vc = cm.pow(2).sum(1)
    cov = (cm * (Tf - mtf[:, None])).sum(1)
    rho = (cov / ((vtf * vc).sqrt() + 1e-6)).clamp_min(0)
    return (1 - w) * plain + w * (vtf / D) * (1 - rho * rho)


def refine(par, score, thumb, frames, P, T, mt, vt, gen, pw, ph, w):
    """Try small random nudges of each (frame, crop) pair; keep whichever scores best."""
    for rnd in range(REFINE_ROUNDS):
        step = REFINE_STEP / (2 ** rnd)
        per = max(1, CROP_BATCH // REFINE_TRIES)
        for a in range(0, len(par), per):
            sl = slice(a, a + per)
            p = par[sl].repeat_interleave(REFINE_TRIES, 0)
            f = frames[sl].repeat_interleave(REFINE_TRIES, 0)
            cand = nudge(p, step, pw, ph, gen)
            c = cut(P, cand)
            s = pair_score(c, T[f], mt[f], vt[f], w).view(-1, REFINE_TRIES)
            best_s, j = s.min(1)
            better = best_s < score[sl]
            if better.any():
                rows = better.nonzero(as_tuple=True)[0]
                pick = rows * REFINE_TRIES + j[rows]
                score[sl][rows] = best_s[rows]
                par[sl][rows] = cand[pick]
                thumb[sl][rows] = c[pick]
    return par, score, thumb


# ------------------------------- the search -------------------------------
def search(paths, T_np, samples, w, dev, top_k):
    T = torch.from_numpy(T_np).to(dev)
    F = T.shape[0]
    tt = (T * T).sum(1)
    mt = T.mean(1)
    vt = (tt - D * mt * mt).clamp_min(0)
    K = min(top_k, len(paths))
    top_s = torch.full((F, K), float("inf"), device=dev)
    top_id = torch.full((F, K), -1, dtype=torch.long, device=dev)
    top_par = torch.zeros(F, K, 7, device=dev)
    top_thumb = torch.zeros(F, K, D, dtype=torch.uint8, device=dev)
    frame_ids = torch.arange(F, device=dev)

    t0, used, dims = time.time(), 0, {}
    with Pool(WORKERS) as pool:
        for n_done, (idx, img) in enumerate(pool.imap(load_reduced, list(enumerate(paths)), chunksize=4), 1):
            if img is not None:
                used += 1
                ph, pw = img.shape
                dims[idx] = (pw, ph)
                P = torch.from_numpy(img).to(dev).float().div_(255)[None, None]
                gen = torch.Generator(device=dev)
                gen.manual_seed(12345 + idx)
                par = random_params(samples, pw, ph, gen, dev)
                C = cut(P, par)                                    # (samples, D)
                cc = (C * C).sum(1)
                mc = C.mean(1)
                S = T @ C.T                                        # every frame vs every crop
                score = (tt[:, None] + cc[None, :] - 2 * S) / D
                if w > 0:
                    vc = (cc - D * mc * mc).clamp_min(0)
                    rho = ((S - (D * mt)[:, None] * mc[None, :])
                           / ((vt[:, None] * vc[None, :]).sqrt() + 1e-6)).clamp_min(0)
                    score = (1 - w) * score + w * (vt / D)[:, None] * (1 - rho * rho)
                best_s, best_j = score.min(dim=1)                  # best crop of this photo per frame

                worst_val, worst_slot = top_s.max(dim=1)
                rows = (best_s < worst_val).nonzero(as_tuple=True)[0]   # frames this photo can enter
                if len(rows):
                    p, s, th = par[best_j[rows]], best_s[rows], C[best_j[rows]]
                    if REFINE_ROUNDS > 0:
                        p, s, th = refine(p.clone(), s.clone(), th.clone(), frame_ids[rows],
                                          P, T, mt, vt, gen, pw, ph, w)
                    slot = worst_slot[rows]
                    top_s[rows, slot] = s
                    top_id[rows, slot] = idx
                    top_par[rows, slot] = p
                    top_thumb[rows, slot] = (th * 255).round().clamp(0, 255).to(torch.uint8)
            if n_done % 500 == 0 or n_done == len(paths):
                print(f"  searched {n_done:,}/{len(paths):,} photos ({time.time() - t0:.0f}s)")
    return (top_s.cpu().numpy(), top_id.cpu().numpy(), top_par.cpu().numpy(),
            top_thumb.cpu().numpy(), used, dims)


def pick_no_repeat(top_s, top_id, hold):
    """Per frame, take the best photo not used in the last `hold` frames (else least recent)."""
    order = np.argsort(top_s, axis=1)
    last_used, chosen, forced = {}, np.empty(len(top_s), np.int64), 0
    for f in range(len(top_s)):
        slots = [s for s in order[f] if np.isfinite(top_s[f, s])]
        pick = next((s for s in slots if f - last_used.get(int(top_id[f, s]), -10**9) > hold), None)
        if pick is None:
            pick = min(slots, key=lambda s: last_used.get(int(top_id[f, s]), -10**9))
            forced += 1
        chosen[f] = pick
        last_used[int(top_id[f, pick])] = f
    if forced:
        print(f"  {forced} frames had every top photo used recently (took the least recent)")
    return chosen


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


def fit_winners(T, c):
    """Brightness gain/bias that pulls each winning crop toward its frame, plus leftover error."""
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
    ap.add_argument("images")
    ap.add_argument("--test", action="store_true", help="1500 photos and 5 seconds only")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--samples", type=int, default=SAMPLES_PER_PHOTO)
    ap.add_argument("--no-repeat", type=int, default=NO_REPEAT_FRAMES)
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
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (no CUDA GPU found)")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"{len(paths):,} photos, {args.samples} random crops each (+{REFINE_ROUNDS} refine rounds)")

    T, fps = read_targets(args.video, seconds)
    print(f"{len(T)} frames at {fps:.2f} fps")
    top_s, top_id, top_par, top_thumb, used, dims = search(paths, T, args.samples, CONTRAST_FIT, dev, TOP_PHOTOS)
    slot = pick_no_repeat(top_s, top_id, args.no_repeat)

    rows = np.arange(len(T))
    chosen_id, chosen_par = top_id[rows, slot], top_par[rows, slot]
    gain, bias, err = fit_winners(T, top_thumb[rows, slot].astype(np.float32) / 255)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "path", "dish", "fx", "fy", "fw", "fh", "turns", "flip",
                     "zoom", "gain", "bias", "error"])
        for i in range(len(T)):
            path = paths[chosen_id[i]]
            x0, y0, w, h, turns, flip, zoom = chosen_par[i]
            pw, ph = dims[int(chosen_id[i])]
            wr.writerow([i, path, os.path.basename(os.path.dirname(path)),
                         f"{x0 / pw:.5f}", f"{y0 / ph:.5f}", f"{w / pw:.5f}", f"{h / ph:.5f}",
                         int(turns), int(flip), f"{zoom:.3f}",
                         f"{gain[i]:.3f}", f"{bias[i]:.4f}", f"{err[i]:.5f}"])
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"n_images": used, "samples": args.samples, "n_candidates": used * args.samples,
                   "fps": fps, "no_repeat_frames": args.no_repeat}, f)
    print(f"Saved {args.out}. Average match error (RMSE): {np.sqrt(err).mean():.3f}")


if __name__ == "__main__":
    main()
