"""Visualize a tracker's predictions vs ground truth for VOTSp2026 point tracking.

Overlays, per point (distinct color), on each frame:
  * GT   : hollow ring (an x-cross marks GT-occluded frames)
  * Pred : filled dot + short motion trail
  * thin line connecting GT<->Pred (the per-frame error)

Reads predictions from the vot results store
(<workspace>/results/<TRACKER>/baseline/<seq>/<seq>_ptN_001.bin) via
vot.region.io.read_trajectory, GT from
<workspace>/sequences/<seq>/groundtruth_ptN.txt (+ _visible.value), and frames
from <workspace>/sequences/<seq>/color/*. GPU-free.

Config via env:
  VOTSP_WORKSPACE  workspace dir (default: ./workspace)
  VOTSP_TRACKER    tracker id to visualize (default: TAPNext)
  VOTSP_VIZ_OUT    output dir (default: ./viz)

Usage:
    python visualize.py [seq1 seq2 ...]   # default: a representative set
"""

import os
import sys
import glob

import numpy as np
import cv2
import mediapy as media

from vot.region.io import read_trajectory
from vot.region import Point

WS = os.path.abspath(os.environ.get("VOTSP_WORKSPACE", "workspace"))
TRACKER = os.environ.get("VOTSP_TRACKER", "TAPNext")
OUT_DIR = os.path.abspath(os.environ.get("VOTSP_VIZ_OUT", "viz_out"))
SEQ_DIR = os.path.join(WS, "sequences")
RES_DIR = os.path.join(WS, "results", TRACKER, "baseline")

PALETTE = [
    (255, 64, 64), (64, 200, 64), (64, 128, 255), (255, 200, 0), (220, 64, 220),
    (0, 220, 220), (255, 128, 0), (160, 96, 255), (96, 255, 160), (255, 96, 160),
]


def seq_fps(seq):
    try:
        for ln in open(os.path.join(SEQ_DIR, seq, "sequence")):
            if ln.startswith("fps="):
                return max(1, int(float(ln.strip().split("=", 1)[1])))
    except Exception:
        pass
    return 20


def list_points(seq):
    gts = sorted(glob.glob(os.path.join(SEQ_DIR, seq, "groundtruth_pt*.txt")))
    return [int(os.path.basename(g)[len("groundtruth_pt"):-len(".txt")]) for g in gts]


def read_gt(seq, pt, T):
    gt, vis = [None] * T, [True] * T
    lines = [l.strip() for l in open(os.path.join(SEQ_DIR, seq, f"groundtruth_pt{pt}.txt"))]
    for i in range(min(T, len(lines))):
        s = lines[i]
        if s and s != "0" and "," in s:
            try:
                x, y = s.split(",")[:2]
                gt[i] = (float(x), float(y))
            except ValueError:
                pass
    vpath = os.path.join(SEQ_DIR, seq, f"groundtruth_pt{pt}_visible.value")
    if os.path.isfile(vpath):
        vlines = [l.strip() for l in open(vpath)]
        for i in range(min(T, len(vlines))):
            try:
                vis[i] = float(vlines[i]) > 0.5
            except ValueError:
                pass
    return gt, vis


def read_pred(seq, pt, T):
    pred = [None] * T
    base = os.path.join(RES_DIR, seq, f"{seq}_pt{pt}_001")
    path = base + ".bin" if os.path.isfile(base + ".bin") else base + ".txt"
    if not os.path.isfile(path):
        return pred
    regions = read_trajectory(path)
    for i in range(min(T, len(regions))):
        if isinstance(regions[i], Point):
            pred[i] = (float(regions[i].x), float(regions[i].y))
    return pred


def visualize_sequence(seq):
    frame_paths = sorted(glob.glob(os.path.join(SEQ_DIR, seq, "color", "*.jpg")) +
                         glob.glob(os.path.join(SEQ_DIR, seq, "color", "*.png")))
    if not frame_paths:
        print(f"[viz] {seq}: no frames, skipping"); return None
    T = len(frame_paths)
    pts = list_points(seq)
    if not pts:
        print(f"[viz] {seq}: no GT points, skipping"); return None

    gts = {p: read_gt(seq, p, T) for p in pts}
    preds = {p: read_pred(seq, p, T) for p in pts}
    if not any(any(v is not None for v in preds[p]) for p in pts):
        print(f"[viz] {seq}: no predictions for tracker '{TRACKER}', skipping"); return None

    trail = {p: [] for p in pts}
    out_frames = []
    for i, fp in enumerate(frame_paths):
        img = cv2.cvtColor(cv2.imread(fp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        for j, p in enumerate(pts):
            color = PALETTE[j % len(PALETTE)]
            gt, vis = gts[p]
            pr = preds[p][i]
            g = gt[i]
            if pr is not None:
                px, py = int(round(pr[0])), int(round(pr[1]))
                trail[p].append((px, py)); trail[p] = trail[p][-12:]
                for k in range(1, len(trail[p])):
                    cv2.line(img, trail[p][k - 1], trail[p][k], color, 1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 4, color, -1, cv2.LINE_AA)
            if g is not None:
                gx, gy = int(round(g[0])), int(round(g[1]))
                cv2.circle(img, (gx, gy), 7, color, 2 if vis[i] else 1, cv2.LINE_AA)
                if not vis[i]:
                    cv2.drawMarker(img, (gx, gy), color, cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA)
                if pr is not None:
                    cv2.line(img, (gx, gy), (int(round(pr[0])), int(round(pr[1]))), color, 1, cv2.LINE_AA)
        cv2.putText(img, f"{TRACKER}  {seq}  frame {i+1}/{T}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "ring=GT  dot=pred  line=error", (8, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out_frames.append(img)

    os.makedirs(OUT_DIR, exist_ok=True)
    video = np.stack(out_frames, axis=0)
    mp4 = os.path.join(OUT_DIR, f"{seq}__{TRACKER}.mp4")
    media.write_video(mp4, video, fps=seq_fps(seq))
    idxs = np.linspace(0, T - 1, min(6, T)).astype(int)
    tiles = [video[k] for k in idxs]
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    montage = np.concatenate([np.concatenate(tiles[0:3], axis=1),
                              np.concatenate(tiles[3:6], axis=1)], axis=0)
    media.write_image(os.path.join(OUT_DIR, f"{seq}__{TRACKER}_montage.png"), montage)
    print(f"[viz] {seq}: T={T} points={len(pts)} -> {mp4}")
    return mp4


DEFAULT_SEQS = [
    "animaltrack_deer_5",
    "crohd_HT21-03",
    "dexycb_20200709-subject-01__20200709_141754_v00",
    "badja_horsejump-low",
    "egopoints_P04_04_start_28868_end_29108",
]


def main():
    seqs = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_SEQS
    made = []
    for seq in seqs:
        if not os.path.isdir(os.path.join(SEQ_DIR, seq)):
            print(f"[viz] {seq}: sequence dir not found, skipping"); continue
        try:
            r = visualize_sequence(seq)
            if r:
                made.append(r)
        except Exception as e:
            print(f"[viz] {seq}: ERROR {type(e).__name__}: {e}")
    print(f"[viz] done. produced {len(made)} video(s) in {OUT_DIR}")


if __name__ == "__main__":
    main()
