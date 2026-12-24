"""
train_policy.py - Milestone 6 trainer & offline evaluator for NavDrivingPolicy (PyTorch FP16).

Loads v2 HDF5 episodes from data/episodes/, cleans & zero-phase smooths human controls, splits
strictly by whole episode (zero frame leakage), trains NavDrivingPolicy with turn/brake balanced
sampling + PilotNet shift/color augmentation in FP16 on CUDA, saves the best validation
checkpoint to data/models/policy_v1.pt, and renders an Actual-vs-Predicted validation strip plot.

Usage:
    python train_policy.py --epochs 18 --out data/models/policy_v1.pt
"""
import argparse
import glob
import os
import time

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from policy import (
    FUTURE_OFFSETS,
    HISTORY_OFFSETS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_HISTORY,
    NUM_HORIZON,
    NavDrivingPolicy,
    ROAD_MM_MASK_X,
    ROAD_MM_MASK_Y,
    SPEED_NORM_KMH,
    encode_gps_vector,
    strip_cyan_route_gpu,
)


# Zero-phase 5-tap smoothing kernel (~0.20s window at 20 Hz, zero lag) to calm thumbstick pulses.
SMOOTH_KERNEL = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)

# Horizon and channel weights for the action-chunk Huber loss (4th weight = V3 target_speed).
HORIZON_WEIGHTS = (1.0, 0.55, 0.30)       # t+0.0s, t+0.2s, t+0.4s
CTRL_WEIGHTS = (2.5, 1.0, 1.5)            # steer, throttle, brake (v1/v2)
CTRL_WEIGHTS_V3 = (2.5, 1.0, 1.5, 1.4)    # steer, throttle, brake, target_speed (v3)
SPEED_LOOKAHEAD_TICKS = 5                 # +0.25s shift so target_speed predicts desired future speed
VO_SCALE = 62.0                           # matches perception.py RoadSpeedEstimator 1:1 (r=0.96)


def estimate_episode_speeds(frames_rgb, t_arr, crop=(0.10, 0.96, 0.00, 1.00)):
    """Compute Radial VO speed (km/h) per frame, calibrated 1:1 with live `perception.py`."""
    n, h, w, _ = frames_rgb.shape
    c_top, c_bot, c_left, c_right = crop
    ch = max(1e-3, c_bot - c_top)
    cw = max(1e-3, c_right - c_left)

    vp_x = ((0.50 - c_left) / cw) * w
    vp_y = ((0.44 - c_top) / ch) * h
    y0 = max(0, int(((0.54 - c_top) / ch) * h))
    y1 = min(h, int(((0.78 - c_top) / ch) * h))

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:y1, int(w * 0.04):int(w * 0.34)] = 255
    mask[y0:y1, int(w * 0.66):int(w * 0.96)] = 255
    mask[int(h * 0.74):, :int(w * 0.24)] = 0

    speeds = np.zeros(n, dtype=np.float32)
    prev_gray = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)
    ema = 0.0
    low_streak = 0
    y_aspect = ch / cw

    for i in range(1, n):
        gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
        dt = float(t_arr[i] - t_arr[i - 1])
        if not (0.01 <= dt <= 0.35):
            ema = 0.0
            low_streak = 0
            prev_gray = gray
            continue
        if float(np.mean(cv2.absdiff(gray, prev_gray))) < 0.55:
            speeds[i] = ema
            prev_gray = gray
            continue

        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=64, qualityLevel=0.03, minDistance=5, mask=mask)
        vo_kmh = None
        if pts is not None and len(pts) >= 6:
            nxt, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(15, 15), maxLevel=3)
            good = (st.ravel() == 1) & (err.ravel() < 25.0)
            if int(np.sum(good)) >= 5:
                p0 = pts[good].reshape(-1, 2)
                p1 = nxt[good].reshape(-1, 2)
                flow = p1 - p0
                rx = p0[:, 0] - vp_x
                ry = (p0[:, 1] - vp_y) * y_aspect
                fy = flow[:, 1] * y_aspect
                r = np.hypot(rx, ry)
                valid = r > (w * 0.12)
                if int(np.sum(valid)) >= 4:
                    rx, ry, r, fx, fy = rx[valid], ry[valid], r[valid], flow[valid, 0], fy[valid]
                    left_m = rx < 0
                    right_m = rx > 0
                    has_both = int(np.sum(left_m)) >= 2 and int(np.sum(right_m)) >= 2
                    pan_x_px_s = 0.0
                    fx_corr = fx
                    if has_both:
                        pan_x = 0.5 * (float(np.median(fx[left_m])) + float(np.median(fx[right_m])))
                        pan_x_px_s = abs(pan_x) / dt * (400.0 / w)
                        fx_corr = fx - pan_x
                    rad_rate = (fx_corr * rx + fy * ry) / (r * r * dt)
                    side_meds = []
                    if int(np.sum(left_m)) >= 2:
                        side_meds.append(float(np.median(rad_rate[left_m])))
                    if int(np.sum(right_m)) >= 2:
                        side_meds.append(float(np.median(rad_rate[right_m])))
                    if side_meds:
                        vo_kmh = max(0.0, float(np.mean(side_meds))) * VO_SCALE
                        if (not has_both) or pan_x_px_s > 45.0:
                            vo_kmh = min(vo_kmh, ema + 5.0)
                        elif len(side_meds) == 2 and abs(side_meds[0] - side_meds[1]) > 0.75:
                            vo_kmh = min(vo_kmh, ema + 6.0)

        if vo_kmh is not None:
            if vo_kmh < 4.5:
                low_streak += 1
                ema = 0.0 if low_streak >= 2 else ema * 0.45
            else:
                low_streak = 0
                if ema < 1.0:
                    ema = min(vo_kmh, 18.0)
                else:
                    vo_c = float(np.clip(vo_kmh, ema - 18.0, ema + 14.0))
                    ema = ema * 0.55 + vo_c * 0.45
        speeds[i] = float(np.clip(ema, 0.0, 140.0))
        prev_gray = gray
    return speeds


def _load_or_compute_speed(ep_path, frames_rgb, t_arr, crop):
    """Load cached episode VO speeds from a tiny sidecar `.speed_cache.npz` or compute once."""
    cache_path = os.path.join(os.path.dirname(ep_path), ".speed_cache.npz")
    key = os.path.basename(ep_path)
    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as z:
            for k in z.files:
                cache[k] = z[k]
    if key in cache and len(cache[key]) == len(t_arr):
        return cache[key].astype(np.float32)
    speeds = estimate_episode_speeds(frames_rgb, t_arr, crop=crop)
    cache[key] = speeds
    np.savez_compressed(cache_path, **cache)
    return speeds


def smooth_steer_zero_phase(steer_1d):
    """Apply a symmetric 5-tap filter to human steering (turns thumbstick taps into smooth arcs)."""
    if len(steer_1d) < 5:
        return steer_1d.astype(np.float32, copy=True)
    padded = np.pad(steer_1d.astype(np.float32), 2, mode="edge")
    return np.convolve(padded, SMOOTH_KERNEL, mode="valid").astype(np.float32)


def load_episodes(ep_paths, boost_after=None, boost_mult=1.0, need_speed=False,
                  allow_no_gps=False, base_weight=1.0):
    """Load HDF5 v2 episodes into compact uint8/float32 RAM buffers and build valid sample indices.

    Rejects any sample whose history/horizon window crosses an F10-discarded frame or a menu-pause
    timestamp gap (>0.35s between consecutive ticks). When `allow_no_gps=True` (V4 no-waypoint
    training / IDM-ingested videos), frames with `NaN` GPS heading are kept as Free-Roam samples
    (`gps_valid=0`). Optionally boosts sampling weights on newer DAgger episodes (`boost_after`)
    or scales an entire source directory via `base_weight` (e.g. `0.5` for IDM auto-labeled data).
    """
    episodes = []
    min_off = abs(min(HISTORY_OFFSETS))
    max_off = max(FUTURE_OFFSETS) + (SPEED_LOOKAHEAD_TICKS if need_speed else 0)

    for path in ep_paths:
        ep_name = os.path.basename(path)
        ep_boost = float(base_weight) * (float(boost_mult) if (boost_after and ep_name >= boost_after) else 1.0)
        with h5py.File(path, "r") as f:
            frames = f["frames"][:]          # (N, 144, 256, 3) uint8
            minimap = f["minimap"][:]        # (N, 96, 160, 3) uint8
            controls = f["controls"][:].astype(np.float32)
            gps = f["gps"][:].astype(np.float32)
            valid = (f["valid"][:] > 0) if "valid" in f else np.ones(len(controls), dtype=bool)
            t = f["t"][:].astype(np.float64)
            crop = tuple(float(x) for x in f.attrs.get("crop", (0.10, 0.96, 0.00, 1.00)))
            frame_size = tuple(int(x) for x in f.attrs.get("frame_size", (256, 144)))
            mm_size = tuple(int(x) for x in f.attrs.get("minimap_size", (160, 96)))

        # Compute/load 1:1 Radial VO speed BEFORE masking the bottom-left HUD corner.
        speeds = _load_or_compute_speed(path, frames, t, crop) if need_speed else None
        speeds_sm = smooth_steer_zero_phase(speeds) if speeds is not None else None

        # Zero out the tiny bottom-left minimap inside road frames once up front so shift aug is clean,
        # and store as contiguous CHW uint8 so __getitem__ does a pure C memcpy (zero transpose cost).
        frames[:, ROAD_MM_MASK_Y:, :ROAD_MM_MASK_X, :] = 0
        frames_chw = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
        mm_chw = np.ascontiguousarray(minimap.transpose(0, 3, 1, 2))

        # Smooth steering with zero phase lag; keep throttle/brake crisp for responsive stops.
        controls_sm = controls.copy()
        controls_sm[:, 0] = smooth_steer_zero_phase(controls[:, 0])

        # Pre-encode the 6-D GPS vector (or 7-D GPS + ego speed for V3) for every frame.
        gps_enc = np.stack(
            [encode_gps_vector(gps[i, 0], gps[i, 1], gps[i, 2],
                               speed_kmh=float(speeds[i]) if speeds is not None else None)
             for i in range(len(t))],
            axis=0,
        )

        # Find all indices with clean continuous history & future horizon windows.
        n = len(t)
        dt = np.diff(t, prepend=t[0])
        good_step = valid & (dt <= 0.35)
        gps_ok = np.isfinite(gps[:, 0])

        indices = []
        weights = []
        for i in range(min_off, n - max_off):
            if (not allow_no_gps) and (not gps_ok[i]):
                continue
            if not np.all(good_step[i - min_off : i + max_off + 1]):
                continue
            # Upweight sharp turns (by BOTH human steer AND GPS angle) and brakes so 90-deg
            # intersections get heavy gradient signal instead of being drowned by straightaways.
            abs_s = abs(float(controls_sm[i, 0]))
            abs_h = abs(float(gps[i, 0])) if gps_ok[i] else 0.0
            brk = float(controls_sm[i, 2])
            thr = float(controls_sm[i, 1])
            w = 1.0
            if abs_s >= 0.45 or abs_h >= 35.0:
                w = 4.0
            elif abs_s >= 0.20 or abs_h >= 20.0:
                w = 2.4
            if brk >= 0.20:
                w = max(w, 2.8)
            elif abs_s < 0.05 and abs_h < 10.0 and thr < 0.05 and brk < 0.05:
                w = 0.6
            indices.append(i)
            weights.append(w * ep_boost)

        episodes.append({
            "name": ep_name,
            "frames": frames_chw,
            "minimap": mm_chw,
            "controls": controls_sm,
            "raw_controls": controls,
            "gps_enc": gps_enc,
            "speeds_sm": speeds_sm,
            "t": t,
            "indices": np.asarray(indices, dtype=np.int32),
            "weights": np.asarray(weights, dtype=np.float32),
            "crop": crop,
            "frame_size": frame_size,
            "mm_size": mm_size,
        })
    return episodes


class DrivingDataset(Dataset):
    """PyTorch Dataset yielding (stacked_road, minimap, gps_vec, target_chunk) with optional aug."""

    def __init__(self, episodes, augment=False):
        """Flatten valid sample pointers across all episodes in this split."""
        self.episodes = episodes
        self.augment = augment
        self.samples = []      # list of (ep_idx, frame_idx)
        self.weights = []
        for ei, ep in enumerate(episodes):
            for fi, w in zip(ep["indices"], ep["weights"]):
                self.samples.append((ei, int(fi)))
                self.weights.append(float(w))
        self.weights = np.asarray(self.weights, dtype=np.float64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ei, fi = self.samples[idx]
        ep = self.episodes[ei]

        # Stack 3 CHW RGB frames -> (9, H, W) uint8 via fast C-contiguous concat (all aug runs on GPU).
        road = np.concatenate([ep["frames"][fi + off] for off in HISTORY_OFFSETS], axis=0)
        mm = ep["minimap"][fi]
        gps = ep["gps_enc"][fi]
        target = np.stack([ep["controls"][fi + off] for off in FUTURE_OFFSETS], axis=0)
        if ep["speeds_sm"] is not None:
            # Append normalized future speed (t+0.25s, t+0.45s, t+0.65s) as the 4th target channel.
            fut_spd = np.array(
                [ep["speeds_sm"][fi + off + SPEED_LOOKAHEAD_TICKS] / SPEED_NORM_KMH for off in FUTURE_OFFSETS],
                dtype=np.float32,
            )[:, None]
            target = np.concatenate([target, fut_spd], axis=1)
        return (
            torch.from_numpy(road),
            torch.from_numpy(mm),
            torch.from_numpy(gps),
            torch.from_numpy(target),
        )


def augment_batch_gpu(road_f, mm_t, gps_t, tgt_t, base_grid, no_waypoint_aug=False):
    """Vectorized GPU augmentation (~0.3 ms/batch): PilotNet shift + V3 freeze + V4 no-waypoint aug.

    Runs entirely on CUDA across the full batch:
      1. PilotNet horizontal shift (`±14 px` with proportional steering correction) for curb recovery.
      2. V3/V4 Anti-Inertia Freeze Augmentation (18% of moving open-road frames) to prevent 0 km/h stalls.
      3. V4 No-Waypoint & Cyan-Route Dropout (when `no_waypoint_aug=True`):
           - On 50% of samples: erases the cyan GPS ribbon from the minimap via GPU masked inpainting
             while keeping `(heading, bend)` intact (matches Hindsight-Intent turns & turn-signal mode).
           - On 35% of non-ambiguous gentle/straight roads (`|heading| < 22d` & `|bend| < 25d`):
             ALSO zeroes GPS cues (`gps_valid = 0`) so the policy masters pure Free-Roam driving!
      4. Photometric brightness / contrast / dusk-gamma jitter shared across all 3 stacked frames.
    """
    b, _, h, w = road_f.shape
    dev = road_f.device

    # 1. PilotNet horizontal shift on non-extreme turns (|steer| < 0.55): shift image +dx px right
    #    (which makes the lane center appear right of the car) and add +dx * 0.015 to target steer.
    mild = (tgt_t[:, 0, 0].abs() < 0.55) & (torch.rand(b, device=dev) < 0.60)
    if mild.any():
        dx_px = torch.randint(-14, 15, (b,), device=dev, dtype=torch.float32) * mild.float()
        # grid_sample samples input at (gx - dx_norm, gy), shifting content right by +dx_px.
        dx_norm = (dx_px * (2.0 / float(w))).view(b, 1, 1, 1)
        grid = base_grid.expand(b, -1, -1, -1).clone()
        grid[:, :, :, 0:1] = grid[:, :, :, 0:1] - dx_norm
        road_f = F.grid_sample(road_f, grid, mode="bilinear", padding_mode="border", align_corners=False)
        corr = (dx_px * 0.015).view(b, 1)
        tgt_t = tgt_t.clone()
        tgt_t[:, :, 0] = (tgt_t[:, :, 0] + corr).clamp(-1.0, 1.0)

    # 2. V3/V4 Anti-Inertia Freeze Augmentation: on 18% of moving open-road/turn frames (target_speed
    #    >= 18 km/h), duplicate the latest frame across all 3 history slots while preserving the
    #    true desired target_speed! This teaches the speed_head to read the SCENE (open road/turn
    #    vs car bumper), never cheating by copying "3 identical frames -> 0 km/h".
    if tgt_t.shape[2] >= 4:
        freeze = (tgt_t[:, 0, 3] >= (18.0 / SPEED_NORM_KMH)) & (torch.rand(b, device=dev) < 0.18)
        if freeze.any():
            road_f = road_f.clone()
            latest = road_f[freeze, 6:9]
            road_f[freeze, 0:3] = latest
            road_f[freeze, 3:6] = latest

    # 3. V4 No-Waypoint & Cyan-Line Dropout Augmentation (unifies Waypoint + Free-Roam driving).
    if no_waypoint_aug:
        # 3a. Erase cyan GPS line from the minimap on 35% of samples (forces road-map understanding
        #     without diluting GPS-routed turn sharpness).
        drop_cyan = torch.rand(b, device=dev) < 0.35
        # 3b. On gentle/straight roads (|h|<22d, |b|<25d), drop GPS scalars completely 28% of the time.
        gentle = (gps_t[:, 0].abs() < (22.0 / 90.0)) & (gps_t[:, 1].abs() < (25.0 / 90.0))
        drop_gps = gentle & (torch.rand(b, device=dev) < 0.28)
        need_clean_mm = drop_cyan | drop_gps
        if need_clean_mm.any():
            mm_t = mm_t.clone()
            mm_t[need_clean_mm] = strip_cyan_route_gpu(mm_t[need_clean_mm])
        if drop_gps.any():
            gps_t = gps_t.clone()
            gps_t[drop_gps, 0] = 0.0   # heading = 0
            gps_t[drop_gps, 1] = 0.0   # bend = 0
            # Keep gps_t[:, 2] (car_yaw) intact — chevron yaw works with zero waypoint!
            gps_t[drop_gps, 3] = 0.0   # sin(0)
            gps_t[drop_gps, 4] = 1.0   # cos(0)
            gps_t[drop_gps, 5] = 0.0   # gps_valid = 0 (Free-Roam mode!)

    # 4. Photometric brightness / contrast / dusk-gamma jitter shared across all 3 stacked road frames.
    do_col = (torch.rand((b, 1, 1, 1), device=dev) < 0.75).float()
    if no_waypoint_aug:
        alpha = 1.0 + do_col * torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.30, 0.25)
        beta = do_col * torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.10, 0.08)
        road_f = (road_f * alpha + beta).clamp_(0.0, 1.0)
        # Occasional twilight/dusk darkening (gamma 1.1..1.6) so daytime models transfer to dusk/night.
        dusk = torch.rand((b, 1, 1, 1), device=dev) < 0.18
        if dusk.any():
            gamma = torch.empty((b, 1, 1, 1), device=dev).uniform_(1.15, 1.65)
            road_f = torch.where(dusk, road_f.clamp_min(1e-4).pow(gamma), road_f)
    else:
        alpha = 1.0 + do_col * torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.20, 0.20)
        beta = do_col * torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.07, 0.07)
        road_f = (road_f * alpha + beta).clamp_(0.0, 1.0)
    return road_f, mm_t, gps_t, tgt_t


def compute_loss(pred, target, h_w, c_w, gps_t=None):
    """Weighted Smooth-L1 (Huber) loss with extra sharp-turn emphasis so turns stay decisive."""
    # pred, target: (B, HORIZON, 3)
    elem = F.smooth_l1_loss(pred, target, beta=0.08, reduction="none")
    weighted = elem * h_w * c_w
    if gps_t is not None:
        # Boost steering loss 1.5x during sharp turns (|S|>=0.35 or |GPS heading|>=30 deg)
        # so the policy commits to full turn lock instead of hedging toward 0.
        sharp = (target[:, 0, 0].abs() >= 0.35) | (gps_t[:, 0].abs() >= (30.0 / 90.0))
        turn_scale = torch.where(sharp, 1.5, 1.0).view(-1, 1, 1)
        weighted = torch.cat([weighted[:, :, 0:1] * turn_scale, weighted[:, :, 1:]], dim=2)
    return weighted.mean()


@torch.no_grad()
def evaluate(model, loader, device, road_mean, road_std, h_w, c_w, use_fp16=True):
    """Evaluate validation loss plus overall and sharp-turn (|S|>=0.30) MAE metrics."""
    model.eval()
    tot_loss, n_batches = 0.0, 0
    preds_all, tgts_all = [], []

    for road_u8, mm_u8, gps_t, tgt_t in loader:
        road_t = (road_u8.to(device, non_blocking=True).float().div_(255.0) - road_mean) / road_std
        mm_t = mm_u8.to(device, non_blocking=True).float().div_(255.0)
        gps_t = gps_t.to(device, non_blocking=True)
        tgt_t = tgt_t.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_fp16):
            pred = model(road_t, mm_t, gps_t)
            loss = compute_loss(pred, tgt_t, h_w, c_w)

        tot_loss += float(loss.item())
        n_batches += 1
        preds_all.append(pred[:, 0, :].float().cpu().numpy())
        tgts_all.append(tgt_t[:, 0, :].float().cpu().numpy())

    P = np.concatenate(preds_all, axis=0)
    T = np.concatenate(tgts_all, axis=0)
    steer_mae = float(np.mean(np.abs(P[:, 0] - T[:, 0])))
    thr_mae = float(np.mean(np.abs(P[:, 1] - T[:, 1])))
    brk_mae = float(np.mean(np.abs(P[:, 2] - T[:, 2])))
    spd_mae = float(np.mean(np.abs(P[:, 3] - T[:, 3])) * SPEED_NORM_KMH) if P.shape[1] >= 4 else float("nan")

    turn_m = np.abs(T[:, 0]) >= 0.30
    turn_mae = float(np.mean(np.abs(P[turn_m, 0] - T[turn_m, 0]))) if np.any(turn_m) else float("nan")
    sign_acc = float(np.mean(np.sign(P[turn_m, 0]) == np.sign(T[turn_m, 0])) * 100.0) if np.any(turn_m) else 0.0

    return {
        "loss": tot_loss / max(1, n_batches),
        "steer_mae": steer_mae,
        "turn_mae": turn_mae,
        "turn_sign_acc": sign_acc,
        "thr_mae": thr_mae,
        "brk_mae": brk_mae,
        "spd_mae": spd_mae,
        "preds": P,
        "tgts": T,
    }


def save_eval_plot(preds, tgts, out_png, title="Held-Out Episode: Human (White) vs Policy (Cyan)"):
    """Render a clean OpenCV strip chart comparing actual vs predicted steer/throttle/brake."""
    # Plot up to 1,200 frames (60 seconds @ 20 Hz) from the start of the first held-out episode.
    n = min(1200, len(preds))
    W, H = 1280, 540
    canvas = np.full((H, W, 3), 22, dtype=np.uint8)
    cv2.putText(canvas, title, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 1, cv2.LINE_AA)

    panels = [
        ("STEER (-1..+1)", 0, -1.0, 1.0, 44, 210),
        ("THROTTLE (0..1)", 1, 0.0, 1.0, 226, 370),
        ("BRAKE (0..1)", 2, 0.0, 1.0, 386, 524),
    ]
    x0, x1 = 70, W - 20
    xs = np.linspace(x0, x1, n)

    for label, col, vmin, vmax, y0, y1 in panels:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (55, 55, 55), 1)
        if vmin < 0.0:
            ym = (y0 + y1) // 2
            cv2.line(canvas, (x0, ym), (x1, ym), (65, 65, 65), 1)
        cv2.putText(canvas, label, (10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)

        def _pts(arr):
            yn = np.clip((arr[:n, col] - vmin) / (vmax - vmin), 0.0, 1.0)
            ys = y1 - yn * (y1 - y0)
            return np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32).reshape(-1, 1, 2)

        cv2.polylines(canvas, [_pts(tgts)], False, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [_pts(preds)], False, (255, 220, 60), 2, cv2.LINE_AA)

    cv2.imwrite(out_png, canvas)


def main():
    ap = argparse.ArgumentParser(description="Train NavDrivingPolicy (Milestone 6)")
    ap.add_argument("--data-dir", default=os.path.join("data", "episodes"))
    ap.add_argument("--extra-dir", default=None,
                    help="optional extra HDF5 episode dir (e.g. data/episodes_idm from ingest_video.py)")
    ap.add_argument("--extra-weight", type=float, default=0.5,
                    help="relative sampling weight for --extra-dir IDM episodes (default 0.5)")
    ap.add_argument("--out", default=os.path.join("data", "models", "policy_v4.pt"))
    ap.add_argument("--arch", choices=("v1", "v2", "v3", "v4"), default="v4")
    ap.add_argument("--init-from", default=None, metavar="CKPT",
                    help="optional warm-start checkpoint (e.g. policy_v3.pt) for transfer fine-tuning")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--patience", type=int, default=4, help="early-stop after N epochs without val improvement")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dropout", type=float, default=0.30)
    ap.add_argument("--val-eps", type=int, default=2, help="number of trailing episodes held out if --val-names unset")
    ap.add_argument("--val-names", default=None, help="comma-separated episode filenames pinned for apples-to-apples val")
    ap.add_argument("--boost-after", default=None, help="boost sampling weight on episodes >= this filename (DAgger)")
    ap.add_argument("--boost-mult", type=float, default=1.6, help="sampling multiplier for boosted DAgger episodes")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    ep_paths = sorted(glob.glob(os.path.join(a.data_dir, "*.h5")))
    if len(ep_paths) < 2:
        raise SystemExit(f"Need at least 2 .h5 episodes in {a.data_dir}, found {len(ep_paths)}")

    if a.val_names:
        pinned = {s.strip() for s in a.val_names.split(",") if s.strip()}
        val_paths = [p for p in ep_paths if os.path.basename(p) in pinned]
        train_paths = [p for p in ep_paths if os.path.basename(p) not in pinned]
        if not val_paths:
            raise SystemExit(f"--val-names matched 0 episodes in {a.data_dir}")
    else:
        n_val = min(a.val_eps, max(1, len(ep_paths) // 5))
        train_paths = ep_paths[:-n_val]
        val_paths = ep_paths[-n_val:]
    need_speed = a.arch in ("v3", "v4")
    no_wp_mode = (a.arch == "v4")
    print(f"Loading {len(train_paths)} train episodes + {len(val_paths)} held-out val episodes into RAM"
          f"{' (+ Radial VO speed)' if need_speed else ''}{' (+ No-Waypoint V4)' if no_wp_mode else ''}...")
    t_load = time.perf_counter()
    train_eps = load_episodes(train_paths, boost_after=a.boost_after, boost_mult=a.boost_mult,
                              need_speed=need_speed, allow_no_gps=no_wp_mode)
    if a.extra_dir and os.path.isdir(a.extra_dir):
        extra_paths = sorted(glob.glob(os.path.join(a.extra_dir, "*.h5")))
        if extra_paths:
            print(f"Mixing {len(extra_paths)} extra IDM episode(s) from {a.extra_dir} (weight={a.extra_weight})...")
            train_eps.extend(load_episodes(extra_paths, need_speed=need_speed,
                                           allow_no_gps=True, base_weight=a.extra_weight))
    val_eps = load_episodes(val_paths, need_speed=need_speed, allow_no_gps=False)

    train_ds = DrivingDataset(train_eps, augment=True)
    val_ds = DrivingDataset(val_eps, augment=False)
    print(f"Loaded in {time.perf_counter() - t_load:.1f}s | "
          f"train={len(train_ds)} samples ({len(train_eps)} eps), "
          f"val={len(val_ds)} samples ({[e['name'] for e in val_eps]})")

    # Weighted sampler boosts turns & brakes so straightaways never drown out 90-deg corners.
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(train_ds.weights),
        num_samples=len(train_ds),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    model = NavDrivingPolicy(pretrained_road=(a.init_from is None), dropout=a.dropout, arch=a.arch).to(device)
    if a.init_from:
        init_ckpt = torch.load(a.init_from, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(init_ckpt["model_state"], strict=False)
        print(f"Warm-started from {a.init_from} (missing={len(missing)}, unexpected={len(unexpected)})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    road_mean = mean.repeat(1, NUM_HISTORY, 1, 1)
    road_std = std.repeat(1, NUM_HISTORY, 1, 1)
    h_w = torch.tensor(HORIZON_WEIGHTS, device=device).view(1, NUM_HORIZON, 1)
    cw_vals = CTRL_WEIGHTS_V3 if need_speed else CTRL_WEIGHTS
    c_w = torch.tensor(cw_vals, device=device).view(1, 1, len(cw_vals))

    # Precompute base normalized sampling grid on GPU once for vectorized PilotNet shift augmentation.
    ref_ep = train_eps[0]
    fw, fh = ref_ep["frame_size"]
    gy = torch.linspace(-1.0 + 1.0 / fh, 1.0 - 1.0 / fh, fh, device=device)
    gx = torch.linspace(-1.0 + 1.0 / fw, 1.0 - 1.0 / fw, fw, device=device)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    best_val_loss = float("inf")
    best_eval = None
    no_improve = 0

    print(f"\nTraining {a.arch} on {device} ({'FP16' if use_fp16 else 'FP32'}) for up to {a.epochs} epochs (patience={a.patience})...\n")
    print(f"{'Ep':>3s} | {'TrLoss':>7s} | {'VaLoss':>7s} | {'SteerMAE':>8s} | {'TurnMAE':>7s} | {'TurnDir':>7s} | {'ThrMAE':>6s} | {'BrkMAE':>6s} | {'SpdMAE':>6s} | {'LR':>8s} | {'Time':>5s}")
    print("-" * 102)

    for epoch in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss, n_steps = 0.0, 0
        for road_u8, mm_u8, gps_t, tgt_t in train_loader:
            road_f = road_u8.to(device, non_blocking=True).float().div_(255.0)
            mm_t = mm_u8.to(device, non_blocking=True).float().div_(255.0)
            gps_t = gps_t.to(device, non_blocking=True)
            tgt_t = tgt_t.to(device, non_blocking=True)
            road_f, mm_t, gps_t, tgt_t = augment_batch_gpu(
                road_f, mm_t, gps_t, tgt_t, base_grid, no_waypoint_aug=no_wp_mode
            )
            road_t = (road_f - road_mean) / road_std

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                pred = model(road_t, mm_t, gps_t)
                loss = compute_loss(pred, tgt_t, h_w, c_w, gps_t=gps_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss.item())
            n_steps += 1

        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        ev = evaluate(model, val_loader, device, road_mean, road_std, h_w, c_w, use_fp16=use_fp16)
        dt_ep = time.perf_counter() - t0
        tr_avg = tr_loss / max(1, n_steps)

        star = ""
        if ev["loss"] < best_val_loss:
            best_val_loss = ev["loss"]
            best_eval = ev
            no_improve = 0
            star = " *"
            torch.save({
                "arch": a.arch,
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_loss": ev["loss"],
                "val_steer_mae": ev["steer_mae"],
                "val_turn_mae": ev["turn_mae"],
                "val_turn_sign_acc": ev["turn_sign_acc"],
                "val_thr_mae": ev["thr_mae"],
                "val_brk_mae": ev["brk_mae"],
                "val_spd_mae": ev["spd_mae"],
                "crop": ref_ep["crop"],
                "frame_size": ref_ep["frame_size"],
                "minimap_size": ref_ep["mm_size"],
                "train_episodes": [e["name"] for e in train_eps],
                "val_episodes": [e["name"] for e in val_eps],
            }, a.out)
        else:
            no_improve += 1

        spd_s = f"{ev['spd_mae']:5.1f}" if np.isfinite(ev["spd_mae"]) else "   --"
        print(f"{epoch:3d} | {tr_avg:7.4f} | {ev['loss']:7.4f} | {ev['steer_mae']:8.4f} | "
              f"{ev['turn_mae']:7.4f} | {ev['turn_sign_acc']:6.1f}% | "
              f"{ev['thr_mae']:6.4f} | {ev['brk_mae']:6.4f} | {spd_s:>6s} | {lr_now:8.1e} | {dt_ep:4.1f}s{star}",
              flush=True)
        if no_improve >= a.patience:
            print(f"Early stopping after {a.patience} epochs without val improvement.", flush=True)
            break

    if best_eval is not None:
        plot_path = os.path.splitext(a.out)[0] + "_eval.png"
        save_eval_plot(
            best_eval["preds"], best_eval["tgts"], plot_path,
            title=f"{a.arch.upper()} Best Held-Out ({val_eps[0]['name']}) | SteerMAE={best_eval['steer_mae']:.3f} TurnDir={best_eval['turn_sign_acc']:.1f}%",
        )
        print(f"\nSaved best checkpoint -> {a.out}")
        print(f"Saved held-out visual plot -> {plot_path}")


if __name__ == "__main__":
    main()
